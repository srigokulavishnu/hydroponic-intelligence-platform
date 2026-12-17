import cv2
import os
import time
import json
import argparse
from datetime import datetime
import numpy as np

# =====================================================
# CONFIGURATION
# =====================================================

# Metadata
SECTION_ID = "S01"
CHANNEL_ID = "C01"
CROP_NAME = "Palak"

# Hole Detection Thresholds
MIN_HOLE_AREA = 250        # Increased to ignore small background debris and floor tiles
MAX_HOLE_AREA = 8000
MIN_CIRCULARITY = 0.55     # Increased significantly to reject floor rectangles and lines, allowing only circles/ellipses
MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 4.0
MIN_DARKNESS = 130 # Maximum pixel value for thresholding (dark objects)

# Target Warped Size (Dynamically scaled proportionally to ROI aspect ratio)
WARP_WIDTH = 1500
WARP_HEIGHT = 250

# Crop Configuration
CROP_PADDING = 15
MANUAL_BOX_SIZE = 175  # Larger default box (~1.4x pipe width) for full-canopy plant crops (adjustable with +/-)

# File Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "config")
HOLE_MAP_FILE = os.path.join(CONFIG_DIR, "hole_map.json")
CAPTURE_DIR = os.path.join(BASE_DIR, "datasets", "captures")

# State Management
roi_points = []
calibrated_holes = []  # List of dicts with id, x, y, w, h
app_state = "IDLE"  # IDLE, SELECT_ROI, CALIBRATING
warped_window_open = False

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def mouse_callback(event, x, y, flags, param):
    global roi_points, app_state
    if app_state == "SELECT_ROI" and event == cv2.EVENT_LBUTTONDOWN:
        if len(roi_points) < 4:
            roi_points.append((x, y))
            print(f"[*] Point {len(roi_points)} selected at ({x}, {y})")
        if len(roi_points) == 4:
            app_state = "CALIBRATING"
            print("[*] 4 points selected. Press 'a' to auto-detect cups (or L-Click warped view to add manually).")

def relabel_sequential(holes_list):
    """Assigns sequential IDs (C01_P01, C01_P02, ...) preserving the exact current/click order."""
    relabeled = []
    for i, h in enumerate(holes_list):
        relabeled.append({
            "id": f"{CHANNEL_ID}_P{i+1:02d}",
            "x": int(h["x"]),
            "y": int(h["y"]),
            "w": int(h["w"]),
            "h": int(h["h"])
        })
    return relabeled

def sort_and_relabel_holes(holes_list, row_tol=None):
    """Sorts bounding boxes row-by-row (top-to-bottom, left-to-right) independent of box height."""
    if not holes_list:
        return []
    boxes = [(int(h["x"]), int(h["y"]), int(h["w"]), int(h["h"])) for h in holes_list]
    with_cy = sorted(boxes, key=lambda r: r[1] + r[3] / 2.0)

    if row_tol is None:
        # Estimate row spacing from significant y-gaps between centers (independent of box height)
        cys = [r[1] + r[3] / 2.0 for r in with_cy]
        diffs = [cys[i+1] - cys[i] for i in range(len(cys) - 1)]
        big_gaps = [d for d in diffs if d > 45.0]
        if big_gaps:
            row_tol = float(min(big_gaps)) * 0.65
        else:
            row_tol = max(45.0, float(WARP_HEIGHT) * 0.08)

    rows = []
    current_row = [with_cy[0]]
    current_mean_y = with_cy[0][1] + with_cy[0][3] / 2.0
    for r in with_cy[1:]:
        cy = r[1] + r[3] / 2.0
        if cy - current_mean_y > row_tol:
            rows.append(current_row)
            current_row = [r]
            current_mean_y = cy
        else:
            current_row.append(r)
            current_mean_y = float(np.mean([item[1] + item[3] / 2.0 for item in current_row]))
    rows.append(current_row)

    sorted_boxes = []
    for row in rows:
        row.sort(key=lambda r: r[0] + r[2] / 2.0)
        sorted_boxes.extend(row)

    return relabel_sequential([{"x": bx, "y": by, "w": bw, "h": bh} for (bx, by, bw, bh) in sorted_boxes])

def resize_all_boxes(delta):
    """Adjusts MANUAL_BOX_SIZE and resizes all active boxes around their centers."""
    global MANUAL_BOX_SIZE, calibrated_holes
    MANUAL_BOX_SIZE = int(max(60, min(320, MANUAL_BOX_SIZE + delta)))
    for h in calibrated_holes:
        cx = h["x"] + h["w"] / 2.0
        cy = h["y"] + h["h"] / 2.0
        new_w = int(max(60, min(320, h["w"] + delta)))
        new_h = int(max(60, min(320, h["h"] + delta)))
        bx = int(max(0, min(round(cx - new_w / 2.0), WARP_WIDTH - new_w)))
        by = int(max(0, min(round(cy - new_h / 2.0), WARP_HEIGHT - new_h)))
        h["x"] = bx
        h["y"] = by
        h["w"] = int(min(new_w, WARP_WIDTH - bx))
        h["h"] = int(min(new_h, WARP_HEIGHT - by))
    print(f"[*] Box size updated to ~{MANUAL_BOX_SIZE}x{MANUAL_BOX_SIZE}")

def warped_mouse_callback(event, x, y, flags, param):
    """
    Allows interactive manual adding (Left-Click) and removal (Right-Click) in CALIBRATING mode.
    Preserves exact click sequence (P01, P02, P03...) so IDs stay strictly sequential and never jump.
    """
    global calibrated_holes
    if app_state != "CALIBRATING":
        return

    if event == cv2.EVENT_RBUTTONDOWN:
        # Remove box containing (x, y) whose center is closest, keeping remaining click order intact
        candidates = []
        for i, h in enumerate(calibrated_holes):
            if h["x"] <= x <= h["x"] + h["w"] and h["y"] <= y <= h["y"] + h["h"]:
                cx = h["x"] + h["w"] / 2.0
                cy = h["y"] + h["h"] / 2.0
                dist = (cx - x) ** 2 + (cy - y) ** 2
                candidates.append((dist, i))
        if candidates:
            candidates.sort()
            idx = candidates[0][1]
            removed_id = calibrated_holes[idx]["id"]
            calibrated_holes.pop(idx)
            calibrated_holes = relabel_sequential(calibrated_holes)
            print(f"[-] Removed {removed_id}. Remaining: {len(calibrated_holes)}")

    elif event == cv2.EVENT_LBUTTONDOWN:
        # Add a new plant cup box centered at (x, y) in strict sequential click order
        if calibrated_holes:
            bw = int(np.median([h["w"] for h in calibrated_holes]))
            bh = int(np.median([h["h"] for h in calibrated_holes]))
        else:
            bw = bh = MANUAL_BOX_SIZE
        bx = int(max(0, min(x - bw // 2, WARP_WIDTH - bw)))
        by = int(max(0, min(y - bh // 2, WARP_HEIGHT - bh)))
        next_id = f"{CHANNEL_ID}_P{len(calibrated_holes) + 1:02d}"
        calibrated_holes.append({"id": next_id, "x": bx, "y": by, "w": bw, "h": bh})
        print(f"[+] Added {next_id} at ({x}, {y}) [box {bw}x{bh}]. Total: {len(calibrated_holes)}")

def order_points(pts):
    # Sort the points based on their x-coordinates
    xSorted = pts[np.argsort(pts[:, 0]), :]
    # Grab the left-most and right-most points
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]
    # Sort the left-most coordinates according to their y-coordinates
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost
    # Sort the right-most coordinates according to their y-coordinates
    rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
    (tr, br) = rightMost
    return np.array([tl, tr, br, bl], dtype="float32")

def compute_warp_size(pts):
    """Computes proportional warped canvas size from the 4 ROI points."""
    rect = order_points(np.array(pts, dtype="float32"))
    (tl, tr, br, bl) = rect
    avg_w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    avg_h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    warp_w = 1500
    warp_h = int(np.clip(round(warp_w * (avg_h / max(avg_w, 1.0))), 250, 1200))
    return warp_w, warp_h

def enhance_image(img):
    """Enhances clarity using edge-preserving denoising, balanced CLAHE, and mild sharpening."""
    # Edge-preserving bilateral filter suppresses RTSP H.264 compression noise without blurring leaf edges
    denoised = cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)

    # Convert to LAB space to equalize Lightness gently without shifting leaf colors
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # Mild unsharp mask (avoids noise amplification on small crops)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
    sharpened = cv2.addWeighted(enhanced, 1.15, gaussian, -0.15, 0)

    return sharpened

def warp_channel(frame, pts):
    global WARP_WIDTH, WARP_HEIGHT
    WARP_WIDTH, WARP_HEIGHT = compute_warp_size(pts)
    rect = order_points(np.array(pts, dtype="float32"))
    dst = np.array([
        [0, 0],
        [WARP_WIDTH - 1, 0],
        [WARP_WIDTH - 1, WARP_HEIGHT - 1],
        [0, WARP_HEIGHT - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(frame, M, (WARP_WIDTH, WARP_HEIGHT))
    return warped, M

def _find_peaks_valley_aware(smooth, min_height=0.14, abs_min_dist=60, ideal_dist=100, valley_thresh=0.06):
    """Find local maxima along a pipe row; keep closer peaks only if a pure white PVC valley separates them."""
    n = len(smooth)
    candidates = []
    half_loc = abs_min_dist // 2
    for x in range(25, n - 25):
        val = smooth[x]
        if val > min_height:
            win = smooth[max(0, x - half_loc):min(n, x + half_loc + 1)]
            if val >= np.max(win):
                candidates.append(x)

    if not candidates:
        return []

    dedup = [candidates[0]]
    for c in candidates[1:]:
        if c - dedup[-1] <= 5:
            dedup[-1] = (dedup[-1] + c) // 2
        else:
            dedup.append(c)

    peaks = [dedup[0]]
    for c in dedup[1:]:
        prev = peaks[-1]
        dist = c - prev
        valley = float(np.min(smooth[prev:c + 1]))
        if dist >= ideal_dist or (dist >= abs_min_dist and valley < valley_thresh):
            peaks.append(c)
        elif smooth[c] > smooth[prev]:
            peaks[-1] = c
    return peaks

def detect_holes_and_map(frame, pts):
    """
    Detects BOTH empty net cups AND plant-occupied net cups in the warped ROI.
    1. Warps ROI proportionally so pipes become horizontal strips.
    2. Isolates white PVC pipe channels and tracks each pipe's centerline curve.
    3. Combines dark hole/pebble cues and green/yellow ExG plant cues along each pipe.
    4. Applies valley-aware peak picking + regular spacing completion.
    """
    warped, _ = warp_channel(frame, pts)
    warp_w, warp_h = warped.shape[1], warped.shape[0]

    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    L_chan, _, _ = cv2.split(lab)
    b_ch, g_ch, r_ch = cv2.split(warped.astype(np.float32))
    exg = 2.0 * g_ch - r_ch - b_ch

    # 1. Identify white PVC pipes (high lightness, low saturation) & close horizontally across cups
    pvc_white = ((L_chan > 165) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
    pvc_closed = cv2.morphologyEx(pvc_white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (140, 3)))
    pvc_clean = cv2.morphologyEx(pvc_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (60, 25)))

    row_profile = np.mean(pvc_clean > 0, axis=1)
    raw_rows = []
    in_row = False
    sy = 0
    for y in range(warp_h):
        if row_profile[y] > 0.40 and not in_row:
            in_row = True
            sy = y
        elif row_profile[y] <= 0.40 and in_row:
            in_row = False
            if y - sy > 40:
                raw_rows.append((sy, y))
    if in_row and warp_h - sy > 40:
        raw_rows.append((sy, warp_h))

    if raw_rows:
        max_rh = max(y2 - y1 for y1, y2 in raw_rows)
        rows = [(y1, y2) for y1, y2 in raw_rows if (y2 - y1) >= 0.55 * max_rh]
    else:
        rows = []

    # 2. Combined cup & plant signal: dark holes/pebbles (L<145) OR green foliage (ExG>12) OR colored leaf/pebble (S>55)
    cup_mask = ((L_chan < 145) | (exg > 12) | ((hsv[:, :, 1] > 55) & (L_chan < 220))).astype(np.uint8) * 255
    cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    holes_warped = []

    for y1, y2 in rows:
        row_h = y2 - y1
        search_y1 = max(0, y1 - 25)
        search_y2 = min(warp_h, y2 + 25)
        valid_x, valid_y = [], []
        for x in range(0, warp_w, 20):
            col_slice = pvc_clean[search_y1:search_y2, max(0, x - 10):min(warp_w, x + 10)]
            ys = np.where(col_slice > 0)[0]
            if len(ys) > 0:
                valid_x.append(x)
                valid_y.append(search_y1 + float(np.median(ys)))
        if len(valid_x) >= 3:
            poly = np.poly1d(np.polyfit(valid_x, valid_y, 2))
            pipe_y_center = poly(np.arange(warp_w))
        else:
            pipe_y_center = np.full(warp_w, (y1 + y2) / 2.0)

        half_band = int(row_h * 0.35)
        col_energy = np.zeros(warp_w, dtype=np.float32)
        for x in range(warp_w):
            cy = int(round(pipe_y_center[x]))
            by1 = max(0, cy - half_band)
            by2 = min(warp_h, cy + half_band)
            if by2 > by1:
                col_energy[x] = np.mean(cup_mask[by1:by2, x] > 0)

        k_len = max(21, int(row_h * 0.25) | 1)
        smooth = np.convolve(col_energy, np.ones(k_len) / k_len, mode='same')

        peaks = _find_peaks_valley_aware(
            smooth,
            min_height=0.14,
            abs_min_dist=max(int(row_h * 0.55), 60),
            ideal_dist=max(int(row_h * 0.85), 85),
            valley_thresh=0.06
        )

        # Fill missed interior grid holes if a gap > 1.65x median spacing occurs
        if len(peaks) >= 3:
            diffs = np.diff(peaks)
            normal_diffs = diffs[diffs < 1.65 * np.median(diffs)]
            if len(normal_diffs) > 0:
                step = float(np.median(normal_diffs))
                completed = [peaks[0]]
                for p in peaks[1:]:
                    gap = p - completed[-1]
                    if gap > 1.65 * step:
                        n_missing = int(round(gap / step)) - 1
                        sub_step = gap / (n_missing + 1)
                        for m in range(1, n_missing + 1):
                            completed.append(int(round(completed[-1] + m * sub_step)))
                    completed.append(p)
                peaks = completed

        box_size = int(row_h * 0.90)
        for px in peaks:
            cy = int(round(pipe_y_center[min(max(px, 0), warp_w - 1)]))
            wx = int(max(0, min(px - box_size // 2, warp_w - 1)))
            wy = int(max(0, min(cy - box_size // 2, warp_h - 1)))
            ww = int(min(box_size, warp_w - wx))
            wh = int(min(box_size, warp_h - wy))
            if ww > 10 and wh > 10:
                holes_warped.append((wx, wy, ww, wh))

    # Fallback if pipe strips couldn't be isolated (e.g., extreme shadow/single narrow crop)
    if not holes_warped:
        contours, _ = cv2.findContours(cup_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 600 < area < 25000:
                wx, wy, ww, wh = cv2.boundingRect(cnt)
                pad = 12
                wx = max(0, wx - pad)
                wy = max(0, wy - pad)
                ww = min(warp_w - wx, ww + 2 * pad)
                wh = min(warp_h - wy, wh + 2 * pad)
                holes_warped.append((wx, wy, ww, wh))

    # Sort cleanly row-by-row then left-to-right
    if holes_warped:
        temp_dicts = [{"x": x, "y": y, "w": w, "h": h} for (x, y, w, h) in holes_warped]
        sorted_dicts = sort_and_relabel_holes(temp_dicts)
        holes_warped = [(d["x"], d["y"], d["w"], d["h"]) for d in sorted_dicts]

    return holes_warped

def load_config():
    global roi_points, calibrated_holes, app_state, WARP_WIDTH, WARP_HEIGHT
    if os.path.exists(HOLE_MAP_FILE):
        try:
            with open(HOLE_MAP_FILE, 'r') as f:
                data = json.load(f)
                pts = data.get("roi_points", [])
                roi_points = [(p[0], p[1]) for p in pts]
                calibrated_holes = data.get("holes", [])
                if "warp_width" in data and "warp_height" in data:
                    WARP_WIDTH = int(data["warp_width"])
                    WARP_HEIGHT = int(data["warp_height"])
                elif len(roi_points) == 4:
                    WARP_WIDTH, WARP_HEIGHT = compute_warp_size(roi_points)
            if len(roi_points) == 4 and len(calibrated_holes) > 0:
                app_state = "IDLE"
                print(f"[*] Loaded config. ROI ({WARP_WIDTH}x{WARP_HEIGHT}) and {len(calibrated_holes)} holes found.")
            else:
                roi_points = []
                calibrated_holes = []
        except Exception as e:
            print(f"[*] Error loading config: {e}")
            roi_points = []
            calibrated_holes = []

def save_config():
    global calibrated_holes
    calibrated_holes = relabel_sequential(calibrated_holes)
    os.makedirs(CONFIG_DIR, exist_ok=True)
    data = {
        "section_id": SECTION_ID,
        "channel_id": CHANNEL_ID,
        "crop": CROP_NAME,
        "warp_width": WARP_WIDTH,
        "warp_height": WARP_HEIGHT,
        "roi_points": roi_points,
        "holes": calibrated_holes
    }
    with open(HOLE_MAP_FILE, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"[*] Calibration saved to {HOLE_MAP_FILE} ({len(calibrated_holes)} cups, {WARP_WIDTH}x{WARP_HEIGHT})")

def save_capture(frame, warped, timestamp, M):
    base_dir = os.path.join(CAPTURE_DIR, timestamp)
    crops_dir = os.path.join(base_dir, "plant_crops")
    
    os.makedirs(base_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)
    
    full_frame_path = os.path.join(base_dir, "full_frame.jpg")
    target_channel_path = os.path.join(base_dir, "target_channel.jpg")
    debug_overlay_path = os.path.join(base_dir, "debug_overlay.jpg")
    metadata_path = os.path.join(base_dir, "metadata.json")
    
    # Save full frame and target channel (clean)
    cv2.imwrite(full_frame_path, frame)
    cv2.imwrite(target_channel_path, warped)
    
    # Create and save debug overlay
    debug_img = warped.copy()
    for h in calibrated_holes:
        x, y, w, h_box = h['x'], h['y'], h['w'], h['h']
        cv2.rectangle(debug_img, (x, y), (x + w, y + h_box), (255, 0, 0), 2)
        cv2.putText(debug_img, h['id'], (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.imwrite(debug_overlay_path, debug_img)
    
    plant_records = []
    expected_count = len(calibrated_holes)
    saved_count = 0
    failed_count = 0
    
    M_inv = np.linalg.inv(M)
    
    for h in calibrated_holes:
        p_id = h['id']
        x, y, w, h_box = h['x'], h['y'], h['w'], h['h']
        
        # calibrated hole center in warped coordinates
        center_warped = np.array(
            [[[x + w / 2.0, y + h_box / 2.0]]],
            dtype=np.float32
        )

        # map warped center -> original camera frame
        center_native = cv2.perspectiveTransform(
            center_warped, M_inv
        )

        native_x = int(round(center_native[0, 0, 0]))
        native_y = int(round(center_native[0, 0, 1]))
        
        # Calculate the true native radius of the hole to avoid inflated skewed bounding boxes
        cw_x = x + w / 2.0
        cw_y = y + h_box / 2.0
        
        pts_warped = np.array([
            [[cw_x, cw_y]],            # center
            [[x, cw_y]],               # left edge
            [[x + w, cw_y]],           # right edge
            [[cw_x, y]],               # top edge
            [[cw_x, y + h_box]]        # bottom edge
        ], dtype=np.float32)
        
        pts_native = cv2.perspectiveTransform(pts_warped, M_inv)
        nc = pts_native[0, 0]
        
        dist_left = np.linalg.norm(pts_native[1, 0] - nc)
        dist_right = np.linalg.norm(pts_native[2, 0] - nc)
        dist_top = np.linalg.norm(pts_native[3, 0] - nc)
        dist_bottom = np.linalg.norm(pts_native[4, 0] - nc)
        
        max_radius = max(dist_left, dist_right, dist_top, dist_bottom)
        
        # Calculate square dimensions based on the true max radius in native coords
        side = int(np.ceil(2 * max_radius)) + 2 * CROP_PADDING
        half_side = side // 2
        
        x1 = max(0, native_x - half_side)
        y1 = max(0, native_y - half_side)
        x2 = min(frame.shape[1], native_x + half_side)
        y2 = min(frame.shape[0], native_y + half_side)
        
        crop_path = os.path.join(crops_dir, f"{p_id}_{timestamp}.jpg")
        
        save_status = "failed"
        if x2 > x1 and y2 > y1:
            # Crop directly from original high-res frame
            crop = frame[y1:y2, x1:x2]
            
            # Ensure crop is a perfect square (pad with black if it hits the image edge)
            h_crop, w_crop = crop.shape[:2]
            if h_crop != side or w_crop != side:
                square_crop = np.zeros((side, side, 3), dtype=np.uint8)
                x_off = (side - w_crop) // 2
                y_off = (side - h_crop) // 2
                square_crop[y_off:y_off+h_crop, x_off:x_off+w_crop] = crop
                crop = square_crop
                
            # Enhance the crop for visibility and clarity
            crop = enhance_image(crop)
            
            # NO RESIZE: Saving at native resolution
            
            success = cv2.imwrite(crop_path, crop)
            if success:
                saved_count += 1
                save_status = "saved"
            else:
                failed_count += 1
                print(f"[!] Error: Failed to imwrite {crop_path}")
        else:
            failed_count += 1
            print(f"[!] Error: Invalid dimensions for {p_id} crop")
            
        plant_records.append({
            "plant_id": p_id,
            "image_path": crop_path.replace("\\", "/"),
            "bbox_native": {
                "x": int(x1),
                "y": int(y1),
                "w": int(side),
                "h": int(side)
            },
            "center_native": {
                "x": native_x,
                "y": native_y
            },
            "bbox_warped": {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h_box)
            },
            "center_warped": {
                "x": float(center_warped[0, 0, 0]),
                "y": float(center_warped[0, 0, 1])
            },
            "capture_timestamp": timestamp,
            "save_status": save_status
        })
        
    metadata = {
        "timestamp": timestamp,
        "section_id": SECTION_ID,
        "channel_id": CHANNEL_ID,
        "crop": CROP_NAME,
        "plant_count": expected_count,
        "plants": plant_records
    }
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\n[*] Capture Summary [{timestamp}]:")
    print(f"    Expected plant crops: {expected_count}")
    print(f"    Successfully saved: {saved_count}")
    print(f"    Failed: {failed_count}")
    if saved_count != expected_count:
        print("    WARNING: Not all calibrated plant crops were saved.")
    print(f"    Data saved in {base_dir}\n")

# =====================================================
# MAIN FUNCTION
# =====================================================

def main(camera_url):
    global roi_points, calibrated_holes, app_state, warped_window_open, MANUAL_BOX_SIZE
    
    # Do not auto-load config on startup per user request
    # load_config()

    print(f"Attempting to connect to: {camera_url}")
    cap = cv2.VideoCapture(camera_url)

    if not cap.isOpened():
        print(f"Error: Could not open video stream from {camera_url}")
        return

    print("Successfully connected to the camera stream.")
    print("---------------------------------------------")
    print("Controls:")
    print("  'r' : Select target channel ROI (click 4 corners: TL, TR, BR, BL)")
    print("  'a' : Auto-detect all cups (or skip 'a' and L-Click directly on Warped view)")
    print("  'e' : Edit cups interactively (L-Click=ADD sequentially, R-Click=REMOVE, +/-=Resize)")
    print("  'o' : Re-sort all cups row-by-row (top-to-bottom, left-to-right)")
    print("  'm' : Save current cups as permanently calibrated")
    print("  'c' : Clear ROI and detections")
    print("  's' : Capture clean dataset images")
    print("  'l' : Load last saved calibration")
    print("  'q' : Quit")
    print("---------------------------------------------")

    cv2.namedWindow('Hydroponic Live Camera', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Hydroponic Live Camera', 1280, 720)
    cv2.setMouseCallback('Hydroponic Live Camera', mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Could not read frame from stream. Reconnecting in 2 seconds...")
            time.sleep(2)
            cap.release()
            cap = cv2.VideoCapture(camera_url)
            continue

        display_frame = frame.copy()
        
        # Draw ROI polygon
        if len(roi_points) > 0:
            pts = np.array(roi_points, np.int32)
            pts = pts.reshape((-1, 1, 2))
            # Draw lines and points
            if len(roi_points) == 4:
                cv2.polylines(display_frame, [pts], True, (0, 255, 0), 3)
            else:
                cv2.polylines(display_frame, [pts], False, (0, 255, 0), 3)
            for p in roi_points:
                cv2.circle(display_frame, p, 8, (0, 0, 255), -1)

        # Draw Overlay Text
        status_text = f"Target: {SECTION_ID}/{CHANNEL_ID} | Cups: {len(calibrated_holes)} | State: {app_state} | Status: {'READY' if app_state == 'IDLE' and len(calibrated_holes) > 0 else 'CALIBRATING'}"
        cv2.putText(display_frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        warped_display = None
        if len(roi_points) == 4:
            # Show warped perspective if 4 points are selected
            warped, M = warp_channel(frame, roi_points)
            warped_display = warped.copy()
            
            # Draw calibrated holes with crisp label pills
            for h in calibrated_holes:
                x, y, w, h_box = h['x'], h['y'], h['w'], h['h']
                color = (0, 255, 0) if app_state == "CALIBRATING" else (255, 0, 0)
                cv2.rectangle(warped_display, (x, y), (x + w, y + h_box), color, 2)
                if app_state == "CALIBRATING":
                    cv2.circle(warped_display, (x + w // 2, y + h_box // 2), 4, (0, 255, 255), -1)
                lbl = h['id']
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ly = max(th + 4, y - 4)
                cv2.rectangle(warped_display, (x, ly - th - 4), (x + tw + 6, ly + 2), (0, 0, 0), -1)
                cv2.putText(warped_display, lbl, (x + 3, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            if app_state == "CALIBRATING":
                next_id = f"{CHANNEL_ID}_P{len(calibrated_holes) + 1:02d}"
                cv2.putText(warped_display, f"Next: {next_id} | Box {MANUAL_BOX_SIZE}px | L-Click=Add | R-Click=Remove | +/-=Resize | 'o'=RowSort | 'm'=Save", (12, WARP_HEIGHT - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

            if not warped_window_open:
                if not calibrated_holes:
                    # Auto-scale initial manual box size proportionally to the warped ROI height
                    MANUAL_BOX_SIZE = int(np.clip(round(WARP_HEIGHT * 0.16), 85, 190))
                cv2.namedWindow('Warped Target Channel', cv2.WINDOW_NORMAL)
                win_w = min(1280, WARP_WIDTH)
                win_h = max(250, min(800, int(win_w * WARP_HEIGHT / max(WARP_WIDTH, 1))))
                cv2.resizeWindow('Warped Target Channel', win_w, win_h)
                cv2.setMouseCallback('Warped Target Channel', warped_mouse_callback)
                warped_window_open = True
            cv2.imshow('Warped Target Channel', warped_display)

        cv2.imshow('Hydroponic Live Camera', display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            roi_points = []
            calibrated_holes = []
            app_state = "SELECT_ROI"
            print("[*] Click 4 points on the main window to select the target ROI.")
            if warped_window_open or cv2.getWindowProperty('Warped Target Channel', cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow('Warped Target Channel')
                warped_window_open = False

        elif key == ord('a'):
            if len(roi_points) == 4:
                print("[*] Auto-detecting planted & empty cups...")
                warped, M = warp_channel(frame, roi_points)
                holes = detect_holes_and_map(frame, roi_points)
                
                calibrated_holes = []
                for i, (x, y, w, h) in enumerate(holes):
                    plant_id = f"{CHANNEL_ID}_P{i+1:02d}"
                    calibrated_holes.append({
                        "id": plant_id,
                        "x": int(x),
                        "y": int(y),
                        "w": int(w),
                        "h": int(h)
                    })
                app_state = "CALIBRATING"
                print(f"[*] Detected {len(holes)} cups. Fine-tune with L-Click/R-Click on Warped window, then press 'm' to save.")
            else:
                print("[!] Please select 4 ROI points first by pressing 'r'.")

        elif key == ord('e'):
            if len(roi_points) == 4:
                app_state = "CALIBRATING"
                print("[*] Entered EDIT MODE on Warped window: L-Click to add cup, R-Click to remove cup, 'm' to save.")
            else:
                print("[!] Select 4 ROI points ('r') or load config ('l') first.")

        elif key == ord('o'):
            if calibrated_holes:
                calibrated_holes = sort_and_relabel_holes(calibrated_holes)
                print(f"[*] Re-sorted {len(calibrated_holes)} cups row-by-row (top-to-bottom, left-to-right).")
            else:
                print("[!] No cups to sort.")

        elif key == ord('m'):
            if app_state == "CALIBRATING" and len(roi_points) == 4 and len(calibrated_holes) > 0:
                save_config()
                app_state = "IDLE"
                print("[*] Calibration complete. Ready to capture ('s').")
            else:
                print("[!] Cannot save. Please detect or add cups first.")

        elif key == ord('c'):
            roi_points = []
            calibrated_holes = []
            app_state = "IDLE"
            if warped_window_open or cv2.getWindowProperty('Warped Target Channel', cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow('Warped Target Channel')
                warped_window_open = False
            print("[*] Selection cleared.")

        elif key == ord('s'):
            if app_state == "IDLE" and len(roi_points) == 4 and len(calibrated_holes) > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                warped, M = warp_channel(frame, roi_points)
                save_capture(frame, warped, timestamp, M)
            else:
                print("[!] Not ready to capture. Please select ROI (r) -> detect (a) -> save calibration (m).")

        elif key in (ord('+'), ord('=')):
            if app_state == "CALIBRATING":
                resize_all_boxes(15)

        elif key in (ord('-'), ord('_')):
            if app_state == "CALIBRATING":
                resize_all_boxes(-15)

        elif key == ord('l'):
            load_config()
            if warped_window_open or cv2.getWindowProperty('Warped Target Channel', cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow('Warped Target Channel')
            warped_window_open = False

        elif key == ord('q'):
            print("Exiting camera stream...")
            break

    cap.release()
    cv2.destroyAllWindows()

def auto_capture_loop(camera_url, interval_seconds=1800):
    global roi_points, calibrated_holes, app_state
    
    print("[*] Starting headless auto-capture mode...")
    load_config()
    
    if not roi_points or not calibrated_holes:
        print("[!] Error: No calibration found. Please run interactively first to calibrate.")
        return
        
    print(f"[*] Calibration loaded. Configured to capture every {interval_seconds} seconds.")
    
    while True:
        try:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Connecting to camera...")
            cap = cv2.VideoCapture(camera_url)
            if not cap.isOpened():
                print(f"[!] Error: Could not connect to {camera_url}. Retrying in 60s...")
                time.sleep(60)
                continue
                
            # Read a few frames to let the buffer clear and camera auto-adjust exposure
            ret = False
            for _ in range(10):
                ret, frame = cap.read()
                time.sleep(0.1)
                
            if ret and frame is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                warped, M = warp_channel(frame, roi_points)
                save_capture(frame, warped, timestamp, M)
                print(f"[*] Auto-capture successful at {timestamp}.")
            else:
                print("[!] Error: Failed to read frame.")
                
            cap.release()
            
            print(f"[*] Sleeping for {interval_seconds} seconds...")
            time.sleep(interval_seconds)
            
        except Exception as e:
            print(f"[!] Error in auto-capture loop: {e}")
            time.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hydroponic Camera Logger")
    parser.add_argument("--headless", action="store_true", help="Run continuously in headless auto-capture mode")
    parser.add_argument("--interval", type=int, default=1800, help="Interval between captures in seconds (default: 1800)")
    args = parser.parse_args()
    
    # Please replace the URL below with the actual URL/IP of your hosted server camera
    CAMERA_URL = "rtsp://admin:Techup%40132@192.168.100.35:554/cam/realmonitor?channel=1&subtype=0"
    
    if args.headless:
        auto_capture_loop(CAMERA_URL, args.interval)
    else:
        main(CAMERA_URL)