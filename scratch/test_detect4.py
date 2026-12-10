import cv2
import json
import numpy as np

img = cv2.imread("data_collection/datasets/captures/20261210_140606/full_frame.jpg")
with open("data_collection/config/hole_map.json") as f:
    cfg = json.load(f)

pts = np.array(cfg["roi_points"], dtype="float32")

def order_points(pts):
    xSorted = pts[np.argsort(pts[:, 0]), :]
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost
    rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
    (tr, br) = rightMost
    return np.array([tl, tr, br, bl], dtype="float32")

def sort_holes_row_wise(holes):
    if not holes:
        return []
    with_cy = sorted(holes, key=lambda r: r[1] + r[3] / 2.0)
    median_h = np.median([r[3] for r in with_cy])
    row_tol = max(40.0, median_h * 0.6)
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
            current_mean_y = np.mean([item[1] + item[3] / 2.0 for item in current_row])
    rows.append(current_row)
    sorted_holes = []
    for row in rows:
        row.sort(key=lambda r: r[0] + r[2] / 2.0)
        sorted_holes.extend(row)
    return sorted_holes

rect = order_points(pts)
(tl, tr, br, bl) = rect
avg_w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
avg_h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
warp_w = 1500
warp_h = int(np.clip(round(warp_w * (avg_h / max(avg_w, 1.0))), 250, 1200))

dst = np.array([[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]], dtype="float32")
M = cv2.getPerspectiveTransform(rect, dst)
warped = cv2.warpPerspective(img, M, (warp_w, warp_h))

hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
L_chan, _, _ = cv2.split(lab)
b, g, r = cv2.split(warped.astype(np.float32))
exg = 2 * g - r - b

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
        if y - sy > 45:
            raw_rows.append((sy, y))
if in_row and warp_h - sy > 45:
    raw_rows.append((sy, warp_h))

if raw_rows:
    max_rh = max(y2 - y1 for y1, y2 in raw_rows)
    rows = [(y1, y2) for y1, y2 in raw_rows if (y2 - y1) >= 0.55 * max_rh]
else:
    rows = []

cup_mask = ((L_chan < 145) | (exg > 12) | ((hsv[:, :, 1] > 55) & (L_chan < 220))).astype(np.uint8) * 255
cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

def find_peaks_valley_aware(smooth, min_height=0.14, abs_min_dist=65, ideal_dist=105):
    """Find local maxima; allow closer peaks if a deep white-PVC valley separates them."""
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

    # Group consecutive equal-max plateaus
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
        # Keep both if separated by >= ideal_dist OR if separated by >= abs_min_dist with a clear white PVC valley
        if dist >= ideal_dist or (dist >= abs_min_dist and valley < 0.12):
            peaks.append(c)
        elif smooth[c] > smooth[prev]:
            peaks[-1] = c
    return peaks

raw_holes = []
for row_idx, (y1, y2) in enumerate(rows):
    row_h = y2 - y1
    search_y1 = max(0, y1 - 25)
    search_y2 = min(warp_h, y2 + 25)
    valid_x, valid_y = [], []
    for x in range(0, warp_w, 20):
        col_slice = pvc_clean[search_y1:search_y2, max(0, x-10):min(warp_w, x+10)]
        ys = np.where(col_slice > 0)[0]
        if len(ys) > 0:
            valid_x.append(x)
            valid_y.append(search_y1 + np.median(ys))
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

    peaks = find_peaks_valley_aware(
        smooth,
        min_height=0.14,
        abs_min_dist=max(int(row_h * 0.55), 60),
        ideal_dist=max(int(row_h * 0.85), 85)
    )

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

    print(f"Row {row_idx} (h={row_h}): {len(peaks)} cups -> {peaks}")
    box_size = int(row_h * 0.90)
    for px in peaks:
        cy = int(round(pipe_y_center[min(max(px, 0), warp_w - 1)]))
        bx = int(max(0, px - box_size // 2))
        by = int(max(0, cy - box_size // 2))
        bw = int(min(box_size, warp_w - bx))
        bh = int(min(box_size, warp_h - by))
        raw_holes.append((bx, by, bw, bh))

sorted_holes = sort_holes_row_wise(raw_holes)
vis = warped.copy()
for i, (bx, by, bw, bh) in enumerate(sorted_holes):
    cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2)
    cv2.putText(vis, f"C01_P{i+1:02d}", (bx, max(18, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
cv2.imwrite("scratch/detected_vis4.jpg", vis)
print(f"Total sorted cups: {len(sorted_holes)}")
