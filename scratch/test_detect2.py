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
L_chan, a_chan, b_chan = cv2.split(lab)
b, g, r = cv2.split(warped.astype(np.float32))
exg = 2 * g - r - b

# 1. Strict white PVC mask: high lightness L > 165 and low saturation S < 55
pvc_white = ((L_chan > 165) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
# Close horizontally across holes/plants (width ~140px), keep vertical small so pipes don't merge!
pvc_closed = cv2.morphologyEx(pvc_white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (140, 3)))
pvc_clean = cv2.morphologyEx(pvc_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (60, 25)))
cv2.imwrite("scratch/pvc_clean.jpg", pvc_clean)

# Find connected pipe rows from horizontal profile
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
        if y - sy > 45:  # genuine pipe height
            raw_rows.append((sy, y))
if in_row and warp_h - sy > 45:
    raw_rows.append((sy, warp_h))

# Filter rows that are at least 55% of max row height (removes thin gap artifacts)
if raw_rows:
    max_rh = max(y2 - y1 for y1, y2 in raw_rows)
    rows = [(y1, y2) for y1, y2 in raw_rows if (y2 - y1) >= 0.55 * max_rh]
else:
    rows = []

print(f"Clean pipe rows ({len(rows)}): {rows}")

# Build cup signal across entire warped image:
# Inside a white PVC pipe, a cup/plant is:
#  - Dark hole/rim/pebbles: L < 145
#  - Green/yellow foliage: ExG > 12 or S > 50
cup_mask = ((L_chan < 145) | (exg > 12) | ((hsv[:, :, 1] > 55) & (L_chan < 220))).astype(np.uint8) * 255
cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
cv2.imwrite("scratch/cup_mask.jpg", cup_mask)

vis = warped.copy()
all_cups = []

for row_idx, (y1, y2) in enumerate(rows):
    row_h = y2 - y1
    # Track exact pipe y-center smoothly across x using pvc_clean in [max(0, y1-25) : min(warp_h, y2+25)]
    search_y1 = max(0, y1 - 25)
    search_y2 = min(warp_h, y2 + 25)
    pipe_y_center = np.zeros(warp_w, dtype=np.float32)
    valid_x = []
    valid_y = []
    for x in range(0, warp_w, 20):
        col_slice = pvc_clean[search_y1:search_y2, max(0, x-10):min(warp_w, x+10)]
        ys = np.where(col_slice > 0)[0]
        if len(ys) > 0:
            valid_x.append(x)
            valid_y.append(search_y1 + np.median(ys))
    if len(valid_x) >= 3:
        # Smooth quadratic polynomial fit to follow lens barrel curve accurately
        poly = np.poly1d(np.polyfit(valid_x, valid_y, 2))
        xs_all = np.arange(warp_w)
        pipe_y_center = poly(xs_all)
    else:
        pipe_y_center[:] = (y1 + y2) / 2.0

    # Sample cup_mask strictly within +/- 0.35 * row_h of tracked centerline!
    half_band = int(row_h * 0.35)
    col_energy = np.zeros(warp_w, dtype=np.float32)
    for x in range(warp_w):
        cy = int(round(pipe_y_center[x]))
        by1 = max(0, cy - half_band)
        by2 = min(warp_h, cy + half_band)
        if by2 > by1:
            col_energy[x] = np.mean(cup_mask[by1:by2, x] > 0)

    # Smooth along x with Gaussian-like box filter (~31px)
    k_len = max(21, int(row_h * 0.25) | 1)
    smooth = np.convolve(col_energy, np.ones(k_len) / k_len, mode='same')

    # Find peaks above 0.14 with min distance ~ 0.85 * row_h
    min_dist = max(int(row_h * 0.85), 70)
    peaks = []
    half_win = min_dist // 2
    for x in range(25, warp_w - 25):
        val = smooth[x]
        if val > 0.14:
            win = smooth[max(0, x - half_win):min(warp_w, x + half_win + 1)]
            if val >= np.max(win):
                if not peaks or (x - peaks[-1] >= min_dist):
                    peaks.append(x)
                elif val > smooth[peaks[-1]]:
                    peaks[-1] = x

    # Check if there are missed grid spots between peaks (spacing > 1.7 * median_dx)
    if len(peaks) >= 3:
        diffs = np.diff(peaks)
        # Filter diffs that look like single steps (not gaps)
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
                        cand_x = int(round(completed[-1] + m * sub_step))
                        # Only add if there's at least some dark/cup signal or strictly regular gap
                        completed.append(cand_x)
                        print(f"  [Row {row_idx}] Grid-filled missing cup at x={cand_x}")
                completed.append(p)
            peaks = completed

    print(f"Row {row_idx} (h={row_h}): {len(peaks)} cups at x={peaks}")

    box_size = int(row_h * 0.92)
    for px in peaks:
        cy = int(round(pipe_y_center[min(max(px, 0), warp_w - 1)]))
        bx = max(0, px - box_size // 2)
        by = max(0, cy - box_size // 2)
        bw = min(box_size, warp_w - bx)
        bh = min(box_size, warp_h - by)
        all_cups.append((row_idx, bx, by, bw, bh))
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2)
        pid = f"C01_P{len(all_cups):02d}"
        cv2.putText(vis, pid, (bx, max(18, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # Draw green centerline for debug
    for x in range(0, warp_w - 1, 10):
        cv2.circle(vis, (x, int(round(pipe_y_center[x]))), 2, (0, 255, 0), -1)

cv2.imwrite("scratch/detected_vis2.jpg", vis)
print(f"Total cups detected: {len(all_cups)}")
