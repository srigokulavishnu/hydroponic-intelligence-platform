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
w_top = np.linalg.norm(tr - tl)
w_bot = np.linalg.norm(br - bl)
h_left = np.linalg.norm(bl - tl)
h_right = np.linalg.norm(br - tr)
avg_w = (w_top + w_bot) / 2.0
avg_h = (h_left + h_right) / 2.0

warp_w = 1500
warp_h = int(np.clip(round(warp_w * (avg_h / max(avg_w, 1.0))), 250, 1200))
print(f"Computed warp size: {warp_w} x {warp_h} (native avg {avg_w:.1f} x {avg_h:.1f})")

dst = np.array([
    [0, 0],
    [warp_w - 1, 0],
    [warp_w - 1, warp_h - 1],
    [0, warp_h - 1]
], dtype="float32")
M = cv2.getPerspectiveTransform(rect, dst)
warped = cv2.warpPerspective(img, M, (warp_w, warp_h))
cv2.imwrite("scratch/warped_proportional.jpg", warped)

# Analyze white PVC pipe rows in warped image
hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
b, g, r = cv2.split(warped.astype(np.float32))
exg = 2 * g - r - b

# White PVC pipe mask: high Value, low Saturation
# Also holes/plants inside pipe break the white mask, so closing horizontally fills the pipe!
white_mask = ((hsv[:, :, 2] > 145) & (hsv[:, :, 1] < 70)).astype(np.uint8) * 255
# Close horizontally to bridge across holes & leaves inside each PVC pipe
horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (120, 5))
pipe_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, horiz_kernel)
# Open vertically to remove small bright reflections between pipes
vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
pipe_mask = cv2.morphologyEx(pipe_mask, cv2.MORPH_OPEN, vert_kernel)

cv2.imwrite("scratch/pipe_mask.jpg", pipe_mask)

# Find pipe rows via row-wise white fraction
row_profile = np.mean(pipe_mask > 0, axis=1)
in_row = False
rows = []
start_y = 0
for y in range(warp_h):
    if row_profile[y] > 0.45 and not in_row:
        in_row = True
        start_y = y
    elif row_profile[y] <= 0.45 and in_row:
        in_row = False
        if y - start_y > 25:
            rows.append((start_y, y))
if in_row and warp_h - start_y > 25:
    rows.append((start_y, warp_h))

print(f"Detected {len(rows)} pipe rows: {rows}")

# Inside each pipe row, detect ALL non-PVC features (dark holes + brown pebbles + green/yellow leaves)
vis = warped.copy()
all_cups = []
for row_idx, (y1, y2) in enumerate(rows):
    cy_row = (y1 + y2) // 2
    row_h = y2 - y1
    band = warped[y1:y2, :]
    bhsv = hsv[y1:y2, :]
    bexg = exg[y1:y2, :]
    
    # Cup/Plant indicator:
    # 1. Dark (empty hole / shadow / net-cup rim): V < 140
    # 2. Saturated color (green/yellow leaf or brown pebbles): S > 55 and V < 220
    # 3. Excess green: exg > 15
    dark = (bhsv[:, :, 2] < 140)
    colored = (bhsv[:, :, 1] > 50) & (bhsv[:, :, 2] < 225)
    green = (bexg > 15)
    cup_signal = (dark | colored | green).astype(np.uint8) * 255
    
    # Restrict vertically to inner 70% of the pipe strip to ignore brick edges above/below pipe
    margin = max(2, int(row_h * 0.15))
    cup_signal[:margin, :] = 0
    cup_signal[-margin:, :] = 0
    
    # Morphological clean + connect parts of same plant/cup
    k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cup_signal = cv2.morphologyEx(cup_signal, cv2.MORPH_OPEN, k_clean)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cup_signal = cv2.morphologyEx(cup_signal, cv2.MORPH_CLOSE, k_close)
    
    # Also compute column projection inside the center band of this pipe
    col_energy = np.mean(cup_signal > 0, axis=0)
    
    # Find peaks along X (1D peak detection with minimum distance!)
    # Smooth col_energy slightly
    kernel_1d = np.ones(21) / 21.0
    smooth = np.convolve(col_energy, kernel_1d, mode='same')
    
    # Expected cup width ~ row_h * 0.65 (square net cup roughly fits inside PVC pipe width)
    min_dist = max(int(row_h * 0.9), 60)
    peaks = []
    # Find local maxima above threshold 0.12
    for x in range(10, warp_w - 10):
        if smooth[x] > 0.12 and smooth[x] == np.max(smooth[max(0, x-min_dist//2):min(warp_w, x+min_dist//2+1)]):
            if not peaks or (x - peaks[-1] >= min_dist):
                peaks.append(x)
            elif smooth[x] > smooth[peaks[-1]]:
                peaks[-1] = x
    print(f"Row {row_idx} (y={y1}..{y2}, h={row_h}): {len(peaks)} peaks at x={peaks}")
    
    box_w = int(row_h * 0.85)
    box_h = int(row_h * 0.85)
    for px in peaks:
        bx = max(0, px - box_w // 2)
        by = max(0, cy_row - box_h // 2)
        bw = min(box_w, warp_w - bx)
        bh = min(box_h, warp_h - by)
        all_cups.append((row_idx, bx, by, bw, bh))
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2)
        pid = f"C01_P{len(all_cups):02d}"
        cv2.putText(vis, pid, (bx, max(15, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

cv2.imwrite("scratch/detected_vis.jpg", vis)
print(f"Total cups detected: {len(all_cups)}")
