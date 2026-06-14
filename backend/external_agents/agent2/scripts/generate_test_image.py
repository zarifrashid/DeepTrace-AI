from pathlib import Path
import cv2
import numpy as np

out = Path("samples/synthetic_agent2_test.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
h, w = 512, 768
y, x = np.mgrid[0:h, 0:w]
img = np.zeros((h, w, 3), dtype=np.uint8)
img[..., 0] = np.clip(35 + x / w * 100, 0, 255).astype(np.uint8)
img[..., 1] = np.clip(55 + y / h * 90, 0, 255).astype(np.uint8)
img[..., 2] = 130
cv2.ellipse(img, (w // 2, h // 2), (120, 160), 0, 0, 360, (180, 150, 125), -1)
cv2.circle(img, (w // 2 - 45, h // 2 - 35), 11, (20, 20, 20), -1)
cv2.circle(img, (w // 2 + 45, h // 2 - 35), 11, (20, 20, 20), -1)
cv2.ellipse(img, (w // 2, h // 2 + 55), (50, 16), 0, 0, 180, (70, 60, 70), 3)
for yy in range(h // 2 - 120, h // 2 + 120, 8):
    for xx in range(w // 2 - 100, w // 2 + 100, 8):
        if ((xx + yy) // 8) % 2 == 0:
            img[yy:yy+4, xx:xx+4] = np.clip(img[yy:yy+4, xx:xx+4] + 38, 0, 255)
cv2.imwrite(str(out), img)
print(f"Created {out}")
