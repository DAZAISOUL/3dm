# Clean the base-colour atlas: (1) fill the unused gutter with the nearest island colour (no dark bleed at seams / mip levels),
# (2) remove isolated dark specks inside body-skin islands (median outlier replace). Face/hair/cloth islands are left alone for (2).
import numpy as np, cv2
m = np.load('/home/claude/rigdata/mesh.npz'); P = m['P']; UV = m['UV'].astype(np.float64); I = m['I'].reshape(-1, 3).astype(np.int64)
cls = np.load('/home/claude/rigdata/cls.npy'); T = 4096
img = cv2.imread('/home/claude/rigdata/img1.png', cv2.IMREAD_COLOR)           # BGR
used = np.zeros((T, T), np.uint8); body = np.zeros((T, T), np.uint8)
reg = (P[:, 1] < 1.42) & (P[:, 1] > 0.42)
bt = reg[I].all(1) & (cls[I] == 1).any(1)      # body-height triangles with at least one skin-coloured vertex (speckle vertices are dark, so do not require all skin)
xy = np.round(UV * T - 0.5).astype(np.int32)
for k, t in enumerate(I):
    pts = xy[t]; cv2.fillConvexPoly(used, pts, 255)
    if bt[k]: cv2.fillConvexPoly(body, pts, 255)
print('used texels %.1f%%  body-skin texels %.1f%%' % (used.mean() / 2.55, body.mean() / 2.55))
# (2) specks inside body skin; compare each texel to the median of its 7x7 neighbourhood, replace dark outliers
used_d = cv2.dilate(used, np.ones((3, 3), np.uint8))
med = cv2.medianBlur(img, 7); lum = lambda a: a @ np.array([.114, .587, .299], np.float32)
L = lum(img.astype(np.float32)); Lm = lum(med.astype(np.float32))
bad = (body > 0) & (L < 0.72 * Lm) & (Lm > 120)
print('speck texels replaced:', int(bad.sum()))
img2 = img.copy(); img2[bad] = med[bad]
# second pass for 2-3 texel clusters
med2 = cv2.medianBlur(img2, 11); L2 = lum(img2.astype(np.float32)); Lm2 = lum(med2.astype(np.float32)); bad2 = (body > 0) & (L2 < 0.75 * Lm2) & (Lm2 > 120); img2[bad2] = med2[bad2]; print('second pass:', int(bad2.sum()))
# (1) gutter fill: nearest used texel
hole = (used_d == 0).astype(np.uint8)
dist, lab = cv2.distanceTransformWithLabels(hole, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
ys, xs = np.where(hole == 0); lut = np.zeros((lab.max() + 1, 2), np.int32); lut[lab[ys, xs]] = np.stack([ys, xs], 1)
hy, hx = np.where(hole > 0); src = lut[lab[hy, hx]]; img2[hy, hx] = img2[src[:, 0], src[:, 1]]
cv2.imwrite('/home/claude/rigdata/img1_fixed.png', img2); print('written')
