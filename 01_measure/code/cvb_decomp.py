"""GeoMo inference measurements."""
import numpy as np
import cv2
import cvb_prep as P
TAU = 1.5 / 504

def rigid_flow(D, K, E, i, j):
    h, w = D[i].shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
    Xc = np.linalg.inv(K[i]) @ pix.T * D[i].reshape(1, -1)
    Xw = E[i][:, :3].T @ (Xc - E[i][:, 3:4])
    Xj = E[j][:, :3] @ Xw + E[j][:, 3:4]
    pj = K[j] @ Xj
    z = np.where(np.abs(pj[2]) < 1e-06, 1e-06, pj[2])
    uv = (pj[:2] / z).T.reshape(h, w, 2)
    return (uv - np.stack([u, v], -1)) / w

def hom_flow(O):
    h, w = O.shape[:2]
    ys, xs = np.meshgrid(np.linspace(0, h - 1, 24), np.linspace(0, w - 1, 24), indexing='ij')
    ys, xs = (ys.round().astype(int).ravel(), xs.round().astype(int).ravel())
    A = np.stack([xs + 0.5, ys + 0.5], 1).astype(np.float32)
    B = A + O[ys, xs] * w
    Hm, _ = cv2.findHomography(A, B, cv2.RANSAC, 1.0)
    if Hm is None:
        return np.zeros_like(O)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pts = np.stack([u, v], -1).reshape(1, -1, 2).astype(np.float32)
    return (cv2.perspectiveTransform(pts, Hm)[0].reshape(h, w, 2) - np.stack([u, v], -1)) / w

def decompose(O, R):
    h, w = O.shape[:2]
    res = O - R
    mag = np.linalg.norm(res, axis=-1)
    gw = 32
    gh = max(4, int(round(h / w * gw)))
    m = cv2.resize(mag, (gw, gh), interpolation=cv2.INTER_AREA)
    mask = (m > max(TAU, 3 * float(np.median(m)))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    yy, xx = np.meshgrid((np.arange(gh) + 0.5) / gh, (np.arange(gw) + 0.5) / gw, indexing='ij')
    prior = np.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / (2 * 0.35 ** 2))
    best, bs = (None, 0.0)
    for c in range(1, n):
        s = float(((lab == c) * prior).sum())
        if s > bs:
            best, bs = (c, s)
    Og = cv2.resize(O, (gw, gh), interpolation=cv2.INTER_AREA)
    Rg = cv2.resize(R, (gw, gh), interpolation=cv2.INTER_AREA)
    Res = Og - Rg
    if best is None:
        sub = (np.abs(xx - 0.5) < 0.2) & (np.abs(yy - 0.5) < 0.2)
        fb = 1.0
    else:
        sub = lab == best
        fb = 0.0
    ys, xs = np.nonzero(sub)
    bg = ~sub
    s = np.zeros(17, np.float32)
    s[:5] = [xs.mean() / gw, ys.mean() / gh, sub.mean(), (xs.max() - xs.min() + 1) / gw, (ys.max() - ys.min() + 1) / gh]
    s[5:7] = Og[sub].mean(0)
    s[7:9] = Og[bg].mean(0) if bg.any() else 0
    s[9:11] = Rg[sub].mean(0)
    mk = mask > 0
    s[11] = mk.mean()
    if mk.any():
        s[12] = np.linalg.norm(Res[mk], axis=-1).mean()
        s[13:15] = Res[mk].mean(0)
    s[15] = np.linalg.norm(Res, axis=-1).mean()
    s[16] = fb
    return (cv2.resize(mask.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA), s)
