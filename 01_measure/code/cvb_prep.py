"""GeoMo inference measurements."""
import numpy as np
G = 16
ADD = 8

def to_groups(vals, add_mask, P):
    """vals [P,D] per pair (pair i spans [i/P,(i+1)/P]) -> [G,D]: sum (additive) or mean by midpoint group; empty -> nearest"""
    out = np.zeros((G, vals.shape[1]), np.float32)
    mid = ((np.arange(P) + 0.5) / P * G).astype(int).clip(0, G - 1)
    for g in range(G):
        m = mid == g
        if m.any():
            out[g, add_mask] = vals[m][:, add_mask].sum(0)
            out[g, ~add_mask] = vals[m][:, ~add_mask].mean(0)
        else:
            j = int(np.clip(round((g + 0.5) / G * P - 0.5), 0, P - 1))
            out[g] = vals[j]
            out[g, add_mask] = vals[j, add_mask] * P / G
    return out

def homog(a, b, W):
    import cv2
    h = a.shape[0]
    z = np.zeros(12, np.float32)
    p0 = cv2.goodFeaturesToTrack(a, maxCorners=400, qualityLevel=0.01, minDistance=7)
    if p0 is None or len(p0) < 8:
        return z
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st[:, 0] == 1
    z[11] = ok.sum() / 400.0
    if ok.sum() < 8:
        return z
    c = np.array([W / 2, h / 2], np.float32)
    A = (p0[ok, 0] - c) / W
    B = (p1[ok, 0] - c) / W
    Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 1.0 / W)
    if Hm is None:
        return z
    Hm = Hm / Hm[2, 2]
    M = Hm[:2, :2]
    sx = np.hypot(M[0, 0], M[1, 0])
    th = np.arctan2(M[1, 0], M[0, 0])
    R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ M
    sy = R[1, 1]
    k = R[0, 1] / sy if abs(sy) > 1e-06 else 0.0
    P = np.c_[A, np.ones(len(A))] @ Hm.T
    P = P[:, :2] / P[:, 2:3]
    r = np.linalg.norm(P - B, axis=1)
    z[:8] = [Hm[0, 2], Hm[1, 2], np.degrees(th), 0.5 * np.log(max(abs(sx * sy), 1e-09)), np.log(max(abs(sx / sy), 1e-09)) if abs(sy) > 1e-09 else 0, k, Hm[2, 0], Hm[2, 1]]
    z[8] = inl.mean()
    z[9] = np.median(r[inl[:, 0] > 0]) if inl.any() else 0
    z[10] = np.percentile(r, 90)
    return z

def resample(tgt, rel):
    Gs = len(tgt)
    cs = np.concatenate([np.zeros((1, tgt.shape[1])), np.cumsum(tgt, 0)])
    x = np.linspace(0, Gs, G + 1)
    c = np.stack([np.interp(x, np.arange(Gs + 1), cs[:, j]) for j in range(tgt.shape[1])], 1)
    r = rel[np.clip(((np.arange(G) + 0.5) / G * Gs).astype(int), 0, Gs - 1)]
    return (np.diff(c, axis=0), r)
