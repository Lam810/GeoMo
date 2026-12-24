"""GeoMo inference measurements."""
import numpy as np
import cv2
G = 16
TF = np.linspace(0, 1, 16)
TG = np.linspace(0, 1, G + 1)

def interp(tr, t):
    i = min(int(np.searchsorted(TF, t, side='right') - 1), 14)
    w = (t - TF[i]) / (TF[i + 1] - TF[i])
    return tr[i] * (1 - w) + tr[i + 1] * w

def vis_at(vs, t):
    i = min(int(np.searchsorted(TF, t, side='right') - 1), 14)
    return vs[i] & vs[i + 1]

def group_feats(tr, vs):
    mp = np.zeros((G, 3, 20, 20), np.float32)
    st = np.zeros((G, 8), np.float32)
    for g in range(G):
        a, b = (interp(tr, TG[g]), interp(tr, TG[g + 1]))
        v = vis_at(vs, TG[g]) & vis_at(vs, TG[g + 1])
        d = b - a
        mp[g, 0] = (d[:400, 0] * v[:400]).reshape(20, 20)
        mp[g, 1] = (d[:400, 1] * v[:400]).reshape(20, 20)
        mp[g, 2] = v[:400].reshape(20, 20)
        st[g, 3] = v.mean()
        if v.sum() >= 8:
            A = a[v].astype(np.float32)
            B = b[v].astype(np.float32)
            Hm, _ = cv2.findHomography(A, B, cv2.RANSAC, 0.01)
            if Hm is not None:
                P = cv2.perspectiveTransform(A[None], Hm)[0]
                r = np.linalg.norm(P - B, axis=1)
                st[g, :3] = [np.median(r), np.percentile(r, 90), r.mean()]
            S, _ = cv2.estimateAffinePartial2D(A - 0.5, B - 0.5, method=cv2.LMEDS)
            if S is not None:
                sc = float(np.hypot(S[0, 0], S[1, 0]))
                st[g, 4:] = [S[0, 2], S[1, 2], np.degrees(np.arctan2(S[1, 0], S[0, 0])), np.log(max(sc, 1e-06))]
    return (mp, st)
