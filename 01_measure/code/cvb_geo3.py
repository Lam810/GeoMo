"""GeoMo inference measurements."""
import numpy as np
import cv2
import cvb_decomp as DC

def rec_da3(E, K, D, conf):
    E = np.asarray(E, np.float64)
    K = np.asarray(K, np.float64)
    D = np.asarray(D, np.float64)
    R0, t0 = (E[0, :, :3], E[0, :, 3])
    C0 = -R0.T @ t0
    d0 = float(np.median(D[0]))
    R = [np.round(E[i, :, :3] @ R0.T, 6).tolist() for i in range(len(E))]
    disp = [np.round(R0 @ (-E[i, :, :3].T @ E[i, :, 3] - C0) / max(d0, 1e-06), 6).tolist() for i in range(len(E))]
    return dict(frame_idx=list(range(len(E))), R=R, disp=disp, fx=np.round(K[:, 0, 0], 3).tolist(), conf=[float(np.asarray(c).mean()) for c in conf] if conf is not None else None)

def decomp_from(p, fr):
    D = np.asarray(p.depth, np.float64)
    K = np.asarray(p.intrinsics, np.float64).copy()
    E = np.asarray(p.extrinsics, np.float64)
    h, w = fr[0].shape[:2]
    sy, sx = (h / D.shape[1], w / D.shape[2])
    D = np.stack([cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) for d in D])
    K[:, 0] *= sx
    K[:, 1] *= sy
    g = [cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in fr]
    maps = np.zeros((15, 8, 16, 16), np.float32)
    sd = np.zeros((15, 17), np.float32)
    sh = np.zeros((15, 17), np.float32)
    for i in range(15):
        O = cv2.calcOpticalFlowFarneback(g[i], g[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0) / w
        Rd = DC.rigid_flow(D, K, E, i, i + 1).astype(np.float32)
        Rh = DC.hom_flow(O).astype(np.float32)
        md, sd[i] = DC.decompose(O, Rd)
        mh, sh[i] = DC.decompose(O, Rh)
        for c, x in ((0, O), (2, Rd), (4, Rh)):
            maps[i, c:c + 2] = cv2.resize(x, (16, 16), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        maps[i, 6], maps[i, 7] = (md, mh)
    add = np.tile(np.r_[np.ones(6, bool), np.zeros(2, bool)], 256)
    mg = DC.P.to_groups(maps.reshape(15, 8, -1).transpose(0, 2, 1).reshape(15, -1), add, 15).reshape(16, 256, 8).transpose(0, 2, 1).reshape(16, 8, 16, 16)
    sadd = np.zeros(17, bool)
    sadd[[5, 6, 7, 8, 9, 10, 13, 14]] = True
    return (mg.astype(np.float16), DC.P.to_groups(sd, sadd, 15), DC.P.to_groups(sh, sadd, 15))
