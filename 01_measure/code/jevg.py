"""GeoMo inference measurements."""
import numpy as np
import math

def _rotvec(R):
    R = np.asarray(R)
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-06:
        return np.zeros(3)
    if th > math.pi - 0.0001:
        w = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        return w * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th

def _expmap(v):
    th = np.linalg.norm(v)
    if th < 1e-09:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

def _rot_at(Rs, idx, k):
    """rotation (frame-0 -> frame-k camera) at Jev frame k, geodesically interpolated between DA3 frames"""
    j = int(np.searchsorted(idx, k, side='right') - 1)
    j = max(0, min(j, len(idx) - 1))
    if j == len(idx) - 1 or idx[j] == k:
        return Rs[j]
    f = (k - idx[j]) / (idx[j + 1] - idx[j])
    Rrel = Rs[j + 1] @ Rs[j].T
    return _expmap(f * _rotvec(Rrel)) @ Rs[j]

def geo_targets(lab, n_frames, conf_floor=None, noise=None):
    """DA3 per-frame trajectory -> per-group targets for Jev's n_frames (groups = frame pairs).
    rotation: axis-angle (deg) of the TRUE relative rotation R_b R_a^T between the group's frames (no wrap-around);
    displacement / dlog f: differences of linearly interpolated trajectories. Returns tgt [G,7], weight [G,7]."""
    idx = np.asarray(lab['frame_idx'], float)
    Rs = [np.asarray(R, float) for R in lab['R']]
    dp = np.asarray(lab['disp'], float)
    lf = np.log(np.asarray(lab['fx'], float) / lab['fx'][0])
    frames = np.arange(n_frames, dtype=float)
    dpi = np.stack([np.interp(frames, idx, dp[:, j]) for j in range(3)], 1)
    lfi = np.interp(frames, idx, lf)
    G = (n_frames + 1) // 2
    a = np.minimum(np.arange(G) * 2, n_frames - 1)
    b = np.minimum(a + 2, n_frames - 1)
    rot = np.degrees(np.stack([_rotvec(_rot_at(Rs, idx, bb) @ _rot_at(Rs, idx, aa).T) for aa, bb in zip(a, b)]))
    tgt = np.concatenate([rot, dpi[b] - dpi[a], (lfi[b] - lfi[a])[:, None]], 1)
    w = np.ones_like(tgt)
    st = {}
    if conf_floor is not None and lab.get('conf') is not None and (np.mean(lab['conf']) < conf_floor):
        w[:] = 0.0
        st['lowconf'] = st.get('lowconf', 0) + G
    if noise is not None:
        rn = np.linalg.norm(tgt[:, :3], axis=1)
        dn = np.linalg.norm(tgt[:, 3:6], axis=1)
        low = (rn < noise['rot']) & (dn < noise['disp'])
        w[low, :6] = 0.0
        st['below_noise'] = st.get('below_noise', 0) + int(low.sum())
    st['groups'] = st.get('groups', 0) + G
    st['masked_all'] = st.get('masked_all', 0) + int((w.sum(1) == 0).sum())
    return (tgt.astype(np.float32), w.astype(np.float32))
