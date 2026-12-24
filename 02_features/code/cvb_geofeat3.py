"""GeoMo trajectory descriptor with fixed checkpoint padding."""
import numpy as np
import jevg
import cvb_prep as P

def geo_vec(rd, FL):
    v = np.zeros((16, 18), np.float32)
    nz = FL['da3']['noise']
    sg = np.array([nz['rot_dim']] * 3 + [nz['disp_dim']] * 3 + [nz['dlogf']]) * 3
    tgt, w = jevg.geo_targets(rd, int(max(rd['frame_idx'])) + 1, conf_floor=FL['da3']['conf_floor'], noise=nz)
    z, rel = P.resample(tgt / sg, (w > 0).any(1).astype(np.float32))
    v[:, :7] = z
    v[:, 7] = rel
    v[:, 16] = float(np.mean(rd['conf'])) if rd.get('conf') else 0.0
    v[:, 17] = 1.0
    return v
