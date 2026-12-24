"""GeoMo inference measurements."""
import numpy as np
import cvb_prep as P

def gray(jpgs):
    import cv2
    return [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE) for b in jpgs]

def one(job):
    sid, jpgs = job
    import cv2
    try:
        g = gray(jpgs)
        W = g[0].shape[1]
        Pn = len(g) - 1
        fl = np.zeros((Pn, 16, 16, 2), np.float32)
        hm = np.zeros((Pn, 12), np.float32)
        for i, (a, b) in enumerate(zip(g[:-1], g[1:])):
            f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0) / float(W)
            fl[i] = cv2.resize(f, (16, 16), interpolation=cv2.INTER_AREA)
            hm[i] = P.homog(a, b, W)
        fg = P.to_groups(fl.reshape(Pn, -1), np.ones(512, bool), Pn).reshape(16, 16, 16, 2).transpose(0, 3, 1, 2)
        return (sid, (fg.astype(np.float16), P.to_groups(hm, np.arange(12) < P.ADD, Pn)), 'ok')
    except Exception as e:
        return (sid, None, str(e)[:200])
