"""GeoMo single-clip feature extraction."""
import io, json, os, sys
from pathlib import Path
import numpy as np, torch, cv2
IDX16 = np.linspace(0, 31, 16).round().astype(int)
NEAREST_FALLBACKS = [0]

def _to224(enc88):
    from PIL import Image
    b = io.BytesIO()
    Image.open(io.BytesIO(enc88)).convert('RGB').resize((224, 224), Image.BICUBIC).save(b, 'JPEG', quality=95)
    return b.getvalue()

def jpgs16_from_dir(d):
    """frames32_v2 / acam_frames32 directory (00..31.jpg already stored as w<=256 q88 JPEG): bytes used as stored. Short clips whose
    directory lacks some of the 32 frames use the nearest existing frame index (the same nearest-frame rule frames16 applies when a
    video yields fewer frames); NEAREST_FALLBACKS counts how many frames needed it."""
    have = sorted((int(f[:2]) for f in os.listdir(d) if f.endswith('.jpg') and f[:2].isdigit()))
    if not have:
        raise FileNotFoundError(d)
    out = []
    for j in IDX16:
        jj = j if j in have else min(have, key=lambda x: abs(x - j))
        NEAREST_FALLBACKS[0] += int(jj != j)
        out.append(_to224(open(f'{d}/{jj:02d}.jpg', 'rb').read()))
    return out

def clip_features(jp, M):
    from PIL import Image
    _, (flow, hom), st = M['P3'].one(('x', jp))
    assert st == 'ok', st
    fr_pil = [np.asarray(Image.open(io.BytesIO(b)).convert('RGB')) for b in jp]
    fr = [cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for b in jp]
    x = torch.from_numpy(np.stack(fr_pil)).permute(0, 3, 1, 2)[None].float().to(M['device'])
    with torch.no_grad():
        tr, vs = M['trk'](x, queries=M['QT'], backward_tracking=True)
    mp, stt = M['TR'].group_feats(tr[0].float().cpu().numpy() / 223.0, vs[0].cpu().numpy() > 0.5)
    with torch.no_grad():
        p = M['da3'].inference(fr, process_res=504)
    rd = M['GE'].rec_da3(p.extrinsics, p.intrinsics, p.depth, getattr(p, 'conf', None))
    maps, sD, sH = M['GE'].decomp_from(p, fr)
    geo = M['GF'].geo_vec(rd, M['FL'])
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32))[None]
    X = dict(flow=t(flow), hom=t(hom), tmap=t(np.asarray(mp, np.float16)), tst=t(stt), dmaps=t(maps), dstat=t(sD), geo=t(geo))
    return (X, dict(da3_record=rd, tracks=tr[0].float().cpu().numpy(), vis=vs[0].cpu().numpy()))

def load_models(root, device='cuda', *, floors_path=None):
    tp = Path(root) / 'third_party'
    sys.path[:0] = [str(tp / 'da3stubs'), str(tp / 'Depth-Anything-3-main/src'), str(tp / 'cotracker_src')]
    from cotracker.predictor import CoTrackerPredictor
    from depth_anything_3.api import DepthAnything3
    import cvb_prep3 as P3, cvb_geofeat3 as GF, cvb_track as TR, cvb_geo3 as GE
    g0 = (np.arange(20) + 0.5) / 20 * 223
    g8 = (np.arange(10) + 0.5) / 10 * 223

    def grid(t, g):
        yy, xx = np.meshgrid(g, g, indexing='ij')
        return np.stack([np.full(xx.size, t), xx.ravel(), yy.ravel()], 1)
    q = np.concatenate([grid(0.0, g0), grid(8.0, g8)]).astype(np.float32)
    trk = CoTrackerPredictor(checkpoint=str(tp / 'scaled_offline.pth'), offline=True).to(device).eval()
    da3 = DepthAnything3.from_pretrained(str(Path(root) / 'models/DA3-LARGE-1.1')).to(device).eval()
    floors = json.loads(Path(floors_path or Path(root) / 'data/geo_scale3.json').read_text())
    return dict(P3=P3, GF=GF, TR=TR, GE=GE, trk=trk, da3=da3, QT=torch.from_numpy(q)[None].to(device), FL=floors, device=device)
