"""GeoMo classifier. Inputs are normalized measurement tensors. Outputs are clip and segment logits."""
import torch, torch.nn as nn, torch.nn.functional as F
D_, T_ = (256, 16)

class CNN(nn.Module):

    def __init__(s, cin, d):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(cin, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 1, 1), nn.GELU())
        s.out = nn.Linear(256, d)

    def forward(s, x):
        h = s.net(x)
        return s.out(torch.cat([h.mean((2, 3)), h.amax((2, 3))], -1))

def mlp(i, d):
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))

class CoreF(nn.Module):

    def __init__(s, d=D_, T=T_, nc=17):
        super().__init__()
        s.cam_flow = CNN(10, d)
        s.trk = CNN(5, d)
        s.tst = mlp(8, d)
        s.hom = mlp(12, d)
        s.geo = mlp(18, d)
        s.ln_in = nn.LayerNorm(d)
        s.pos = nn.Parameter(torch.zeros(T, d))
        s.typ = nn.Parameter(torch.zeros(4, d))
        s.cls = nn.Parameter(torch.zeros(d))
        s.tin = nn.Linear(d, d)
        s.tcn = nn.ModuleList([nn.Conv1d(d, d, 3, padding=1)])
        s.clsmlp = mlp(d, d)
        s.ln = nn.LayerNorm(d)
        s.head_clip = nn.Linear(d, nc)
        s.head_grp = nn.Linear(d, nc)

    def forward(s, X):
        f = X['flow'].float()
        B, T = f.shape[:2]
        dm = X['dmaps'].float()
        O, R, RH = (dm[:, :, 0:2] * 10, dm[:, :, 2:4] * 10, dm[:, :, 4:6] * 10)
        f = f * 10
        cam_in = torch.cat([f, f - f.mean((3, 4), keepdim=True), O, R, RH], 2)
        tm = X['tmap'].float()
        dxy = tm[:, :, :2] * 10
        vis = tm[:, :, 2:3]
        mean = (dxy * vis).sum((3, 4), keepdim=True) / vis.sum((3, 4), keepdim=True).clamp(min=1)
        p1 = s.cam_flow(cam_in.flatten(0, 1)).view(B, T, -1)
        p2 = s.trk(torch.cat([dxy, vis, (dxy - mean) * vis], 2).flatten(0, 1)).view(B, T, -1) + s.tst(X['tst'].float())
        cam = p1 + p2 + s.hom(X['hom'].float()) + s.geo(X['geo'].float())
        z = s.tin(s.ln_in(cam) + s.pos[:T] + s.typ[0])
        for cv in s.tcn:
            z = z + F.gelu(cv(z.transpose(1, 2)).transpose(1, 2))
        h = s.ln(torch.cat([s.cls.expand(B, 1, -1) + s.clsmlp(z.mean(1, keepdim=True)), z], 1))
        return dict(clip=s.head_clip(h[:, 0]), grp=s.head_grp(h[:, 1:]))

def load(ckpt, device='cpu'):
    m = CoreF()
    sd = torch.load(ckpt, map_location=device)
    own = set(m.state_dict())
    m.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=True)
    return m.to(device).eval()

def standardise(X, stat):
    """X raw feature tensors -> model inputs. CoreF masks the reserved coordinates 8-15 BEFORE standardisation."""
    out = {}
    for k, v in X.items():
        v = v.float()
        if k == 'geo':
            v = v.clone()
            v[..., 8:16] = 0
        out[k] = (v - stat[k][0].to(v.device)) / stat[k][1].to(v.device) if k in stat else v
    return out
