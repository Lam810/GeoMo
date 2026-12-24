"""GeoMo union and ordered-option scoring, with fractional tie credit."""
import math
import numpy as np
from cvb_parse import parse, CL17, CL19, Opt
CI = {c: i for i, c in enumerate(CL19)}
EPS = 1e-06
_P = {}

def parsed(o):
    if o not in _P:
        _P[o] = parse(o)
    return _P[o]

def _comp_p(comp, p):
    return 1.0 - float(np.prod([1.0 - p[CI[c]] for c in comp]))

def _stage_score(stage, p, U, mode):
    ps = [min(max(_comp_p(c, p), EPS), 1 - EPS) for c in stage if not isinstance(c, Opt)]
    if mode == 'min':
        return math.log(min(ps))
    s = sum((math.log(x) for x in ps))
    if mode == 'set':
        own = {c for comp in stage for c in comp}
        s += sum((math.log(max(1 - p[CI[c]], EPS)) for c in U - own))
    return s

def option_scores(opts, clip_p, grp_p=None, mode='set'):
    """opts: option strings; clip_p [17]; grp_p [G,17] or None. Returns list of float or None (unparseable)."""
    P = [parsed(o) for o in opts]
    U = {c for x in P if x for st in x for comp in st for c in comp if CI[c] < len(clip_p)}
    seq = grp_p is not None and any((x and len(x) >= 2 for x in P))
    out = []
    for x in P:
        if x is not None and any((CI[c] >= len(clip_p) for st in x for comp in st for c in comp)):
            x = None
        if x is None:
            out.append(None)
            continue
        if not seq:
            merged = []
            for st in x:
                for c in st:
                    k = next((i for i, x in enumerate(merged) if tuple(x) == tuple(c)), None)
                    if k is None:
                        merged.append(c)
                    elif isinstance(merged[k], Opt) and (not isinstance(c, Opt)):
                        merged[k] = c
            out.append(_stage_score(merged, clip_p, U, mode))
            continue
        G = len(grp_p)
        K = len(x)
        if G < 2 * K:
            out.append(None)
            continue
        gs = np.array([[_stage_score(st, grp_p[g], U, mode) for g in range(G)] for st in x])
        cs = np.concatenate([np.zeros((K, 1)), np.cumsum(gs, 1)], 1)
        best = -1e+18

        def rec(k, start, acc):
            nonlocal best
            if k == K - 1:
                if G - start >= 2:
                    best = max(best, (acc + (cs[k, G] - cs[k, start]) / (G - start)) / K)
                return
            for end in range(start + 2, G - 2 * (K - 1 - k) + 1):
                rec(k + 1, end, acc + (cs[k, end] - cs[k, start]) / (end - start))
        rec(0, 0, 0.0)
        out.append(best)
    return out

def credit(scores, gold):
    """expected accuracy with uniform ties; unparseable = lowest; all unparseable -> chance"""
    n = len(scores)
    if all((s is None for s in scores)):
        return (1.0 / n, np.ones(n) / n)
    v = np.array([-1e+30 if s is None else s for s in scores])
    m = (v == v.max()).astype(float)
    p = m / m.sum()
    return (float(p[gold]), p)

def cb_yes(qlabel, clip_p):
    """CameraBench: Yes iff p(class) > 0.5; None if the question has no class"""
    if qlabel is None or qlabel not in CI:
        return None
    return bool(clip_p[CI[qlabel]] > 0.5)
