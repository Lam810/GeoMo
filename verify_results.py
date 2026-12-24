"""Verify fixed GeoMo predictions against a question manifest."""
import argparse,json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).parent/"05_decode/code"))
from cvb_score import option_scores,credit,CL17

def average_precision(y,s):
    y=np.asarray(y,dtype=bool);s=np.asarray(s,float)
    if not y.any():return float("nan")
    o=np.argsort(-s,kind="mergesort");y=y[o];s=s[o]
    ends=np.r_[np.nonzero(np.diff(s))[0],len(s)-1]
    tp=np.cumsum(y)[ends]
    return float((np.diff(np.r_[0,tp])*tp/(ends+1)).sum()/y.sum())

def evaluate(q,path,task):
    with np.load(path,allow_pickle=False) as z:
        ix={v:i for i,v in enumerate(z["ids"].tolist())}
        grp=z["grp"].astype(np.float32);clip=np.maximum(z["clip"],grp.max(1))
        missing={e["vid"] for e in q}-ix.keys()
        if missing:raise ValueError(f"Missing predictions for {len(missing)} videos")
        if task=="mcq":
            scores=[credit(option_scores(e["opts"],clip[ix[e["vid"]]],grp[ix[e["vid"]]]),e["gold"])[0] for e in q]
            return dict(accuracy=100*float(np.mean(scores)),n=len(q))
        prim=sorted({e["primitive"] for e in q});ap={}
        for p in prim:
            rows=[e for e in q if e["primitive"]==p]
            ap[p]=100*average_precision([e["gold_yes"] for e in rows],[clip[ix[e["vid"]],CL17.index(p)] for e in rows])
        return dict(mAP=float(np.nanmean(list(ap.values()))),AP=ap,n=len(q))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions",type=Path,required=True)
    p.add_argument("--predictions",type=Path,nargs="+",required=True)
    p.add_argument("--task",choices=["mcq","binary"],required=True)
    a=p.parse_args();q=json.loads(a.questions.read_text(encoding="utf8"))
    out=[evaluate(q,f,a.task) for f in a.predictions];key="accuracy" if a.task=="mcq" else "mAP"
    print(json.dumps(dict(per_seed=out,mean=float(np.mean([x[key] for x in out]))),indent=2))
if __name__=="__main__":main()
