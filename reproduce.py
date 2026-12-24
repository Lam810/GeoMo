"""Run GeoMo inference on cached frames or measured features."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
CODE = [p for p in sorted(ROOT.glob('[0-9][0-9]_*/code')) if p.is_dir()]
CHECKPOINTS = ROOT / 'results' / 'checkpoints'

def inference(args):
    import numpy as np
    import torch
    from corefm__coref_module import load, standardise
    checkpoint = CHECKPOINTS / f'geomo_seed{args.seed}.pt'
    stat_path = ROOT / 'results/normalization' / f'seed{args.seed}' / 'stat.pt'
    model = load(checkpoint, args.device)
    stats = torch.load(stat_path, map_location=args.device, weights_only=True)
    if args.features:
        shapes = {'flow': (16, 2, 16, 16), 'dmaps': (16, 8, 16, 16), 'tmap': (16, 3, 20, 20), 'tst': (16, 8), 'hom': (16, 12), 'geo': (16, 18)}
        with np.load(args.features, allow_pickle=False) as features:
            raw = {}
            for key, shape in shapes.items():
                value = features[key]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f'{key} must contain finite numbers with shape {shape}')
                raw[key] = torch.as_tensor(value, dtype=torch.float32)[None]
    else:
        with redirect_stdout(sys.stderr):
            from corefm__features import clip_features, jpgs16_from_dir, load_models
            frames = jpgs16_from_dir(args.frames)
            extractors = load_models(args.model_root, args.device, floors_path=ROOT / 'results/data/geo_scale3.json')
            raw, _ = clip_features(frames, extractors)
    from cvb_score import CL17, option_scores
    with torch.inference_mode():
        logits = model(standardise({key: value.to(args.device) for key, value in raw.items()}, stats))
        segment = logits['grp'].sigmoid()[0].cpu().numpy()
        union = np.maximum(logits['clip'].sigmoid()[0].cpu().numpy(), segment.max(axis=0))
    result = {'seed': args.seed, 'labels': CL17, 'union': union.tolist(), 'segments': segment.tolist()}
    if args.option:
        result['option_scores'] = option_scores(args.option, union, segment)
    print(json.dumps(result, indent=2, allow_nan=False))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    predict = commands.add_parser('infer', help='predict from cached frames or raw feature tensors')
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--features', type=Path, help='NPZ of raw inputs for one clip')
    inputs.add_argument('--frames', type=Path, help='directory with cached 00.jpg through 31.jpg')
    predict.add_argument('--model-root', type=Path, help='root for frozen DA3/CoTracker3 dependencies')
    predict.add_argument('--seed', type=int, choices=range(3), default=0)
    predict.add_argument('--device', default='cpu')
    predict.add_argument('--option', action='append', help='motion option, repeat in question order')
    args = parser.parse_args()
    if args.command == 'infer':
        if args.frames and (not args.model_root):
            parser.error('--frames requires --model-root')
        if args.frames:
            missing = [f'{index:02}.jpg' for index in range(32) if not (args.frames / f'{index:02}.jpg').is_file()]
            if missing:
                parser.error(f"missing cached frames: {', '.join(missing)}")
        sys.path[:0] = [str(path) for path in CODE]
        inference(args)
        return
if __name__ == '__main__':
    main()
