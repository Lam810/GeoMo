# GeoMo inference

After approval, install the dependencies and authenticate using a read token.

~~~sh
python -m pip install -r requirements.txt
python -c "from huggingface_hub import login; login()"
python scripts/download_checkpoints.py
~~~

## Inference with the archived checkpoints

Run from the repository root. The CPU classifier path uses Python 3.11, PyTorch and NumPy. Use a NumPy version compatible with your PyTorch build (for example, NumPy 1.26 with older PyTorch wheels built against NumPy 1.x).

```sh
python reproduce.py infer --features clip.npz --seed 0 --option "pan left" --option "static"
```

The NPZ contains one clip's **raw, pre-normalisation** tensors from Sections 3.4 and B. Save the arrays without a batch axis.

| Key | Shape | Content |
|---|---|---|
| `flow` | 16 脳 2 脳 16 脳 16 | Farneback field |
| `dmaps` | 16 脳 8 脳 16 脳 16 | Observed, rigid and homography flow, followed by two cached masks |
| `tmap` | 16 脳 3 脳 20 脳 20 | Track displacement and visibility |
| `tst` | 16 脳 8 | Track statistics |
| `hom` | 16 脳 12 | Homography descriptor |
| `geo` | 16 脳 18 | Trajectory descriptor |

The classifier constructs the ten flow and five track channels from these cached tensors. The command masks the eight reserved coordinates before applying the matching seed's `stat.pt`. It emits 17 union scores, all 16 segment scores and, when supplied, scores for the answer options as JSON on stdout. Frozen-model diagnostics go to stderr. The decoder uses the fixed ontology and the same option-scoring function as the evaluator.

For a complete benchmark cache directory with `00.jpg` through `31.jpg`:

```sh
python reproduce.py infer --frames path/to/clip-cache --model-root /path/to/cvbase --device cuda
```

Prepare the frames using the Section B benchmark stride and cache settings. The loader selects the 16 listed cache positions and reproduces the 224-square JPEG conversion used by the feature pack. For this path, install compatible OpenCV and Pillow plus the DA3 and CoTracker3 dependencies in the CUDA environment used for the paper. The recorded cluster stack used PyTorch 2.6, OpenCV 4.13 and Transformers 5.12. The model root needs this layout:

```text
models/DA3-LARGE-1.1/
third_party/Depth-Anything-3-main/src/
third_party/cotracker_src/cotracker/
third_party/scaled_offline.pth
third_party/da3stubs/                   # if required by the archived DA3 setup
```

The CoTracker queries use a 20 脳 20 grid at frame 0 and a 10 脳 10 grid at frame 8, as recorded in [the measurement script](01_measure/code/cvb_track.py). The feature loader uses the archived [trajectory floors](results/data/geo_scale3.json).

## Scoring

With the paper parser, an undirected crane label has no automatic pedestal mapping. If any option parses into multiple stages, the question uses segment scores. Otherwise it uses the union of clip and segment predictions. Unparsed options rank last. The credit function splits ties and assigns 1/N if all N options fail to parse.

Use the same question set for each seed and average their scores. For CameraBench, compute AP at distinct score thresholds within each primitive before averaging across primitives.


## Recompute stored predictions

For multiple-choice questions, provide a JSON list with vid, opts and gold (zero-based). Each prediction NPZ contains ids, clip (N x 17) and grp (N x 16 x 17), as probabilities. Use exactly the benchmark question IDs and question text.

~~~sh
python verify_results.py --task mcq --questions questions.json --predictions seed0.npz seed1.npz seed2.npz
~~~

For binary CameraBench questions, each manifest entry contains vid, primitive (an exact CL17 name), and gold_yes (boolean). The same NPZ format is used. Select --task binary to compute tie-aware AP per primitive and the mean AP separately for each seed, then average across seeds. This tool does not compute confidence intervals. It rejects missing predictions.
