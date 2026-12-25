<div align="center">

<h1>GeoMo</h1>
<h3>Geometry Is Enough for Camera-Motion Recognition</h3>

<p>
  <a href="https://arxiv.org/abs/2612.41154"><img src="https://img.shields.io/badge/arXiv-2612.41154-b31b1b?logo=arxiv&amp;logoColor=white" height="24" alt="arXiv paper"></a>
  <a href="https://huggingface.co/Zeteng/GeoMo"><img src="https://img.shields.io/badge/Hugging%20Face-Models-ffb000?logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=444444" height="24" alt="Hugging Face models"></a>
  <a href="https://github.com/Lam810/GeoMo"><img src="https://img.shields.io/badge/GitHub-Code-2563eb?logo=github&amp;logoColor=white&amp;labelColor=444444" height="24" alt="GitHub code"></a>
  <a href="https://lam810.github.io/papers/geomo/"><img src="https://img.shields.io/badge/Project-Page-16846a?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZwogIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIKICB3aWR0aD0iMjQiCiAgaGVpZ2h0PSIyNCIKICB2aWV3Qm94PSIwIDAgMjQgMjQiCiAgZmlsbD0ibm9uZSIKICBzdHJva2U9IndoaXRlIgogIHN0cm9rZS13aWR0aD0iMiIKICBzdHJva2UtbGluZWNhcD0icm91bmQiCiAgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIKPgogIDxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjEwIiAvPgogIDxwYXRoIGQ9Ik0xMiAyYTE0LjUgMTQuNSAwIDAgMCAwIDIwIDE0LjUgMTQuNSAwIDAgMCAwLTIwIiAvPgogIDxwYXRoIGQ9Ik0yIDEyaDIwIiAvPgo8L3N2Zz4K&amp;labelColor=444444" height="24" alt="Project page"></a>
</p>

<p><b>Zeteng Lin<sup>1</sup> &nbsp;&middot;&nbsp; Xihui Wu<sup>1,2</sup> &nbsp;&middot;&nbsp; Mengyuan Ding<sup>3</sup></b></p>
<p><sup>1</sup> HKUST (Guangzhou), China &nbsp; <sup>2</sup> Shenzhen University, China<br>
<sup>3</sup> Northeastern University, USA</p>

</div>

GeoMo recognizes 17 camera motions in short video clips. The classifier has 0.94M trainable parameters. The full inference system includes frozen DA3 and CoTracker3 models and has about 437M parameters.

## Access

Request the [checkpoints](https://huggingface.co/Zeteng/GeoMo) using your own institution-issued academic email address (.edu or .edu.xx). Requests are reviewed manually. After approval, sign in with your Hugging Face account.

## Inference

Follow the [inference guide](https://github.com/Lam810/GeoMo/blob/main/REPRODUCE.md) for input preparation and scoring. Use each checkpoint with its matching normalization statistics. The three seeds are independent runs of the same model.

## Results

Scores below are transcribed from the current manuscript. Each benchmark uses its own metric and evaluation subset.

### ShotBench-CM

![ShotBench-CM comparison](assets/comparisons/shotbench.png)

### ACaM synthetic

![ACaM synthetic comparison](assets/comparisons/acam_synthetic.png)

### ACaM real

![ACaM real comparison](assets/comparisons/acam_real.png)

### CineTechBench

![CineTechBench comparison](assets/comparisons/cinetech.png)

### CameraBench

![CameraBench comparison](assets/comparisons/camerabench.png)

### CJ-Synth

![CJ-Synth comparison](assets/comparisons/cj_synth.png)

[Numerical results](assets/comparisons/values.csv). Geometry rows are result-only comparisons.

## Scope and limitations

This release supports inference and scoring. Training scripts, benchmark media and third-party checkpoints are excluded. Obtain the frozen models and benchmark data from their respective providers.

Performance varies across sources and drops on combined motions and questions outside the fixed vocabulary. Report the evaluation subset alongside the score.

The weights are licensed under CC BY-NC 4.0. See the [code notice](https://github.com/Lam810/GeoMo/blob/main/NOTICE.md) and [citation](https://github.com/Lam810/GeoMo/blob/main/CITATION.cff).

## Citation

```bibtex
@misc{lin2026geomo,
  title         = {GeoMo: Geometry Is Enough for Camera-Motion Recognition},
  author        = {Zeteng Lin and Xihui Wu and Mengyuan Ding},
  year          = {2026},
  eprint        = {2612.41154},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.41154},
  url           = {https://arxiv.org/abs/2612.41154}
}
```

[DOI](https://doi.org/10.48550/arXiv.2612.41154)
