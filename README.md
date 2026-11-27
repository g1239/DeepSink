![Figure 1: attention sinks in next-scale generation](assets/teaser.png)

Attention sinks in next-scale visual autoregression are anchored and aging: early sinks are fixed by the model's grid yet carry image content, and each frozen KV cache we follow, from 4×4 to 24×24, shifts scale by scale from synthesizing new content to referencing what the image already contains.

1. Early and later sinks are different objects. Count the sinks and the newest grid dominates; weigh them and the two earliest scales (1×1, 2×2) still hold 65–69% of all sink mass at the final step, with only 7–8% of the count. One early sink weighs 41–47 times a current-scale sink, and the two kinds come mainly from different layers (24–31 vs. 0–7).
2. Mirror the image and the 2×2 sinks stay put: a sink's original cell predicts its attention after the flip better than the mirror cell on 96/96 prompts; mirror the query's RoPE phase and they move (192/192). Yet they are not empty: 9.2% of the scale's slots carry 60% of its transferable content effect.
3. Every frozen cache from 4×4 to 24×24 ages: its alignment with new content falls from 0.62–0.73 at birth to 0.03–0.29 at the last step, while its alignment with a coarse view of what the image already contains reaches 0.69–0.98. Up to 16×16, the sinks carry this reference.

[arXiv](<ARXIV_URL>) · [Project page](https://g1239.github.io/DeepSink/)

## Installation

Requires Python 3.10 or newer.

```sh
pip install -e .
```

For CUDA experiments, install [Infinity](https://github.com/FoundationVision/Infinity) and obtain its official weights separately. See the [analysis lens](deepsink/README.md) and [Appendix J training and matched comparisons](tiny/README.md).

## Reproduce Figure 2

```sh
python scripts/reproduce_count_mass.py
```

This CPU command writes `outputs/count_vs_mass.png` and prints the step-12 shares. The [executed notebook](notebooks/count_vs_mass.ipynb) reproduces the same figure and numbers.

## Data download

```sh
bash scripts/download_data.sh
```

See the [array layout, input lists and data terms](data/README.md). Code is [Apache-2.0](LICENSE).

## BibTeX

```bibtex
@article{wang2026anchored,
  title={Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression},
  author={Wang, Ziyang and Yao, Chenxu and Tian, Yu and Lu, Qixi and Huang, Lei and Zeng, Xinyi and Zhang, Xianlin and Gao, Xiang and Zhu, Jiahao and Zhang, Xuling and Li, Xueming and Zhang, Yue},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```
