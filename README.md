# Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression

[arXiv](https://arxiv.org/abs/2612.01437) · [Project page](https://g1239.github.io/DeepSink/) · [Head browser](https://g1239.github.io/DeepSink/#head-browser) · [Data](data/README.md)

![Figure 1: attention sinks in next-scale generation](assets/teaser.png)

Attention sinks in next-scale visual autoregression are anchored and aging: early sinks are fixed by the model's grid yet carry image content, and each frozen KV cache we follow, from 4×4 to 24×24, shifts scale by scale from synthesizing new content to referencing what the image already contains.

In next-scale image generators, attention sinks are not idle outlets. They are where the model reads back its own past.

## Background

- **Next-scale generation.** Infinity-2B builds an image in 13 steps, from a 1×1 token map to 64×64. Each step predicts every token of the next, finer grid in parallel.
- **Written once, read many times.** A scale's keys and values (K/V) are computed once and never updated. Every later step attends to all cached scales and to itself in a single softmax: 10,521 keys at the final step.
- **Attention sinks.** A few keys draw a disproportionate share of attention whatever the query looks for. Here a key is a sink if it gets at least 4× the uniform share on average and more than 2× from most queries, with uniform meaning 1/N over all N visible keys.
- **Why this setting.** In a text sequence the first token is the first position, the first key written and a fixed piece of content all at once. Next-scale prediction separates the three, so each can be tested on its own: mirror the image to move content across a fixed grid, follow one frozen cache to hold the write fixed, and swap what the sinks write to change only their content.

## Findings

### 1. A few early sinks take most of the sink attention

Count the sinks and the newest, largest grid seems to dominate. Weigh them by attention and the picture reverses.

<img src="assets/finding1-count-mass.webp" width="560" alt="At the final step, 1×1 and 2×2 account for 65–69% of sink mass and 7–8% of sink count.">

Early and later sinks are different objects. Count the sinks and the newest grid dominates; weigh them and the two earliest scales (1×1, 2×2) still hold 65–69% of all sink mass at the final step, with only 7–8% of the count. One early sink weighs 41–47 times a current-scale sink, and the two kinds come mainly from different layers (24–31 vs. 0–7).

### 2. Early sinks are anchored to the grid, yet carry content

Mirror the image and its content moves, but the 2×2 sinks stay in their cells. Mirror only the position encoding of the queries and the sinks move.

<img src="assets/finding2-query-phase.webp" width="560" alt="Mirroring the queries' horizontal RoPE phase moves the 2×2 sink from the right column to the left in 192 of 192 generations, with no measurable change in MUSIQ or MANIQA.">

Mirror the image and the 2×2 sinks stay put: a sink's original cell predicts its attention after the flip better than the mirror cell on 96/96 prompts; mirror the query's RoPE phase and they move (192/192). Yet they are not empty: 9.2% of the scale's slots carry 60% of its transferable content effect.

### 3. Each frozen cache changes role as the image grows

When a cache is new, later steps use it to add new detail. As finer scales pile on top, the same unchanged cache is read as a coarse reminder of the layout the image already has.

<img src="assets/finding3-aging.png" width="560" alt="Across cache ages 0 to 7, the whole 12×12 cache's alignment with new content falls from 0.70 to 0.11, while its fixed sinks' coarse reference alignment rises from 0.27 to 0.83.">

Every frozen cache from 4×4 to 24×24 ages: its alignment with new content falls from 0.62–0.73 at birth to 0.03–0.29 at the last step, while its alignment with a coarse view of what the image already contains reaches 0.69–0.98. Up to 16×16, the sinks carry this reference.

The figure follows the 12×12 cache, averaged over COCO-96 and Parti-96. Alignment is the cosine between the prediction change from a value swap and a target direction: the donor image's new detail at this step (grey), or the coarse layout the image had when the cache was written (purple).

## Beyond Infinity-2B

The main measurements repeat in four further pretrained next-scale text-to-image models (paper appendix R).

| Model | Two earliest scales: sink mass / count | 2×2 sinks stay after a flip | 12×12 cache, new-content alignment: birth → final | Grids where the sinks carry more of the reference |
| --- | --- | --- | --- | --- |
| STAR-T2I D30-1024 | 73.1% / 7.4% | 96/96 | 0.62 → 0.19 | 4×4, 5×5 |
| Switti-1024-AR | 75.5% / 15.3% | 96/96 | 0.63 → 0.04 | 4×4–7×7 |
| HART-0.7B-1024 (autoregressive–diffusion hybrid) | 11.7% / 3.1%† | 96/96 | 0.51 → 0.11 | 4×4–12×12 |
| Infinity-8B-1024 | 16.4% / 1.5% | 96/96 | 0.55 → 0.03 | 6×6‡ |
| Infinity-2B (main model) | 65–69% / 7–8% | 96/96 | 0.69 → 0.10 | 4×4–16×16 |

† Among visual sinks. HART's 300 text-conditioning slots hold most of the sink mass, and its first cached visual grid is 2×2.
‡ Infinity-8B packs 2×2 VAE cells into one position, so its 6×6 source covers the 12×12 VAE grid; this entry rests on the native readout.

## Engineering takeaway

- **Cache compression must retain the early scales.** They hold most of the sink mass (65–69%), carry image content, and, together with the next few coarse scales, provide a reference for later scales to read back.
- **gpt-oss-style sink bias and gated attention cannot be carried over directly.** These designs assume sinks are idle outlets. In next-scale models the sinks carry content. In a tiny next-scale model trained under the same conditions, a learnable sink bias received only 0.14% of the attention. The early scales still held 39–48% of sink mass, and zeroing their values did not become cheaper.

## What's in this repository

| Path | Contents |
| --- | --- |
| [`deepsink/`](deepsink/README.md) | The analysis lens: sink criterion over all visible keys, image mirroring, frozen-cache reads and K/V edits, Infinity-2B adapter |
| [`scripts/`](scripts/) | One-command Figure 2 reproduction, data download and census export |
| [`notebooks/`](notebooks/count_vs_mass.ipynb) | Executed notebook for Figure 2 |
| [`data/`](data/README.md) | COCO-96 and Parti-96 input lists, array layout and data terms |
| [`tiny/`](tiny/README.md) | Appendix J: tiny next-scale and raster models, attention variants and matched comparisons |
| [`tests/`](tests/) | CPU tests for the criterion, mirroring, cache reads and edits |

## Installation

Requires Python 3.10 or newer.

```sh
pip install -e .
```

CUDA experiments need [Infinity](https://github.com/FoundationVision/Infinity) and its official weights, obtained separately. See the [analysis lens](deepsink/README.md) and [Appendix J training and matched comparisons](tiny/README.md).

## Quickstart: reproduce Figure 2 on CPU

Download the 512-head census (76 MB), then run the script:

```sh
bash scripts/download_data.sh
python scripts/reproduce_count_mass.py
```

The script writes `outputs/count_vs_mass.png` and prints the step-12 shares of the two earliest scales:

```text
COCO-96 step-12 early share | mass 65.44% | count 7.26%
Parti-96 step-12 early share | mass 68.82% | count 8.05%
```

The [executed notebook](notebooks/count_vs_mass.ipynb) reproduces the same figure and numbers.

## Using the sink criterion

The criterion takes post-RoPE queries and keys, or normalized attention weights, over all visible keys, including the current scale.

```python
import torch
from deepsink.criterion import from_qk

torch.manual_seed(0)
sizes = [1, 4, 16]  # visible keys of the 1×1, 2×2 and 4×4 grids at step 2
query = torch.nn.functional.normalize(torch.randn(16, 64), dim=-1)
key = torch.nn.functional.normalize(torch.randn(sum(sizes), 64), dim=-1)
key[0] = torch.nn.functional.normalize(query.mean(0), dim=0)  # a key every query favors

stats = from_qk(query, key, scale=16.0)
count, mass, rate, budget = stats.by_source(sizes).unbind(-1)
print(count.tolist())  # [1.0, 0.0, 0.0]: one sink, on the 1×1 grid
```

For mirror controls, frozen-cache reads and the mean-V, zero-V, delete and donor-V edits on Infinity-2B, see the [analysis lens](deepsink/README.md).

## Data

The census covers 96 COCO val2017 images and 96 PartiPrompts prompts, all 32 layers × 16 heads, both CFG branches and steps 0–12. The statistics are released under CC BY 4.0; see the [array layout and data terms](data/README.md). The [head browser](https://g1239.github.io/DeepSink/#head-browser) on the project page shows the same per-head means.

## Citation

```bibtex
@article{wang2026anchored,
  title={Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression},
  author={Wang, Ziyang and Yao, Chenxu and Tian, Yu and Lu, Qixi and Huang, Lei and Zeng, Xinyi and Zhang, Xianlin and Gao, Xiang and Zhu, Jiahao and Zhang, Xuling and Li, Xueming and Zhang, Yue},
  journal={arXiv preprint arXiv:2612.01437},
  year={2026}
}
```

## License and acknowledgements

Code is [Apache-2.0](LICENSE). The tiny-model code keeps the [LlamaGen](LICENSES/LlamaGen.txt) and [Infinity](LICENSES/Infinity.txt) MIT notices. We build on [Infinity](https://github.com/FoundationVision/Infinity), [STAR](https://arxiv.org/abs/2406.10797), [Switti](https://arxiv.org/abs/2412.01819) and [HART](https://arxiv.org/abs/2410.10812), and use inputs from [COCO](https://cocodataset.org/) and [PartiPrompts](https://arxiv.org/abs/2206.10789) ([license](data/LICENSE.PartiPrompts)).
