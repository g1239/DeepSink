# Appendix J tiny models

[Table configuration](configs/shared.json) · [Infinity](configs/infinity.json) · [LlamaGen](configs/llamagen.json)

The models share the COCO train2017 image order and the selected caption on
every exposure. Use seed A or C for a matched architecture pair. For Infinity
variant comparisons, use the same seed for the baseline and each variant
(B or C in the paper). The default endpoint is 18,483 updates. The learning rate
uses the 60-epoch schedule at every endpoint.

## Setup

Use CUDA with BF16, a CUDA-compatible PyTorch and torchvision, and FLAN-T5-XL
on disk. The source runtime used PyTorch 2.8, torchvision 0.23 and
Transformers 4.46.3. Install Transformers and SentencePiece for the text encoder. Install the [official Infinity dependencies](https://github.com/FoundationVision/Infinity)
for the next-scale model and its BSQ32 tokenizer. The raster model needs the
official `vq_ds16_t2i.pt` tokenizer. [LlamaGen weights](https://github.com/FoundationVision/LlamaGen)

Set the following shell variables to your local files or directories.

- `COCO` contains `train2017`, `val2017`, and the caption JSON files in `annotations/`.
- `INFINITY` is the Infinity source checkout.
- `BSQ` is the Infinity tokenizer checkpoint.
- `VQ` is the LlamaGen tokenizer checkpoint.
- `T5` is the local FLAN-T5-XL model and tokenizer directory.

## Train

```sh
python -m tiny.train infinity --seed A --arm baseline --coco "$COCO" \
  --infinity-source "$INFINITY" --vae "$BSQ" --text-encoder "$T5" \
  --output outputs/tiny/infinity-A

python -m tiny.prepare_llamagen --coco "$COCO" --vq "$VQ" --text-encoder "$T5" \
  --cache outputs/tiny/raster-inputs

python -m tiny.train llamagen --seed A --coco "$COCO" \
  --cache outputs/tiny/raster-inputs --output outputs/tiny/llamagen-A
```

For Infinity change `--arm` to `prope50`, `nope`, `fixed`, `dynamic`,
`sink_bias`, or `output_gate`. p-RoPE retains the high-frequency half of
each spatial axis. Register arms use four fixed or dynamic registers.
`--steps 36965` trains to the 40-epoch endpoint on the same schedule. Use
`--resume` with a checkpoint from the same arm and seed to extend a run.

## Compare matched checkpoints

```sh
python -m tiny.compare --coco "$COCO" \
  --infinity-checkpoint outputs/tiny/infinity-A/step-018483.pt \
  --llamagen-checkpoint outputs/tiny/llamagen-A/step-018483.pt \
  --infinity-source "$INFINITY" --vae "$BSQ" --text-encoder "$T5" \
  --vq "$VQ" --cache outputs/tiny/raster-inputs --output outputs/tiny/pair-A.json
```

The script measures the earliest-five sink mass and count shares, the
same-cell and mirror-cell rates after pixel-space re-encoding, and the change
in per-position NLL after zeroing the earliest sink values. Raster reads use the
last 32-target window and each query's own number of visible keys.
Repeat `--infinity-checkpoint` to compare matched Infinity variants. The script
reports their visual-key mass share and the learned bias's attention share.

The LlamaGen transformer and VQ tokenizer code retain the
[LlamaGen MIT notice](../LICENSES/LlamaGen.txt). The Infinity-derived
attention code retains the [Infinity MIT notice](../LICENSES/Infinity.txt).
