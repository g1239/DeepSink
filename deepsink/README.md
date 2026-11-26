# Analysis lens

The criterion accepts normalized weights or post-RoPE Q and K. Pass all visible
keys, including the current scale. `from_qk` chunks the queries and keeps one
key-axis softmax per query. Comparisons against uniform use the original census
rounding to four decimals in relative-to-uniform units.

```python
from deepsink.criterion import from_qk

stats = from_qk(query, key, scale=attention_scale)
count, mass, rate, budget = stats.by_source(visible_source_sizes).unbind(-1)
```

## Infinity inputs

Install the dependencies of [Infinity](https://github.com/FoundationVision/Infinity)
and obtain the official Infinity-2B, BSQ32 tokenizer and FLAN-T5-XL files.
Point `DEEPSINK_INFINITY_CONFIG` to a JSON file with the following fields.

```json
{
  "source": "path/to/Infinity",
  "model_path": "path/to/infinity_2b_reg.pth",
  "vae_path": "path/to/infinity_vae_d32reg.pth",
  "text_encoder": "path/to/flan-t5-xl"
}
```

The corresponding environment overrides are `DEEPSINK_INFINITY_SOURCE`,
`DEEPSINK_INFINITY_MODEL_PATH`, `DEEPSINK_INFINITY_VAE_PATH` and
`DEEPSINK_INFINITY_TEXT_ENCODER`. Omit `source` when the official checkout and
its `tools` module are already on the Python import path. The adapter loads
Infinity only when requested and uses the square 13-scale, BF16 CUDA path.

## Mirror controls and frozen reads

```python
from deepsink.cache import fixed_mass, fixed_sink_set, measure_source
from deepsink.flip import compare_cells
from deepsink.infinity import SourceEdit, load_infinity, read_image

runtime, encode_prompt = load_infinity()
condition = encode_prompt("A photograph.")
original, mirrored = runtime.encode_mirror(read_image("image.jpg"), "lr")
source = 1


def collect(bank):
    def observe(read, layer, q, k, v, scale):
        if read >= source:
            bank[read, layer] = measure_source(
                read, runtime.schedule, source, q, k, v, scale
            )

    return observe


native, flipped = {}, {}
snapshots = runtime.capture(
    condition, original, reads=(8,), observe=collect(native), last_read=12
)
runtime.capture(condition, mirrored, observe=collect(flipped), last_read=12)
pair = compare_cells(native[12, 0].mass, flipped[12, 0].mass, 2, 2, "lr")

fixed = {
    layer: fixed_sink_set(native[12, layer]) for layer in range(len(runtime.blocks))
}
fixed_by_age = {
    read - source: [
        fixed_mass(native[read, layer], mask) for layer, mask in fixed.items()
    ]
    for read in range(source, 13)
}
masks = {layer: mask[0] for layer, mask in fixed.items()}
clean = runtime.replay(snapshots[8], matched_kernel=True)
zero = runtime.replay(
    snapshots[8], SourceEdit(source, "zero_v", masks), matched_kernel=True
)
nll, expected_update = runtime.readout(zero, original[8], 8)
```

For `mean_v` and `donor_v`, supply `SourceEdit.values` as a layer-to-tensor
mapping with `[head, source slot, channel]` values from the source's birth.
Capture donor V at `read == source` with the same slot layout. Build the mean
with `mean_value` over the discovery pool and pass an exclusion index for a
discovery recipient. Confirmation recipients use the full fixed pool. Use
`shared_value_recovery` on the native, mean-V and zero-V expected updates. For
`delete`, the additive mask removes selected keys from the denominator. Use
`matched_kernel=True` on the unedited and edited reads to share the masked
attention kernel.

For donor-V analysis, subtract the native expected update from the edited
update. Compare this change with the donor-minus-recipient native update at the
same step, and with the donor-minus-recipient `prefix_sum` at the source's
birth. Use `coarse_reference_alignment` for the non-DC low-frequency band.
Evaluate these alignments at age `read - source` using the same `F12` mask
for all reads of that source. `sample_history` supplies native generated bits
for the same teacher-forced interface on prompt-only inputs.
