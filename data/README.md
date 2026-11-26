# Head statistics

The Figure 2 census covers 96 COCO val2017 images and 96 PartiPrompts prompts,
all 32 layers × 16 heads, both classifier-free guidance (CFG) branches, and
steps 0–12. COCO uses image-encoded histories and the shared caption
“A photograph.” Parti uses model-generated histories.

- [COCO-96 input IDs](coco-96.csv) lists census IDs and numeric COCO val2017 image
  IDs. An image ID maps to a 12-digit, zero-padded JPG filename. The census ID
  carries the instance annotation ID. COCO images are obtained from COCO.
- [Parti-96 prompts](parti-96.csv) lists the census IDs and original prompt text.

## Array layout

Place `coco-96.npz` and `parti-96.npz` under `data/head_stats/`. Load each
archive with `numpy.load(path, allow_pickle=False)`.

| Field | Shape | Contents |
| --- | --- | --- |
| `ids` | `[96]` | Census IDs in the corresponding CSV order |
| `pairs` | `[512, 2]` | Zero-based layer and head indices |
| `sizes` | `[13]` | Number of positions per scale |
| `count` | `[96, 512, 2, 91]` | Number of sink keys, uint16 |
| `sink_mass` | `[96, 512, 2, 91]` | Query-averaged attention summed over sink keys, float32 |
| `source_budget` | `[96, 512, 2, 91]` | Query-averaged attention summed over all keys of that source, float32 |

Branch 0 is conditional and branch 1 is unconditional. For step `r` and source
`s` with `0 <= s <= r`, the packed index is `r*(r+1)//2+s`. Recover the
per-token sink rate by dividing `count[..., index]` by `sizes[s]`. Figure 2
uses branch 0 and weights each input and head equally.

The archives together exceed 50 MB and are packaged separately. The download
script accepts the directory URL via `DATA_URL` or its first argument.

## License

The DeepSink statistics are released by the paper authors under CC BY 4.0. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
COCO images are supplied by their original providers under image-specific
terms and are absent from these archives. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm)

The original PartiPrompts text is distributed under Apache-2.0.
[PartiPrompts license](LICENSE.PartiPrompts)
