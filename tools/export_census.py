#!/usr/bin/env python3
"""Export head-wise census means from the paper's packed NPZ archives."""
import argparse
import json
from pathlib import Path

import numpy as np


SITE = Path(__file__).resolve().parents[1]
LAYERS, HEADS, STEPS, INPUTS = 32, 16, 13, 96
PACKED = STEPS * (STEPS + 1) // 2
DATASETS = {"COCO-96": "coco-96.npz", "Parti-96": "parti-96.npz"}


def export(source, output):
    pairs = np.indices((LAYERS, HEADS)).reshape(2, -1).T
    sizes = None
    output.mkdir(parents=True, exist_ok=True)
    index = {
        "binary": "census.bin", "dtype": "<f4",
        "axes": ["layer", "head", "cfg", "packed_step_source"],
        "shape": [LAYERS, HEADS, 2, PACKED],
        "cfg": ["conditional", "unconditional"], "n_inputs": INPUTS,
        "fields": {},
    }
    with (output / index["binary"]).open("wb") as binary:
        for dataset, filename in DATASETS.items():
            with np.load(source / filename, allow_pickle=False) as archive:
                order = np.lexsort((archive["pairs"][:, 1], archive["pairs"][:, 0]))
                np.testing.assert_array_equal(archive["pairs"][order], pairs)
                assert len(archive["ids"]) == INPUTS
                if sizes is None:
                    sizes = archive["sizes"]
                np.testing.assert_array_equal(archive["sizes"], sizes)
                index["fields"][dataset] = {}
                for metric in ("sink_mass", "count"):
                    values = archive[metric]
                    assert values.shape == (INPUTS, LAYERS * HEADS, 2, PACKED)
                    mean = values.mean(axis=0, dtype=np.float64)[order].astype("<f4")
                    index["fields"][dataset][metric] = {
                        "byte_offset": binary.tell(), "byte_length": mean.nbytes,
                    }
                    binary.write(mean.tobytes())
    index["source_sizes"] = sizes.tolist()
    (output / "census.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SITE.parent / "repo/data/head_stats")
    parser.add_argument("--output", type=Path, default=SITE / "static/data")
    args = parser.parse_args()
    export(args.source, args.output)
