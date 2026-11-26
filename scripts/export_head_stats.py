"""Pack the per-input source census and retain only public input metadata."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ["count", "sink_mass", "per_token_rate", "source_budget"]


def export(census, output):
    output.mkdir(parents=True, exist_ok=True)
    for dataset in ("coco", "parti"):
        files = sorted(census.glob(f"{dataset}-*.sources.npz"))
        if len(files) != 96:
            raise ValueError(f"Expected 96 {dataset} inputs, found {len(files)}")
        counts, masses, budgets, inputs = [], [], [], []
        for path in files:
            identity = path.name.removesuffix(".sources.npz")
            row = json.loads(path.with_name(f"{identity}.json").read_text())["row"]
            if dataset == "coco":
                image_id = int(Path(row["source_image_path"]).stem)
                if image_id != int(row["cluster_id"]):
                    raise ValueError(f"Inconsistent image ID for {identity}")
                inputs.append({"id": identity, "image_id": image_id})
            else:
                inputs.append({"id": identity, "prompt": row["caption"]})

            with np.load(path, allow_pickle=False) as archive:
                pairs = archive["pairs"]
                sizes = archive["sizes"]
                values = archive["values"]
                expected_pairs = np.array(
                    [(l, h) for l in range(32) for h in range(16)]
                )
                if (
                    archive["metrics"].tolist() != METRICS
                    or values.shape != (13, 512, 2, 13, 4)
                    or not np.array_equal(pairs, expected_pairs)
                    or sizes.tolist()
                    != [s**2 for s in (1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64)]
                ):
                    raise ValueError(f"Unexpected census layout in {path.name}")
                # Pack only visible sources, in read-major order.
                visible = np.tri(len(sizes), dtype=bool)
                packed = values.transpose(1, 2, 0, 3, 4)[:, :, visible]
                count, mass, rate, budget = np.moveaxis(packed, -1, 0)
                packed_sizes = np.broadcast_to(sizes, visible.shape)[visible]
                if not np.allclose(rate, count / packed_sizes, rtol=1e-7, atol=0):
                    raise ValueError(f"Inconsistent per-token rate in {path.name}")
                counts.append(count.astype(np.uint16))
                masses.append(mass)
                budgets.append(budget)

        np.savez_compressed(
            output / f"{dataset}-96.npz",
            ids=np.array([row["id"] for row in inputs]),
            pairs=pairs.astype(np.uint8),
            sizes=sizes.astype(np.uint16),
            count=np.stack(counts),
            sink_mass=np.stack(masses),
            source_budget=np.stack(budgets),
        )
        with (output.parent / f"{dataset}-96.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(inputs[0]),
                lineterminator="\n",
                quoting=csv.QUOTE_ALL,
            )
            writer.writeheader()
            writer.writerows(inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.census, args.output)
