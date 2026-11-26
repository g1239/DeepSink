"""Cache frozen LlamaGen visual codes and FLAN-T5-XL caption features."""

import argparse
from pathlib import Path

import torch

from .common import (
    Coco,
    atomic_save,
    cache_entry,
    encode_text,
    image_transform,
    load_text,
    load_vq,
    require_cuda,
)


def prepare(args):
    require_cuda()
    datasets = [Coco(args.coco, split) for split in args.splits]
    tokenizer, encoder = load_text(args.text_encoder)
    captions = [
        item
        for dataset in datasets
        for item in dataset.captions
        if not cache_entry(args.cache, "captions", item["id"]).is_file()
    ]
    captions.sort(key=lambda row: len(row["caption"]))
    for start in range(0, len(captions), args.text_batch):
        rows = captions[start : start + args.text_batch]
        hidden = encode_text(tokenizer, encoder, [row["caption"] for row in rows], 120)
        for row, value in zip(rows, hidden):
            atomic_save(
                value.cpu().clone(), cache_entry(args.cache, "captions", row["id"])
            )
    del encoder

    vq, transform = load_vq(args.vq), image_transform()
    for dataset in datasets:
        images = [
            row
            for row in dataset.images
            if not cache_entry(args.cache, "codes", row["id"]).is_file()
        ]
        for start in range(0, len(images), args.vq_batch):
            rows = images[start : start + args.vq_batch]
            batch = torch.stack(
                [transform(dataset.image(row["file_name"])) for row in rows]
            ).cuda()
            with torch.inference_mode():
                codes = (
                    vq.encode(batch)[2][-1]
                    .reshape(len(rows), 256)
                    .cpu()
                    .to(torch.int16)
                )
            for row, code in zip(rows, codes):
                atomic_save(code.clone(), cache_entry(args.cache, "codes", row["id"]))
        print(f"{dataset.split} cache ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--text-encoder", required=True)
    parser.add_argument("--vq", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--text-batch", type=int, default=256)
    parser.add_argument("--vq-batch", type=int, default=16)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train2017", "val2017"),
        default=["train2017", "val2017"],
    )
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
