"""Shared COCO exposure order and frozen input encoders."""

import json
import random
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
from PIL import Image

CONFIGS = Path(__file__).with_name("configs")


def config(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


class Coco:
    def __init__(self, root, split):
        self.root = Path(root)
        self.split = split
        annotations = json.loads(
            (self.root / "annotations" / f"captions_{split}.json").read_text()
        )
        self.images = sorted(annotations["images"], key=lambda item: item["id"])
        self.captions = sorted(annotations["annotations"], key=lambda item: item["id"])
        by_image = defaultdict(list)
        for item in self.captions:
            by_image[item["image_id"]].append((item["id"], item["caption"]))
        self.by_image = by_image

    def epoch(self, epoch, seed):
        images = self.images.copy()
        rng = random.Random((seed << 32) + epoch)
        rng.shuffle(images)
        for item in images:
            identity = item["id"]
            caption_id, caption = rng.choice(self.by_image[identity])
            yield identity, item["file_name"], caption_id, caption

    def stream(self, exposure, seed):
        epoch, offset = divmod(exposure, len(self.images))
        while True:
            yield from islice(self.epoch(epoch, seed), offset, None)
            epoch, offset = epoch + 1, 0

    def image(self, filename):
        with Image.open(self.root / self.split / filename) as image:
            return image.convert("RGB")


def image_transform():
    from torchvision.transforms import (
        CenterCrop,
        Compose,
        InterpolationMode,
        Normalize,
        Resize,
        ToTensor,
    )

    return Compose(
        [
            Resize(256, interpolation=InterpolationMode.LANCZOS),
            CenterCrop(256),
            ToTensor(),
            Normalize(0.5, 0.5),
        ]
    )


def load_text(path):
    from transformers import AutoTokenizer, T5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encoder = (
        T5EncoderModel.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    return tokenizer, encoder


@torch.no_grad()
def encode_text(tokenizer, encoder, captions, max_length):
    tokens = tokenizer(
        captions,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to("cuda")
    features = encoder(**tokens).last_hidden_state
    lengths = tokens.attention_mask.sum(1).tolist()
    return [row[:length] for row, length in zip(features, lengths)]


def compact_text(features):
    lengths = [len(row) for row in features]
    offsets = torch.tensor([0, *lengths], dtype=torch.int32, device=features[0].device)
    return (
        torch.cat(features).float().contiguous(),
        lengths,
        offsets.cumsum(0, dtype=torch.int32),
        max(lengths),
    )


def raster_text(features):
    batch = len(features)
    padded = features[0].new_zeros((batch, 120, 2048))
    valid = torch.zeros((batch, 120), dtype=torch.bool, device=padded.device)
    for index, row in enumerate(features):
        padded[index, -len(row) :] = row
        valid[index, -len(row) :] = True
    return padded, valid


def raster_mask(valid):
    mask = torch.ones((375, 375), dtype=torch.bool, device=valid.device).tril()
    mask = mask.expand(len(valid), -1, -1).clone()
    mask[:, :, :120] &= valid[:, None, :]
    mask.diagonal(dim1=-2, dim2=-1).fill_(True)
    return mask[:, None]


def load_vq(path):
    from .llamagen_vq import VQ_16

    model = (
        VQ_16(codebook_size=16384, codebook_embed_dim=8)
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True
    )
    return model


def cache_entry(root, kind, identity):
    return root / kind / str(identity // 1000) / f"{identity}.pt"


def atomic_save(value, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(destination)


def require_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Tiny training and measurement require CUDA with BF16 support"
        )
