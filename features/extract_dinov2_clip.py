"""Extract frozen DINOv2-base and CLIP ViT-L/14 image features for MedMNIST+ (224px).

Features are L2-normalized over the official train/val/test splits; grayscale images
are replicated to 3 channels. Each model uses its own fast torchvision image processor
on GPU.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel, CLIPModel

DEFAULT_MODELS = {
    "dinov2": "facebook/dinov2-base",
    "clip": "openai/clip-vit-large-patch14",
}


def to_tensor(a):
    """Convert uint8 [N, H, W] or [N, H, W, 3] array to contiguous [N, 3, H, W] tensor."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    if t.ndim == 3:
        t = t[:, None].expand(-1, 3, -1, -1)
    else:
        t = t.permute(0, 3, 1, 2)
    return t.contiguous()


@torch.no_grad()
def embed(imgs, kind, model, proc, bs=128):
    """Extract L2-normalized embeddings using each model's fast torchvision processor on GPU."""
    out = []
    for i in range(0, len(imgs), bs):
        x = proc(images=to_tensor(imgs[i : i + bs]), return_tensors="pt", device="cuda")
        if kind == "dinov2":
            f = model(**x).pooler_output
        else:
            f = model.get_image_features(**x)
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Extract DINOv2 and CLIP features for MedMNIST+ 224px.")
    ap.add_argument("--data", default=os.environ.get("MEDMNIST_DIR", "./data/medmnist"))
    ap.add_argument("--out", default=os.environ.get("FEATS_DIR", "./data/feats"))
    ap.add_argument("--datasets", default="breastmnist,retinamnist,pneumoniamnist,organcmnist,dermamnist,bloodmnist")
    ap.add_argument("--kinds", default="dinov2,clip")
    ap.add_argument("--dinov2-model", default=DEFAULT_MODELS["dinov2"])
    ap.add_argument("--clip-model", default=DEFAULT_MODELS["clip"])
    args = ap.parse_args()

    models = {"dinov2": args.dinov2_model, "clip": args.clip_model}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for kind in args.kinds.split(","):
        if kind == "dinov2":
            model = AutoModel.from_pretrained(models[kind]).cuda().eval()
        else:
            model = CLIPModel.from_pretrained(models[kind]).cuda().eval()
        proc = AutoImageProcessor.from_pretrained(models[kind], use_fast=True)
        for ds in args.datasets.split(","):
            dst = out / f"{ds}_{kind}.npz"
            if dst.exists():
                continue
            raw = Path(args.data) / "raw" / ds
            res = {}
            for sp in ("train", "val", "test"):
                res[f"X_{sp}"] = embed(np.load(raw / f"{sp}_images.npy", mmap_mode="r"), kind, model, proc)
                res[f"y_{sp}"] = np.load(raw / f"{sp}_labels.npy").reshape(-1).astype(int)
            np.savez(dst, **res)
            print(
                f"{ds} {kind}: " + " ".join(f"{sp}={res['X_' + sp].shape}" for sp in ("train", "val", "test")),
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
    print("ALL_DONE")


if __name__ == "__main__":
    main()
