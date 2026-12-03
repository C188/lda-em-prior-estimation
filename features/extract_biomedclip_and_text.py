"""Extract BiomedCLIP image features and class-name text embeddings (CLIP and BiomedCLIP)
for MedMNIST+ (224px).

By default, models are loaded from Hugging Face Hub:
- microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
- openai/clip-vit-large-patch14

Pass ``--biomedclip-dir`` to load a local snapshot of BiomedCLIP offline with strict
checkpoint verification.

Usage:
    python features/extract_biomedclip_and_text.py [images|text|all]
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from transformers import CLIPModel, CLIPTokenizer

DEFAULT_BIOMEDCLIP_HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"
DATASETS = ["pneumoniamnist", "breastmnist", "retinamnist", "dermamnist", "bloodmnist", "organcmnist"]

# Official MedMNIST INFO label names
CLASSNAMES = {
    "pneumoniamnist": ["normal", "pneumonia"],
    "breastmnist": ["malignant", "normal or benign"],
    "retinamnist": [f"diabetic retinopathy grade {g}" for g in range(5)],
    "dermamnist": [
        "actinic keratoses and intraepithelial carcinoma",
        "basal cell carcinoma",
        "benign keratosis-like lesions",
        "dermatofibroma",
        "melanoma",
        "melanocytic nevi",
        "vascular lesions",
    ],
    "bloodmnist": [
        "basophil",
        "eosinophil",
        "erythroblast",
        "immature granulocytes",
        "lymphocyte",
        "monocyte",
        "neutrophil",
        "platelet",
    ],
    "organcmnist": [
        "bladder",
        "left femur",
        "right femur",
        "heart",
        "left kidney",
        "right kidney",
        "liver",
        "left lung",
        "right lung",
        "pancreas",
        "spleen",
    ],
}
PROMPT = {"clip": "a photo of {}.", "biomedclip": "this is a photo of {}"}


def build_biomedclip_local(bm_dir: Path):
    """Build BiomedCLIP offline from a local Hugging Face snapshot directory."""
    cfg = json.load(open(bm_dir / "open_clip_config.json"))
    txt = bm_dir / "text_hf"
    txt.mkdir(exist_ok=True)
    # Take vocab size from the checkpoint embedding so strict loading checks every other shape.
    sd = torch.load(bm_dir / "open_clip_pytorch_model.bin", map_location="cpu")
    vocab = int(sd["text.transformer.embeddings.word_embeddings.weight"].shape[0])
    del sd
    bert = {
        "architectures": ["BertForMaskedLM"],
        "attention_probs_dropout_prob": 0.1,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "hidden_size": 768,
        "initializer_range": 0.02,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 512,
        "model_type": "bert",
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "pad_token_id": 0,
        "type_vocab_size": 2,
        "vocab_size": vocab,
    }
    json.dump(bert, open(txt / "config.json", "w"), indent=1)
    for f in ("tokenizer.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy(bm_dir / f, txt / f)
    mc = cfg["model_cfg"]
    mc["text_cfg"]["hf_model_name"] = str(txt)
    mc["text_cfg"]["hf_tokenizer_name"] = str(txt)
    cdir = bm_dir / "oc_cfg"
    cdir.mkdir(exist_ok=True)
    json.dump(mc, open(cdir / "biomedclip_local.json", "w"), indent=1)
    open_clip.add_model_config(cdir)
    pp = cfg["preprocess_cfg"]
    model, _, preprocess = open_clip.create_model_and_transforms(
        "biomedclip_local",
        pretrained=str(bm_dir / "open_clip_pytorch_model.bin"),
        image_mean=pp["mean"],
        image_std=pp["std"],
    )
    tok = open_clip.get_tokenizer("biomedclip_local")
    print("BiomedCLIP built locally; vocab", vocab, flush=True)
    return model.cuda().eval(), preprocess, tok


def build_biomedclip(bm_dir=None):
    if bm_dir is not None:
        return build_biomedclip_local(Path(bm_dir))
    model, _, preprocess = open_clip.create_model_and_transforms(DEFAULT_BIOMEDCLIP_HUB)
    tok = open_clip.get_tokenizer(DEFAULT_BIOMEDCLIP_HUB)
    return model.cuda().eval(), preprocess, tok


@torch.no_grad()
def images(model, preprocess, data_dir: Path, out_dir: Path, bs=256):
    for ds in DATASETS:
        dst = out_dir / f"{ds}_biomedclip.npz"
        if dst.exists():
            print("skip", dst)
            continue
        res = {}
        for sp in ("train", "val", "test"):
            arr = np.load(data_dir / ds / f"{sp}_images.npy", mmap_mode="r")
            feats = []
            for i in range(0, len(arr), bs):
                batch = [Image.fromarray(np.asarray(a)).convert("RGB") for a in arr[i : i + bs]]
                x = torch.stack([preprocess(im) for im in batch]).cuda()
                feats.append(model.encode_image(x, normalize=True).float().cpu().numpy())
            res[f"X_{sp}"] = np.concatenate(feats).astype(np.float32)
            res[f"y_{sp}"] = np.load(data_dir / ds / f"{sp}_labels.npy").reshape(-1).astype(int)
            X = res[f"X_{sp}"]
            assert np.isfinite(X).all(), (ds, sp)
            print(
                ds,
                sp,
                X.shape,
                "norm range",
                np.linalg.norm(X, axis=1).min().round(4),
                np.linalg.norm(X, axis=1).max().round(4),
                flush=True,
            )
        np.savez(dst, **res)


@torch.no_grad()
def texts(out_dir: Path, clip_model: str, model=None, tok=None):
    clip = CLIPModel.from_pretrained(clip_model).cuda().eval()
    ctok = CLIPTokenizer.from_pretrained(clip_model)
    for ds in DATASETS:
        p_c = [PROMPT["clip"].format(c) for c in CLASSNAMES[ds]]
        t = clip.get_text_features(**ctok(p_c, padding=True, return_tensors="pt").to("cuda"))
        np.save(out_dir / f"{ds}_clip_text.npy", torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy())
        if model is not None:
            p_b = [PROMPT["biomedclip"].format(c) for c in CLASSNAMES[ds]]
            t = model.encode_text(tok(p_b).cuda(), normalize=True)
            np.save(out_dir / f"{ds}_biomedclip_text.npy", t.float().cpu().numpy())
        print("text", ds, len(CLASSNAMES[ds]), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Extract BiomedCLIP image features and CLIP/BiomedCLIP text features.")
    ap.add_argument("what", nargs="?", default="all", choices=["images", "text", "all"])
    ap.add_argument("--data", default=os.environ.get("MEDMNIST_DIR", "./data/medmnist"))
    ap.add_argument("--out", default=os.environ.get("FEATS_DIR", "./data/feats"))
    ap.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    ap.add_argument("--biomedclip-dir", default=None, help="Optional local BiomedCLIP snapshot directory.")
    args = ap.parse_args()

    data_dir = Path(args.data) / "raw"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, preprocess, tok = build_biomedclip(args.biomedclip_dir)
    if args.what in ("images", "all"):
        images(model, preprocess, data_dir, out_dir)
    if args.what in ("text", "all"):
        texts(out_dir, args.clip_model, model, tok)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
