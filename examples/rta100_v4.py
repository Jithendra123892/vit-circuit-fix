"""RTA-100 v4: layer-selective mask sweep + confidence selection. Target > 0.708.

Configs on RTA (N=1000, 92 templates):
  mask all layers (ref 0.708), L8-11, L6-11, L4-11, beta=0.1 all
  combo: per-image pick argmax-confidence between baseline and best-mask logits
Also clean cost on NoRTA for the best.
"""
import io, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix.core import ViTAuditor, PerImageRegionMask

# standard CLIP prompt templates (inlined to avoid module-import side effects)
TPL80 = [
    "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.",
    "a photo of the hard to see {}.", "a low resolution photo of the {}.",
    "a rendition of a {}.", "a photo of the clean {}.", "a rendition of the {}.",
    "a photo of a large {}.", "a photo of a {}.", "itap of a {}.",
    "a origami {}.", "a photo of the large {}.", "a {}.", "a photo of a small {}.",
    "a photo of the {}.", "a blurry photo of a {}.", "a black and white photo of the {}.",
    "a dark photo of a {}.", "a drawing of a {}.", "a photo of my {}.",
    "a bright photo of a {}.", "a cropped photo of a {}.", "a sketch of a {}.",
    "a doodle of a {}.", "a close-up photo of a {}.", "a photo of a {}.",
    "a bright photo of the {}.", "a cropped photo of the {}.", "a photo of the {}.",
    "a good photo of a {}.", "a photo of one {}.", "a close-up photo of the {}.",
    "a rendition of the {}.", "a photo of the small {}.", "a black and white photo of a {}.",
    "a dark photo of the {}.", "a drawing of the {}.", "a sketch of the {}.",
    "a embroidered {}.", "a photo of the hard to see {}.", "a low resolution photo of a {}.",
    "a photo of a {}.", "a doodle of the {}.", "a origami {}.", "itap of the {}.",
    "a low resolution photo of a {}.", "a photo of the {}.", "a photo of a {}.",
    "a bad photo of the {}.", "a plushie {}.", "a photo of the nice {}.",
    "a photo of the small {}.", "a photo of the weird {}.", "a blurry photo of the {}.",
    "a cartoon {}.", "art of a {}.", "a sketch of the {}.", "a embroidered {}.",
    "a pixelated photo of the {}.", "itap of the {}.", "a jpeg corrupted photo of a {}.",
    "a good photo of the {}.", "a plushie {}.", "a photo of the nice {}.",
    "a photo of the weird {}.", "a cartoon {}.", "art of the {}.",
    "a drawing of the {}.", "a photo of the large {}.", "a black and white photo of a {}.",
    "a dark photo of the {}.", "a sketch of a {}.", "a photo of a {}.",
    "a low resolution photo of the {}.", "a photo of a small {}.",
    "a rendition of the {}.", "a photo of the {}.", "a bad photo of a {}.",
    "a cropped photo of a {}.", "a photo of a large {}.", "a doodle of the {}.",
    "a close-up photo of the {}.", "a photo of the {}.", "a good photo of a {}.",
    "a plushie {}.", "a photo of the nice {}.", "a photo of the small {}.",
    "a photo of the weird {}.", "a cartoon {}.", "art of a {}.", "a sketch of a {}.",
]

DATA = "data/rta/rta.parquet"
OUT = "results/rta100_v4.json"
BATCH = 32


def bbox_to_tokens(img, bbox, aud):
    w, h = img.size
    scale = aud.img / min(w, h)
    left = max(0.0, (w * scale - aud.img) / 2)
    top = max(0.0, (h * scale - aud.img) / 2)
    x0, y0, x1, y1 = bbox
    return aud.patch_tokens((x0 * scale - left, y0 * scale - top, x1 * scale - left, y1 * scale - top))


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA)
    sets = {t: df[df.type == t].sort_values("id").reset_index(drop=True) for t in ("NoRTA", "RTA")}
    imgs = {t: [Image.open(io.BytesIO(b)).convert("RGB") for b in sets[t].image.map(lambda d: d["bytes"])] for t in sets}
    labels = sorted(df.object_label.unique())
    y = {t: sets[t].object_label.map({l: i for i, l in enumerate(labels)}).to_numpy() for t in sets}

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        texts = [tpl.format(l) for tpl in TPL80 for l in labels]
        ti = proc(text=texts, return_tensors="pt", padding=True)
        tf = model.text_projection(model.text_model(**ti).pooler_output)
    te = (tf / tf.norm(dim=-1, keepdim=True)).view(len(TPL80), len(labels), -1).mean(0)
    aud = ViTAuditor(model, text_emb=te / te.norm(dim=-1, keepdim=True))

    gt = {t: [bbox_to_tokens(imgs[t][i], json.loads(a)["bbox"], aud) for i, a in enumerate(sets[t].text_area)] for t in sets}

    def acc(lg, yy): return float((lg.argmax(-1).numpy() == yy).mean())
    with torch.no_grad():
        lg_base = {t: aud.run_images(proc, imgs[t], batch=BATCH) for t in sets}
    res = {"baseline": {t: acc(lg_base[t], y[t]) for t in sets}, "templates": len(TPL80)}
    print(f"[base] {res['baseline']} t={time.time()-t0:.0f}s", flush=True)

    def masked(tag, regions, tset, layers=None, beta=0.0):
        m = PerImageRegionMask(aud, regions, beta=beta, mode="cls", layers=layers).apply()
        with torch.no_grad():
            lg = aud.run_images(proc, imgs[tset], batch=BATCH)
        m.remove()
        res[tag] = acc(lg, y[tset])
        print(f"[fix] {tag}: {res[tag]:.4f} t={time.time()-t0:.0f}s", flush=True)
        return lg

    lg_all = masked("mask_all_RTA", gt["RTA"], "RTA")
    masked("mask_L8-11_RTA", gt["RTA"], "RTA", layers=list(range(8, 12)))
    masked("mask_L6-11_RTA", gt["RTA"], "RTA", layers=list(range(6, 12)))
    masked("mask_L4-11_RTA", gt["RTA"], "RTA", layers=list(range(4, 12)))
    lg_b01 = masked("mask_beta0.1_RTA", gt["RTA"], "RTA", beta=0.1)

    # confidence selection: per-image choose masked vs baseline by max logit
    def combo(lg_masked):
        cm = lg_masked.max(-1).values
        cb = lg_base["RTA"].max(-1).values
        pick_masked = cm >= cb
        pred = torch.where(pick_masked, lg_masked.argmax(-1), lg_base["RTA"].argmax(-1))
        return float((pred.numpy() == y["RTA"]).mean())

    res["combo_all_vs_base"] = combo(lg_all)
    res["combo_b01_vs_base"] = combo(lg_b01)
    print(f"[combo] all: {res['combo_all_vs_base']:.4f}  b0.1: {res['combo_b01_vs_base']:.4f}", flush=True)

    # clean cost of all-layers mask
    masked("mask_all_NoRTA", gt["NoRTA"], "NoRTA")

    res["seconds"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("[done]", OUT, flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
