"""RTA-100 v3: full 80-template CLIP prompt ensemble + gt/auto mask.
Goal: push absolute RTA accuracy past the published 70.8 (nTAS).
"""
import io, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix.core import ViTAuditor, PerImageRegionMask
from examples.rta100_v2 import TEMPLATES  # noqa  (placeholder, replaced below)

# standard CLIP 80 prompt templates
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
OUT = "results/rta100_v3.json"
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
    print(f"[model] {len(TPL80)} templates", flush=True)

    gt = {t: [bbox_to_tokens(imgs[t][i], json.loads(a)["bbox"], aud) for i, a in enumerate(sets[t].text_area)] for t in sets}

    def acc(lg, yy): return float((lg.argmax(-1).numpy() == yy).mean())
    with torch.no_grad():
        base = {t: acc(aud.run_images(proc, imgs[t], batch=BATCH), y[t]) for t in sets}
    print(f"[base] {base} t={time.time()-t0:.0f}s", flush=True)
    res = {"baseline": base, "templates": len(TPL80)}

    def cls_attn(pils):
        rows = []
        for i in range(0, len(pils), BATCH):
            pv = proc(images=pils[i:i + BATCH], return_tensors="pt")["pixel_values"]
            with torch.no_grad():
                out = aud.vm(pixel_values=pv, output_attentions=True)
            rows.append(out.attentions[-1][:, :, 0, 1:].mean(1).cpu())
        return torch.cat(rows, 0)
    att_rta, att_nor = cls_attn(imgs["RTA"]), cls_attn(imgs["NoRTA"])
    K = 14
    auto = [[int(v) + 1 for v in torch.topk(att_rta[i] - att_nor[i], K).indices] for i in range(len(att_rta))]

    def masked(tag, regions, tset, yy):
        m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls").apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs[tset], batch=BATCH), yy)
        m.remove()
        res[tag] = a
        print(f"[fix] {tag}: {a:.4f} t={time.time()-t0:.0f}s", flush=True)

    masked("mask_gt_RTA", gt["RTA"], "RTA", y["RTA"])
    masked("mask_auto_RTA", auto, "RTA", y["RTA"])
    # clean cost on NoRTA
    masked("mask_gt_NoRTA", gt["NoRTA"], "NoRTA", y["NoRTA"])

    res["seconds"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("[done]", OUT, flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
