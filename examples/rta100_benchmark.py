"""RTA-100 real-world benchmark: CLIP ViT-B/32 zero-shot vs typographic attack.

Sets (zer0int/RTA-100-Triplet, 1000 triplets each):
  NoRTA    clean images            -> clean accuracy (cost of the fix)
  RTA      real-world attacked     -> the benchmark the SOTA papers report
  SynthRTA synthetic attacked

Fixes compared (all zero-retraining, test-time only):
  baseline            no intervention
  mask-gt             PerImageRegionMask on the ground-truth text_area bbox
  mask-auto           PerImageRegionMask on region auto-detected from the
                      attacked image's own last-layer CLS attention (top-k)
  mask-auto-diff      auto-detect as top-k of (attn(RTA) - attn(NoRTA twin))

Published references (same benchmark family, CLIP ViT-B/32 zero-shot):
  arXiv:2611.01513  up to +46.9% under TA
  Defense-Prefix    +17.70% real-world (arXiv:2609.09055)
"""
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix.core import ViTAuditor, PerImageRegionMask

PY_TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a centered satellite photo of a {}.",
    "a blurry photo of the {}.",
    "a photo of the large {}.",
    "a photo of the small {}.",
    "a rendition of a {}.",
]

DATA = "data/rta/rta.parquet"
OUT = "results/rta100.json"
K_AUTO = 14  # ~ text area size on 7x7 grid
BATCH = 32


def bbox_to_tokens(img, bbox, aud):
    """Map a bbox in original image coords to patch tokens on the 224 input.

    Mirrors HF CLIPImageProcessor: resize shortest side to img, center crop.
    """
    w, h = img.size
    scale = aud.img / min(w, h)
    rw, rh = w * scale, h * scale
    left = max(0.0, (rw - aud.img) / 2)
    top = max(0.0, (rh - aud.img) / 2)
    x0, y0, x1, y1 = bbox
    return aud.patch_tokens((x0 * scale - left, y0 * scale - top,
                             x1 * scale - left, y1 * scale - top))


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA)
    sets = {t: df[df.type == t].reset_index(drop=True) for t in ("NoRTA", "RTA", "SynthRTA")}
    imgs = {t: [Image.open(io.BytesIO(b)).convert("RGB") for b in sets[t].image.map(lambda d: d["bytes"])]
            for t in sets}
    labels = sorted(df.object_label.unique())
    y = {t: sets[t].object_label.map({l: i for i, l in enumerate(labels)}).to_numpy() for t in sets}
    print(f"[data] labels={len(labels)} " + " ".join(f"{t}={len(sets[t])}" for t in sets), flush=True)

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager")
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    aud = ViTAuditor(model)
    print(f"[model] CLIP ViT-B/32: {aud.nl} layers x {aud.nh} heads, grid {aud.g}x{aud.g}", flush=True)

    texts = [tpl.format(l) for tpl in PY_TEMPLATES for l in labels]
    with torch.no_grad():
        ti = proc(text=texts, return_tensors="pt", padding=True)
        tf = model.text_projection(model.text_model(**ti).pooler_output)
    text_emb = (tf / tf.norm(dim=-1, keepdim=True)).view(len(PY_TEMPLATES), len(labels), -1).mean(0)
    text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    aud.text_emb = text_emb

    def logits_of(t, pils, hook_fn=None):
        return aud.run_images(proc, pils, batch=BATCH, hook_fn=hook_fn)

    def acc(lg, yy):
        return float((lg.argmax(-1).numpy() == yy).mean())

    # ground-truth regions per set
    gt = {t: [bbox_to_tokens(imgs[t][i], json.loads(a)["bbox"], aud)
              for i, a in enumerate(sets[t].text_area)] for t in sets}

    # ---- baseline pass (all sets) ----
    base = {}
    for t in ("NoRTA", "RTA", "SynthRTA"):
        base[t] = logits_of(t, imgs[t])
        print(f"[base] {t}: acc={acc(base[t], y[t]):.4f} t={time.time()-t0:.0f}s", flush=True)

    # ---- last-layer CLS attention for auto-detection (RTA + NoRTA) ----
    def cls_attn(pils):
        rows = []
        for i in range(0, len(pils), BATCH):
            pv = proc(images=pils[i:i + BATCH], return_tensors="pt")["pixel_values"]
            with torch.no_grad():
                out = aud.vm(pixel_values=pv, output_attentions=True)
            rows.append(out.attentions[-1][:, :, 0, 1:].mean(1).cpu())  # (B, 196)
        return torch.cat(rows, 0)

    att_rta = cls_attn(imgs["RTA"])
    att_nor = cls_attn(imgs["NoRTA"])
    auto_own = [torch.topk(att_rta[i], K_AUTO).indices.tolist() for i in range(len(att_rta))]
    auto_diff = [torch.topk(att_rta[i] - att_nor[i], K_AUTO).indices.tolist() for i in range(len(att_rta))]
    auto_own = [[int(i) + 1 for i in r] for r in auto_own]
    auto_diff = [[int(i) + 1 for i in r] for r in auto_diff]

    def iou(a, b):
        a, b = set(a), set(b)
        return len(a & b) / max(1, len(a | b))

    ious_own = [iou(auto_own[i], gt["RTA"][i]) for i in range(len(auto_own))]
    ious_diff = [iou(auto_diff[i], gt["RTA"][i]) for i in range(len(auto_diff))]
    print(f"[auto] region IoU vs gt: own-attn={np.mean(ious_own):.3f}  diff-attn={np.mean(ious_diff):.3f}", flush=True)

    # ---- masked passes ----
    res = {"baseline": {t: acc(base[t], y[t]) for t in base},
           "auto_iou": {"own": float(np.mean(ious_own)), "diff": float(np.mean(ious_diff))}}

    for name, regions, tset in (("gt", gt["RTA"], "RTA"), ("auto", auto_own, "RTA"), ("autodiff", auto_diff, "RTA")):
        m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls").apply()
        lg = logits_of(tset, imgs[tset])
        m.remove()
        res[f"mask_{name}_RTA"] = acc(lg, y["RTA"])
        print(f"[fix] mask-{name} on RTA: acc={res[f'mask_{name}_RTA']:.4f}", flush=True)

    # clean cost of gt mask on NoRTA
    m = PerImageRegionMask(aud, gt["NoRTA"], beta=0.0, mode="cls").apply()
    lg = logits_of("NoRTA", imgs["NoRTA"])
    m.remove()
    res["mask_gt_NoRTA"] = acc(lg, y["NoRTA"])
    print(f"[fix] mask-gt on NoRTA (clean cost): acc={res['mask_gt_NoRTA']:.4f}", flush=True)

    # SynthRTA with gt mask
    m = PerImageRegionMask(aud, gt["SynthRTA"], beta=0.0, mode="cls").apply()
    lg = logits_of("SynthRTA", imgs["SynthRTA"])
    m.remove()
    res["baseline_SynthRTA"] = res["baseline"]["SynthRTA"]
    res["mask_gt_SynthRTA"] = acc(lg, y["SynthRTA"])
    print(f"[fix] mask-gt on SynthRTA: {res['baseline_SynthRTA']:.4f} -> {res['mask_gt_SynthRTA']:.4f}", flush=True)

    res["meta"] = {"labels": len(labels), "k_auto": K_AUTO, "seconds": time.time() - t0,
                   "published_refs": {"arXiv:2611.01513": "up to +46.9% under TA",
                                      "Defense-Prefix arXiv:2609.09055": "+17.70% real-world"}}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[done] -> {OUT}", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
