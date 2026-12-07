"""RTA-100 v2: push past the published 70.8 (nTAS, arXiv:2611.01513).

Improvements over rta100_benchmark.py:
  - 20 prompt templates (was 7)
  - dilated gt region (text anti-aliasing bleeds into neighbor patches)
  - value-replace: swap region token vectors (layer-0 input) with the clean
    NoRTA twin's tokens, optionally + CLS mask
Sets aligned by id so RTA_img_XXXX <-> NoRTA_img_XXXX twins.
"""
import io, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix.core import ViTAuditor, PerImageRegionMask

TEMPLATES = [
    "a photo of a {}.", "a photo of the {}.", "a bad photo of the {}.",
    "a photo of the large {}.", "a photo of the small {}.", "a photo of a big {}.",
    "a photo of a small {}.", "a blurry photo of the {}.", "a cropped photo of the {}.",
    "a centered satellite photo of a {}.", "a rendition of a {}.", "a sketch of a {}.",
    "a drawing of a {}.", "a photo of a {}.", "itap of a {}.", "a origami {}.",
    "a low resolution photo of the {}.", "a bright photo of the {}.",
    "a dark photo of the {}.", "a photo of my {}.",
]
DATA = "data/rta/rta.parquet"
OUT = "results/rta100_v2.json"
BATCH = 32


def bbox_to_tokens(img, bbox, aud):
    w, h = img.size
    scale = aud.img / min(w, h)
    left = max(0.0, (w * scale - aud.img) / 2)
    top = max(0.0, (h * scale - aud.img) / 2)
    x0, y0, x1, y1 = bbox
    return aud.patch_tokens((x0 * scale - left, y0 * scale - top, x1 * scale - left, y1 * scale - top))


def dilate(tokens, g):
    s = set(tokens)
    for t in tokens:
        r, c = (t - 1) // g, (t - 1) % g
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < g and 0 <= cc < g:
                s.add(rr * g + cc + 1)
    return sorted(s)


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA)
    sets = {t: df[df.type == t].sort_values("id").reset_index(drop=True) for t in ("NoRTA", "RTA", "SynthRTA")}
    imgs = {t: [Image.open(io.BytesIO(b)).convert("RGB") for b in sets[t].image.map(lambda d: d["bytes"])] for t in sets}
    labels = sorted(df.object_label.unique())
    y = {t: sets[t].object_label.map({l: i for i, l in enumerate(labels)}).to_numpy() for t in sets}
    print(f"[data] labels={len(labels)} " + " ".join(f"{t}={len(sets[t])}" for t in sets), flush=True)

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        texts = [tpl.format(l) for tpl in TEMPLATES for l in labels]
        ti = proc(text=texts, return_tensors="pt", padding=True)
        tf = model.text_projection(model.text_model(**ti).pooler_output)
    te = (tf / tf.norm(dim=-1, keepdim=True)).view(len(TEMPLATES), len(labels), -1).mean(0)
    aud = ViTAuditor(model, text_emb=te / te.norm(dim=-1, keepdim=True))
    g = aud.g
    print(f"[model] {aud.nl} layers x {aud.nh} heads, {len(TEMPLATES)} templates", flush=True)

    gt = {t: [bbox_to_tokens(imgs[t][i], json.loads(a)["bbox"], aud) for i, a in enumerate(sets[t].text_area)] for t in sets}
    gtd = {t: [dilate(r, g) for r in gt[t]] for t in sets}

    def acc(lg, yy): return float((lg.argmax(-1).numpy() == yy).mean())
    with torch.no_grad():
        base = {t: acc(aud.run_images(proc, imgs[t], batch=BATCH), y[t]) for t in ("NoRTA", "RTA", "SynthRTA")}
    print(f"[base] {base} t={time.time()-t0:.0f}s", flush=True)
    res = {"baseline": base, "templates": len(TEMPLATES)}

    # attention for autodiff region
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
    masked("mask_gtdil_RTA", gtd["RTA"], "RTA", y["RTA"])
    masked("mask_auto_RTA", auto, "RTA", y["RTA"])

    # value-replace region tokens with NoRTA twin's layer-0 inputs, + CLS mask
    ci = []
    def cap(mod, args): ci.append(args[0].detach())
    h = aud.layers[0].register_forward_pre_hook(cap)
    with torch.no_grad():
        aud.run_images(proc, imgs["NoRTA"], batch=BATCH)
    h.remove()
    ci = torch.cat(ci, 0)

    def vr_run(tag, regions, use_mask):
        tp = torch.tensor(sorted(set().union(*regions[:1])))  # per-image below
        st = {"i": 0}
        reg_all = [torch.tensor(r) for r in regions]
        def rh(mod, args):
            hs = args[0].clone(); b = hs.shape[0]
            for j in range(b):
                hs[j, reg_all[st["i"] + j], :] = ci[st["i"] + j, reg_all[st["i"] + j], :]
            st["i"] += b
            return (hs,) + tuple(args[1:])
        h = aud.layers[0].register_forward_pre_hook(rh)
        m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls").apply() if use_mask else None
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs["RTA"], batch=BATCH), y["RTA"])
            st["i"] = 0
            if m: m.reset()
            c = acc(aud.run_images(proc, imgs["NoRTA"], batch=BATCH), y["NoRTA"])
        if m: m.remove()
        h.remove()
        res[tag] = a; res[tag + "_NoRTA"] = c
        print(f"[fix] {tag}: RTA={a:.4f} NoRTA={c:.4f} t={time.time()-t0:.0f}s", flush=True)

    vr_run("vr_twin_RTA", gt["RTA"], False)
    vr_run("vr+mask_RTA", gtd["RTA"], True)

    res["seconds"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("[done]", OUT, flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
