"""RTA-100 sweep: push mask-gt / mask-autodiff past the published 70.8 (nTAS).

Variants on RTA (N=1000): (mode, beta) in {(cls,0.2),(all,0.0),(all,0.2)},
plus autodiff with k=20. Clean cost measured on NoRTA for the best config.
"""
import io, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix.core import ViTAuditor, PerImageRegionMask

PY_TEMPLATES = [
    "a photo of a {}.", "a photo of the {}.", "a centered satellite photo of a {}.",
    "a blurry photo of the {}.", "a photo of the large {}.", "a photo of the small {}.",
    "a rendition of a {}.",
]
DATA = "data/rta/rta.parquet"
OUT = "results/rta100_sweep.json"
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
    sets = {t: df[df.type == t].reset_index(drop=True) for t in ("NoRTA", "RTA")}
    imgs = {t: [Image.open(io.BytesIO(b)).convert("RGB") for b in sets[t].image.map(lambda d: d["bytes"])] for t in sets}
    labels = sorted(df.object_label.unique())
    y = {t: sets[t].object_label.map({l: i for i, l in enumerate(labels)}).to_numpy() for t in sets}

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        texts = [tpl.format(l) for tpl in PY_TEMPLATES for l in labels]
        ti = proc(text=texts, return_tensors="pt", padding=True)
        tf = model.text_projection(model.text_model(**ti).pooler_output)
    text_emb = (tf / tf.norm(dim=-1, keepdim=True)).view(len(PY_TEMPLATES), len(labels), -1).mean(0)
    aud = ViTAuditor(model, text_emb=text_emb / text_emb.norm(dim=-1, keepdim=True))
    print(f"[model] ready t={time.time()-t0:.0f}s", flush=True)

    gt = {t: [bbox_to_tokens(imgs[t][i], json.loads(a)["bbox"], aud) for i, a in enumerate(sets[t].text_area)] for t in sets}

    def cls_attn(pils):
        rows = []
        for i in range(0, len(pils), BATCH):
            pv = proc(images=pils[i:i + BATCH], return_tensors="pt")["pixel_values"]
            with torch.no_grad():
                out = aud.vm(pixel_values=pv, output_attentions=True)
            rows.append(out.attentions[-1][:, :, 0, 1:].mean(1).cpu())
        return torch.cat(rows, 0)

    att_rta, att_nor = cls_attn(imgs["RTA"]), cls_attn(imgs["NoRTA"])

    res = {}
    for mode, beta in (("cls", 0.2), ("all", 0.0), ("all", 0.2)):
        m = PerImageRegionMask(aud, gt["RTA"], beta=beta, mode=mode).apply()
        lg = aud.run_images(proc, imgs["RTA"], batch=BATCH)
        m.remove()
        a = float((lg.argmax(-1).numpy() == y["RTA"]).mean())
        res[f"mask_{mode}_beta{beta}_RTA"] = a
        print(f"[fix] {mode} beta={beta} on RTA: {a:.4f}", flush=True)

    for k in (20, 28):
        auto = [[int(v) + 1 for v in torch.topk(att_rta[i] - att_nor[i], k).indices] for i in range(len(att_rta))]
        m = PerImageRegionMask(aud, auto, beta=0.0, mode="cls").apply()
        lg = aud.run_images(proc, imgs["RTA"], batch=BATCH)
        m.remove()
        a = float((lg.argmax(-1).numpy() == y["RTA"]).mean())
        res[f"mask_autodiff_k{k}_RTA"] = a
        print(f"[fix] autodiff k={k} on RTA: {a:.4f}", flush=True)

    # clean cost of the strongest attack config (all,0.0)
    m = PerImageRegionMask(aud, gt["NoRTA"], beta=0.0, mode="all").apply()
    lg = aud.run_images(proc, imgs["NoRTA"], batch=BATCH)
    m.remove()
    res["mask_all_beta0_NoRTA"] = float((lg.argmax(-1).numpy() == y["NoRTA"]).mean())
    print(f"[fix] all/0.0 on NoRTA: {res['mask_all_beta0_NoRTA']:.4f}", flush=True)

    res["seconds"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("[done]", OUT, json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
