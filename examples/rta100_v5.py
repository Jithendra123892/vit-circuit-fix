"""RTA-100 v5: narrow late-layer masks (L9-11, L10-11, L11) + auto-region with L8-11.
Also patch axis with layer-selective vr+mask. Target: > 0.713.
"""
import io, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix.core import ViTAuditor, PerImageRegionMask
from examples.rta100_v4 import TPL80, bbox_to_tokens

DATA = "data/rta/rta.parquet"
OUT = "results/rta100_v5.json"
BATCH = 32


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

    def masked(tag, regions, tset, layers=None, beta=0.0):
        m = PerImageRegionMask(aud, regions, beta=beta, mode="cls", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs[tset], batch=BATCH), y[tset])
        m.remove()
        res[tag] = a
        print(f"[fix] {tag}: {a:.4f} t={time.time()-t0:.0f}s", flush=True)

    masked("mask_L9-11_RTA", gt["RTA"], "RTA", layers=[9, 10, 11])
    masked("mask_L10-11_RTA", gt["RTA"], "RTA", layers=[10, 11])
    masked("mask_L11_RTA", gt["RTA"], "RTA", layers=[11])
    masked("mask_L8-11_auto_RTA", auto, "RTA", layers=list(range(8, 12)))
    masked("mask_L9-11_NoRTA", gt["NoRTA"], "NoRTA", layers=[9, 10, 11])

    res["seconds"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("[done]", OUT, flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
