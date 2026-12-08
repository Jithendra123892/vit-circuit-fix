"""push_v1: raise the numbers. Runs on Kaggle T4 with dataset mounted.

A. RTA-100: vr (twin value-replace) + L10-11 mask combos, beta/k sweep,
   detector-gated selective fix (apply mask only if attack score > quantile of NoRTA scores).
B. SynthRTA: L10-11 mask.
C. Patch (cached attack, correct CIFAR prompts): vr+mask_cls all layers + flip-vote ensemble.
"""
import io, json, os, pickle, random, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, PerImageRegionMask
from examples.rta100_v4 import TPL80, bbox_to_tokens
from examples.adversarial_patch import load_cifar, CLASSES, IMG, PATCH

B = 64
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a, **k): print(*a, flush=True)


def main():
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()
    res = {}

    df = pd.read_parquet("data/rta/rta.parquet")
    sets = {t: df[df.type == t].sort_values("id").reset_index(drop=True)
            for t in ("NoRTA", "RTA", "SynthRTA") if (df.type == t).any()}
    imgs = {t: [Image.open(io.BytesIO(b)).convert("RGB") for b in sets[t].image.map(lambda d: d["bytes"])] for t in sets}
    labels = sorted(df.object_label.unique())
    y = {t: sets[t].object_label.map({l: i for i, l in enumerate(labels)}).to_numpy() for t in sets}
    import json as _json
    def _bb(row):
        ta = row.text_area
        if isinstance(ta, str):
            ta = _json.loads(ta)
        return tuple(ta["bbox"])
    bboxes = {t: [_bb(r) for r in sets[t].itertuples()] for t in sets}

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").to(DEV).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        texts = [tpl.format(l) for tpl in TPL80 for l in labels]
        ti = proc(text=texts, return_tensors="pt", padding=True)
        ti = {k: v.to(DEV) for k, v in ti.items()}
        tf = model.text_projection(model.text_model(**ti).pooler_output)
    te = (tf / tf.norm(dim=-1, keepdim=True)).view(len(TPL80), len(labels), -1).mean(0)
    te = (te / te.norm(dim=-1, keepdim=True)).to(DEV)
    aud = ViTAuditor(model, text_emb=te)

    def acc(lg, yy): return float((lg.argmax(-1).cpu().numpy() == yy).mean())
    with torch.no_grad():
        base = {t: acc(aud.run_images(proc, imgs[t], batch=B), y[t]) for t in sets}
    res["base"] = base
    log(f"[base] {base}")

    # regions from bbox
    regs = {t: [aud.patch_tokens(bb) for bb in bboxes[t]] for t in sets}

    # clean input cache for value-replace (twin)
    ci = []
    h = aud.layers[0].register_forward_pre_hook(lambda m, a: ci.append(a[0].detach()))
    with torch.no_grad():
        aud.run_images(proc, imgs["NoRTA"], batch=B)
    h.remove()
    ci = torch.cat(ci, 0).to(DEV)

    def vr_hook(regions):
        tp = torch.tensor(regions[0]).long().to(DEV)
        st = {"i": 0}
        def rh(m, args):
            hs = args[0].clone(); b = hs.shape[0]
            hs[:, tp, :] = ci[st["i"]:st["i"] + b, tp, :]; st["i"] += b
            return (hs,) + tuple(args[1:])
        return rh, st

    # A. RTA combos
    for tag, layers, beta, k in [("L10-11_b0", [10, 11], 0.0, None), ("L10-11_b005", [10, 11], 0.05, None),
                                 ("L8-11_b0", list(range(8, 12)), 0.0, None)]:
        m = PerImageRegionMask(aud, regs["RTA"], beta=beta, mode="cls", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs["RTA"], batch=B), y["RTA"])
        m.remove()
        res[f"rta_mask_{tag}"] = a
        log(f"[rta] mask_{tag}: {a:.4f}")
        # + vr
        rh, st = vr_hook(regs["RTA"])
        h = aud.layers[0].register_forward_pre_hook(rh)
        m = PerImageRegionMask(aud, regs["RTA"], beta=beta, mode="cls", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs["RTA"], batch=B), y["RTA"])
            st["i"] = 0; m.reset()
            c = acc(aud.run_images(proc, imgs["NoRTA"], batch=B), y["NoRTA"])
        m.remove(); h.remove()
        res[f"rta_vr+mask_{tag}"] = a; res[f"rta_vr+mask_{tag}_NoRTA"] = c
        log(f"[rta] vr+mask_{tag}: {a:.4f} NoRTA={c:.4f} t={time.time()-t0:.0f}s")

    # detector-gated selective fix: score = top-k last-layer CLS attn mass diff vs clean mean
    def scores(pils):
        rows = []
        for i in range(0, len(pils), B):
            pv = proc(images=pils[i:i+B], return_tensors="pt")["pixel_values"].to(DEV)
            with torch.no_grad():
                out = aud.vm(pixel_values=pv, output_attentions=True)
            rows.append(out.attentions[-1][:, :, 0, 1:].mean(1).cpu())
        return torch.cat(rows, 0)
    a_nor = scores(imgs["NoRTA"][:400])
    mean_nor = a_nor.mean(0)
    K = 14
    sc = lambda pils: torch.topk(scores(pils) - mean_nor, K, dim=-1).values.sum(-1)
    s_nor = sc(imgs["NoRTA"]); s_rta = sc(imgs["RTA"])
    for q in (0.90, 0.95, 0.99):
        thr = torch.quantile(s_nor, q)
        gate = s_rta > thr
        with torch.no_grad():
            lg_base = aud.run_images(proc, imgs["RTA"], batch=B)
        m = PerImageRegionMask(aud, regs["RTA"], beta=0.0, mode="cls", layers=[10, 11]).apply()
        with torch.no_grad():
            lg_fix = aud.run_images(proc, imgs["RTA"], batch=B)
        m.remove()
        lg = torch.where(gate.unsqueeze(-1).to(DEV), lg_fix, lg_base)
        a = acc(lg, y["RTA"])
        res[f"rta_gated_q{q}"] = a
        log(f"[rta] gated q{q}: {a:.4f} (frac fixed {float(gate.float().mean()):.2f})")

    # B. SynthRTA L10-11
    if "SynthRTA" in sets:
        m = PerImageRegionMask(aud, regs["SynthRTA"], beta=0.0, mode="cls", layers=[10, 11]).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs["SynthRTA"], batch=B), y["SynthRTA"])
        m.remove()
        res["synth_L10-11"] = a
        log(f"[synth] L10-11: {a:.4f}")

    # C. patch with correct CIFAR prompts + flip vote
    clean, yc = load_cifar(200, "data/cifar")
    adv = pickle.load(open("data/patch_adv.pkl", "rb"))
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        ti = {k: v.to(DEV) for k, v in ti.items()}
        te10 = model.text_projection(model.text_model(**ti).pooler_output)
        te10 = (te10 / te10.norm(dim=-1, keepdim=True)).to(DEV)
    aud2 = ViTAuditor(model, text_emb=te10)
    with torch.no_grad():
        pc = acc(aud2.run_images(proc, clean, batch=B), yc)
        pa = acc(aud2.run_images(proc, adv, batch=B), yc)
    res["patch_base"] = {"clean": pc, "attacked": pa}
    log(f"[patch] base {res['patch_base']}")
    reg = aud2.patch_tokens((IMG - PATCH, IMG - PATCH, IMG, IMG))
    regions = [reg] * len(adv)
    ci2 = []
    h = aud2.layers[0].register_forward_pre_hook(lambda m, a: ci2.append(a[0].detach()))
    with torch.no_grad():
        aud2.run_images(proc, clean, batch=B)
    h.remove()
    ci2 = torch.cat(ci2, 0).to(DEV)
    tp = torch.tensor(reg).to(DEV)
    st = {"i": 0}
    def rh2(m, args):
        hs = args[0].clone(); b = hs.shape[0]
        hs[:, tp, :] = ci2[st["i"]:st["i"] + b, tp, :]; st["i"] += b
        return (hs,) + tuple(args[1:])
    h = aud2.layers[0].register_forward_pre_hook(rh2)
    m = PerImageRegionMask(aud2, regions, beta=0.0, mode="cls").apply()
    with torch.no_grad():
        l1 = aud2.run_images(proc, adv, batch=B)
        st["i"] = 0; m.reset()
        l2 = aud2.run_images(proc, [im.transpose(Image.FLIP_LEFT_RIGHT) for im in adv], batch=B)
        st["i"] = 0; m.reset()
        lc = aud2.run_images(proc, clean, batch=B)
    m.remove(); h.remove()
    res["patch_vr+mask"] = acc(l1, yc)
    res["patch_vr+mask_clean"] = acc(lc, yc)
    v = torch.stack([l1.argmax(-1), l2.argmax(-1)], 0)
    res["patch_flipvote"] = float((torch.mode(v, 0).values.cpu().numpy() == yc).mean())
    log(f"[patch] vr+mask {res['patch_vr+mask']:.4f} clean {res['patch_vr+mask_clean']:.4f} flipvote {res['patch_flipvote']:.4f}")

    res["seconds"] = time.time() - t0
    with open("results/push_v1.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/push_v1.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
