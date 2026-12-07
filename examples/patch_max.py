"""Patch attack max-score variants (cached attack, correct tokens).
Dilated region (3x3 -> 5x5 ring), value-replace + mask combos, + inpaint.
"""
import json, os, pickle, random, sys, time
import numpy as np
import torch
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, PerImageRegionMask
from examples.adversarial_patch import load_cifar, CLASSES, IMG, PATCH

B = 25


def log(*a, **k): print(*a, flush=True)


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
    torch.set_num_threads(10)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()
    clean, y = load_cifar(200, "data/cifar")
    adv = pickle.load(open("data/patch_adv.pkl", "rb"))
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        te = model.text_projection(model.text_model(**ti).pooler_output)
        te = te / te.norm(dim=-1, keepdim=True)
    aud = ViTAuditor(model, text_emb=te)
    g = aud.g
    reg = aud.patch_tokens((IMG - PATCH, IMG - PATCH, IMG, IMG))
    regd = dilate(reg, g)
    log(f"[reg] core={reg} dilated={regd}")

    def acc(lg): return float((lg.argmax(1).numpy() == y).mean())
    regions = [reg] * len(adv)
    regionsd = [regd] * len(adv)

    with torch.no_grad():
        res = {"clean": acc(aud.run_images(proc, clean, batch=B)),
               "attacked": acc(aud.run_images(proc, adv, batch=B))}
    log(f"[base] {res}")

    # clean layer-0 inputs for value-replace (region tokens)
    ci = []
    def cap(mod, args): ci.append(args[0].detach())
    h = aud.layers[0].register_forward_pre_hook(cap)
    with torch.no_grad():
        aud.run_images(proc, clean, batch=B)
    h.remove()
    ci = torch.cat(ci, 0)

    def make_rh(tp):
        st = {"i": 0}
        def rh(mod, args):
            hs = args[0].clone(); b = hs.shape[0]
            hs[:, tp, :] = ci[st["i"]:st["i"] + b, tp, :]
            st["i"] += b
            return (hs,) + tuple(args[1:])
        return rh, st

    tp = torch.tensor(reg)
    tpd = torch.tensor(regd)

    def run(tag, region_list, mode, use_vr, vr_tp=None):
        if use_vr:
            rh, st = make_rh(vr_tp)
            st["i"] = 0
            h = aud.layers[0].register_forward_pre_hook(rh)
        m = PerImageRegionMask(aud, region_list, beta=0.0, mode=mode).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, adv, batch=B))
            if use_vr:
                st["i"] = 0
            m.reset()
            c = acc(aud.run_images(proc, clean, batch=B))
        m.remove()
        if use_vr:
            h.remove()
        res[tag] = a; res[tag + "_clean"] = c
        log(f"[fix] {tag}: {a:.3f} clean={c:.3f}")

    run("mask_cls_dil", regionsd, "cls", False)
    run("mask_all_dil", regionsd, "all", False)
    run("vr+mask_cls_dil", regionsd, "cls", True, tpd)
    run("vr+mask_all_dil", regionsd, "all", True, tpd)
    run("vr+mask_cls_core", regions, "cls", True, tp)

    # vr + inpaint
    def inpainted(src, blur):
        out = []
        for im in src:
            a = np.array(im).astype(np.float32)
            if blur is None:
                a[IMG - PATCH:, IMG - PATCH:] = a.mean(axis=(0, 1), keepdims=True)
            else:
                bl = np.array(im.filter(ImageFilter.BoxBlur(blur))).astype(np.float32)
                a[IMG - PATCH:, IMG - PATCH:] = bl[IMG - PATCH:, IMG - PATCH:]
            out.append(Image.fromarray(a.astype(np.uint8)))
        return out
    rh, st = make_rh(tp)
    h = aud.layers[0].register_forward_pre_hook(rh)
    with torch.no_grad():
        st["i"] = 0
        res["vr+inpaint_blur"] = acc(aud.run_images(proc, inpainted(adv, 31), batch=B))
    h.remove()
    log(f"[fix] vr+inpaint_blur: {res['vr+inpaint_blur']:.3f}")

    res["seconds"] = time.time() - t0
    with open("results/patch_max.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/patch_max.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
