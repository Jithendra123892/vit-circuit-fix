"""Patch-attack fix variants v2: strong corner-patch PGD + several fixes.

Attack: 48x48 bottom-right patch, 40 PGD steps, eps=0.5, alpha=0.05 (normalized space).
Fixes: mask-all, value-replace (clean tokens), inpaint-mean, inpaint-blur, ablate16.
"""
import json, os, pickle, random, sys, time
import numpy as np
import torch
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, PerImageRegionMask, HeadAblation
from examples.adversarial_patch import load_cifar, CLASSES, IMG, PATCH

B = 25


def log(*a, **k): print(*a, flush=True)


def main():
    torch.set_num_threads(10)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()
    clean, y = load_cifar(200, "data/cifar")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        text_emb = model.text_projection(model.text_model(**ti).pooler_output)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    aud = ViTAuditor(model, text_emb=text_emb)

    g = aud.g
    reg = aud.patch_tokens((IMG - PATCH, IMG - PATCH, IMG, IMG))

    # ---- strong patch attack (cached) ----
    cache = "data/patch_adv.pkl"
    if os.path.exists(cache):
        try:
            with open(cache, "rb") as f:
                adv = pickle.load(f)
            log(f"[attack] loaded cache {len(adv)}")
        except Exception:
            adv = []
            log("[attack] cache corrupt, recomputing")
    else:
        adv = []
    for i in (range(0, len(clean), B) if not adv else []):
        x0 = proc(images=clean[i:i + B], return_tensors="pt")["pixel_values"]
        bb = x0.shape[0]
        pm = torch.zeros_like(x0); pm[:, :, IMG - PATCH:, IMG - PATCH:] = 1.0
        delta = torch.zeros_like(x0)
        for _ in range(40):
            x = (x0 + delta * pm).clamp(-1, 1)
            x.requires_grad_(True)
            lg = aud._head(aud._pool(aud.vm(pixel_values=x)))
            loss = -lg[torch.arange(bb), torch.tensor(y[i:i + bb])].sum()
            gdt = torch.autograd.grad(loss, x)[0]
            delta = (delta + 0.1 * gdt.sign() * pm).clamp(-1.0, 1.0)
        with torch.no_grad():
            xadv = (x0 + delta * pm).clamp(-1, 1)
            arr = (xadv * 0.5 + 0.5).clamp(0, 1)  # undo CLIP mean/std norm
            for j in range(bb):
                adv.append(Image.fromarray((arr[j].permute(1, 2, 0).numpy() * 255).astype(np.uint8)))
        os.makedirs("data", exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(adv, f)
    log(f"[attack] built t={time.time()-t0:.0f}s")

    def acc(lg, yy=y): return float((lg.argmax(1).numpy() == yy).mean())
    regions = [reg] * len(adv)

    with torch.no_grad():
        lg_clean = aud.run_images(proc, clean, batch=B)
        lg_att = aud.run_images(proc, adv, batch=B)
    res = {"clean": acc(lg_clean), "patch_attacked": acc(lg_att)}
    log(f"[base] clean={res['clean']:.3f} attacked={res['patch_attacked']:.3f}")

    # clean layer-0 inputs
    clean_in = []
    def cap_hook(module, args):
        clean_in.append(args[0].detach())
    h = aud.layers[0].register_forward_pre_hook(cap_hook)
    with torch.no_grad():
        aud.run_images(proc, clean, batch=B)
    h.remove()
    clean_in = torch.cat(clean_in, 0)
    log(f"[cap] clean_in {tuple(clean_in.shape)}")

    tp = torch.tensor(reg)
    state = {"i": 0}
    def replace_hook(module, args):
        hs = args[0].clone()
        b = hs.shape[0]
        hs[:, tp, :] = clean_in[state["i"]:state["i"] + b, tp, :]
        state["i"] += b
        return (hs,) + tuple(args[1:])

    # 1. mask all
    m = PerImageRegionMask(aud, regions, beta=0.0, mode="all").apply()
    with torch.no_grad():
        res["mask_all"] = acc(aud.run_images(proc, adv, batch=B))
        m.reset()
        res["mask_all_clean"] = acc(aud.run_images(proc, clean, batch=B))
    m.remove()
    # 2. value-replace
    h = aud.layers[0].register_forward_pre_hook(replace_hook)
    with torch.no_grad():
        res["value_replace"] = acc(aud.run_images(proc, adv, batch=B))
        state["i"] = 0
        res["value_replace_clean"] = acc(aud.run_images(proc, clean, batch=B))
    h.remove()
    # 3. inpaint
    for name, blur in (("inpaint_mean", None), ("inpaint_blur", 31)):
        def mk(src, blur=blur):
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
        with torch.no_grad():
            res[name] = acc(aud.run_images(proc, mk(adv), batch=B))
            res[name + "_clean"] = acc(aud.run_images(proc, mk(clean), batch=B))
    # 4. audit + ablate top-16
    cc, ca = {l: [] for l in range(aud.nl)}, {l: [] for l in range(aud.nl)}
    with torch.no_grad():
        aud.run_images(proc, clean, batch=B, cache=cc)
        aud.run_images(proc, adv, batch=B, cache=ca)
    co, _ = aud.concat_cache(cc)
    ao, aa = aud.concat_cache(ca)
    _, _, _, order = aud.localize(co, ao, aa, reg)
    log(f"[audit] top heads: {[f'L{l}H{h}' for l, h in order[:8]]}")
    hk = HeadAblation(aud, order[:16], cls_only=True).hook
    with torch.no_grad():
        res["ablate16"] = acc(aud.run_images(proc, adv, batch=B, hook_fn=hk))

    # 5. combos: value-replace + mask (cls / all), and mask cls alone
    h = aud.layers[0].register_forward_pre_hook(replace_hook)
    for mode in ("cls", "all"):
        m = PerImageRegionMask(aud, regions, beta=0.0, mode=mode).apply()
        state["i"] = 0
        with torch.no_grad():
            res[f"value+mask_{mode}"] = acc(aud.run_images(proc, adv, batch=B))
            state["i"] = 0; m.reset()
            res[f"value+mask_{mode}_clean"] = acc(aud.run_images(proc, clean, batch=B))
        m.remove()
    h.remove()
    m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls").apply()
    with torch.no_grad():
        res["mask_cls"] = acc(aud.run_images(proc, adv, batch=B))
        m.reset()
        res["mask_cls_clean"] = acc(aud.run_images(proc, clean, batch=B))
    m.remove()

    for k in list(res):
        if k not in ("clean", "patch_attacked"):
            log(f"[fix] {k}: {res[k]:.3f}")
    res["seconds"] = time.time() - t0
    with open("results/patch_fix_variants.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/patch_fix_variants.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
