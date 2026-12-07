"""Patch axis with layer-selective masks (L8-11, L10-11) + value-replace. Cached attack."""
import json, os, pickle, random, sys, time
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, PerImageRegionMask
from examples.adversarial_patch import load_cifar, CLASSES, IMG, PATCH

B = 25


def log(*a, **k): print(*a, flush=True)


def main():
    torch.set_num_threads(10)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    clean, y = load_cifar(200, "data/cifar")
    adv = pickle.load(open("data/patch_adv.pkl", "rb"))
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        te = model.text_projection(model.text_model(**ti).pooler_output)
        te = te / te.norm(dim=-1, keepdim=True)
    aud = ViTAuditor(model, text_emb=te)
    reg = aud.patch_tokens((IMG - PATCH, IMG - PATCH, IMG, IMG))
    regions = [reg] * len(adv)

    def acc(lg): return float((lg.argmax(1).numpy() == y).mean())
    with torch.no_grad():
        res = {"clean": acc(aud.run_images(proc, clean, batch=B)),
               "attacked": acc(aud.run_images(proc, adv, batch=B))}
    log(f"[base] {res}")

    ci = []
    h = aud.layers[0].register_forward_pre_hook(lambda m, a: ci.append(a[0].detach()))
    with torch.no_grad():
        aud.run_images(proc, clean, batch=B)
    h.remove()
    ci = torch.cat(ci, 0)
    tp = torch.tensor(reg)
    st = {"i": 0}
    def rh(m, args):
        hs = args[0].clone(); b = hs.shape[0]
        hs[:, tp, :] = ci[st["i"]:st["i"] + b, tp, :]; st["i"] += b
        return (hs,) + tuple(args[1:])

    for layers in (None, [8, 9, 10, 11], [10, 11]):
        tag = "all" if layers is None else "L" + "-".join(map(str, layers))
        m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, adv, batch=B)); m.reset(); c = acc(aud.run_images(proc, clean, batch=B))
        m.remove()
        res[f"mask_cls_{tag}"] = a; res[f"mask_cls_{tag}_clean"] = c
        log(f"[fix] mask_cls_{tag}: {a:.3f} clean={c:.3f}")
        # with value-replace
        h = aud.layers[0].register_forward_pre_hook(rh)
        st["i"] = 0
        m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, adv, batch=B)); st["i"] = 0; m.reset(); c = acc(aud.run_images(proc, clean, batch=B))
        m.remove(); h.remove()
        res[f"vr+mask_cls_{tag}"] = a; res[f"vr+mask_cls_{tag}_clean"] = c
        log(f"[fix] vr+mask_cls_{tag}: {a:.3f} clean={c:.3f}")

    with open("results/patch_layers.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/patch_layers.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
