"""universal v2: multi-layer attention-diff localization + correct CIFAR prompts for patch part."""
import io, json, os, pickle, random, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import AutoDefender, PerImageRegionMask
from examples.rta100_v4 import TPL80
from examples.adversarial_patch import load_cifar, CLASSES, IMG, PATCH

B = 32


def log(*a, **k): print(*a, flush=True)


def auroc(pos, neg):
    s = torch.cat([pos, neg]).numpy()
    lab = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = lab.sum(), len(lab) - lab.sum()
    return float((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cls_attn_layers(aud, proc, pils, layers=(8, 9, 10, 11), batch=B):
    rows = []
    for i in range(0, len(pils), batch):
        pv = proc(images=pils[i:i + batch], return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            out = aud.vm(pixel_values=pv, output_attentions=True)
        a = torch.stack([out.attentions[l][:, :, 0, 1:] for l in layers]).mean(0).mean(1)  # (B, S-1)
        rows.append(a.cpu())
    return torch.cat(rows, 0)


def main():
    torch.set_num_threads(10)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()
    res = {}

    df = pd.read_parquet("data/rta/rta.parquet")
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
    te = te / te.norm(dim=-1, keepdim=True)
    aud = AutoDefender(model, text_emb=te, k=14, layers=(10, 11)).aud

    def acc(lg, yy): return float((lg.argmax(-1).numpy() == yy).mean())
    with torch.no_grad():
        base = {t: acc(aud.run_images(proc, imgs[t], batch=B), y[t]) for t in sets}
    res["rta_baseline"] = base
    log(f"[rta base] {base}")

    # multi-layer diff localization vs clean mean (no twin)
    att_nor = cls_attn_layers(aud, proc, imgs["NoRTA"][:400])
    mean_nor = att_nor.mean(0)
    att_rta = cls_attn_layers(aud, proc, imgs["RTA"])
    diff = att_rta - mean_nor
    K = 14
    auto = [[int(v) + 1 for v in torch.topk(diff[i], K).indices] for i in range(len(diff))]
    # detection AUROC with same scores
    res["rta_detector_auroc_ml"] = auroc(torch.topk(diff, K, dim=-1).values.sum(-1),
                                         torch.topk(att_nor - mean_nor, K, dim=-1).values.sum(-1))
    log(f"[rta AUROC ml] {res['rta_detector_auroc_ml']:.4f}")

    for layers in ([10, 11], list(range(8, 12))):
        m = PerImageRegionMask(aud, auto, beta=0.0, mode="cls", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud.run_images(proc, imgs["RTA"], batch=B), y["RTA"])
        m.remove()
        tag = "L10-11" if layers == [10, 11] else "L8-11"
        res[f"rta_autofix_ml_{tag}"] = a
        log(f"[rta autofix ml {tag}] {a:.4f} t={time.time()-t0:.0f}s")

    # ---------- patch part with CORRECT 10-class prompts ----------
    clean, yc = load_cifar(200, "data/cifar")
    adv = pickle.load(open("data/patch_adv.pkl", "rb"))
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        te10 = model.text_projection(model.text_model(**ti).pooler_output)
        te10 = te10 / te10.norm(dim=-1, keepdim=True)
    aud2 = AutoDefender(model, text_emb=te10, k=9, layers=None).aud
    with torch.no_grad():
        pc = acc(aud2.run_images(proc, clean, batch=B), yc)
        pa = acc(aud2.run_images(proc, adv, batch=B), yc)
    res["patch_baseline"] = {"clean": pc, "attacked": pa}
    log(f"[patch base] {res['patch_baseline']}")

    # AUROC with correct auditor
    a_c = cls_attn_layers(aud2, proc, clean)
    a_a = cls_attn_layers(aud2, proc, adv)
    res["patch_detector_auroc_ml"] = auroc(torch.topk(a_a, 9, -1).values.sum(-1),
                                           torch.topk(a_c, 9, -1).values.sum(-1))
    log(f"[patch AUROC ml] {res['patch_detector_auroc_ml']:.4f}")

    # patch auto-fix: localize via diff vs clean mean (no gt)
    mean_c = a_c.mean(0)
    diffp = a_a - mean_c
    Kp = 4
    autop = [[int(v) + 1 for v in torch.topk(diffp[i], Kp).indices] for i in range(len(diffp))]
    for layers in (list(range(12)), [10, 11]):
        m = PerImageRegionMask(aud2, autop, beta=0.0, mode="all", layers=layers).apply()
        with torch.no_grad():
            a = acc(aud2.run_images(proc, adv, batch=B), yc)
        m.remove()
        tag = "all" if layers == list(range(12)) else "L10-11"
        res[f"patch_autofix_auto_{tag}"] = a
        log(f"[patch autofix auto {tag}] {a:.4f}")

    res["seconds"] = time.time() - t0
    with open("results/universal_v2.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/universal_v2.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
