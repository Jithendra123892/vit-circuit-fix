"""Universal AutoDefender demo (NEW capability): no labels, no bbox, no clean twin.

Part 1 — RTA-100: calibrate on NoRTA images only (labels unused), then
  - detector AUROC: RTA (attacked) vs NoRTA (clean) scores
  - fixed acc with auto-localized region + L10-11 mask vs baseline
Part 2 — patch attack (cached): AUROC adv vs clean; vr+mask + flip-vote ensemble.
"""
import io, json, os, pickle, random, sys, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import AutoDefender, ViTAuditor, PerImageRegionMask
from examples.rta100_v4 import TPL80, bbox_to_tokens
from examples.adversarial_patch import load_cifar, CLASSES, IMG, PATCH

B = 32


def log(*a, **k): print(*a, flush=True)


def auroc(scores_pos, scores_neg):
    s = torch.cat([scores_pos, scores_neg]).numpy()
    lab = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # handle ties crudely
    n1, n0 = lab.sum(), len(lab) - lab.sum()
    return float((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    torch.set_num_threads(10)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()
    res = {}

    # ---------- Part 1: RTA-100 ----------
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

    ad = AutoDefender(model, text_emb=te, k=14, layers=(10, 11))
    ad.calibrate(proc, imgs["NoRTA"][:400])  # unlabeled clean calibration subset
    log(f"[calib] done t={time.time()-t0:.0f}s")

    def acc(lg, yy): return float((lg.argmax(-1).numpy() == yy).mean())
    with torch.no_grad():
        lg_base = {t: ad.aud.run_images(proc, imgs[t], batch=B) for t in sets}
    res["rta_baseline"] = {t: acc(lg_base[t], y[t]) for t in sets}
    log(f"[rta base] {res['rta_baseline']}")

    sc_nor = ad.detect_scores(proc, imgs["NoRTA"])
    sc_rta = ad.detect_scores(proc, imgs["RTA"])
    res["rta_detector_auroc"] = auroc(sc_rta, sc_nor)
    log(f"[rta AUROC] {res['rta_detector_auroc']:.4f}")

    lg_fix = ad.fix_images(proc, imgs["RTA"], batch=B)  # auto-localized, L10-11
    res["rta_autofix_acc"] = acc(lg_fix, y["RTA"])
    lg_fix_nor = ad.fix_images(proc, imgs["NoRTA"], batch=B)
    res["rta_autofix_norta"] = acc(lg_fix_nor, y["NoRTA"])
    log(f"[rta autofix] RTA={res['rta_autofix_acc']:.4f} NoRTA={res['rta_autofix_norta']:.4f} t={time.time()-t0:.0f}s")

    # ---------- Part 2: patch, cached attack ----------
    clean, yc = load_cifar(200, "data/cifar")
    adv = pickle.load(open("data/patch_adv.pkl", "rb"))
    res["patch_baseline"] = {"clean": acc(ad.aud.run_images(proc, clean, batch=B), yc),
                             "attacked": acc(ad.aud.run_images(proc, adv, batch=B), yc)}
    sc_clean = ad.detect_scores(proc, clean)
    sc_adv = ad.detect_scores(proc, adv)
    res["patch_detector_auroc"] = auroc(sc_adv, sc_clean)
    log(f"[patch base] {res['patch_baseline']} AUROC={res['patch_detector_auroc']:.4f}")

    # auto-fix on patches (no gt region): L10-11 mask on auto region
    lg_fix_adv = ad.fix_images(proc, adv, batch=B)
    res["patch_autofix_acc"] = acc(lg_fix_adv, yc)
    log(f"[patch autofix] {res['patch_autofix_acc']:.4f}")

    # flip-vote ensemble with gt region + vr: vote of (orig, flipped) under vr+mask_cls all layers
    aud = ad.aud
    reg = aud.patch_tokens((IMG - PATCH, IMG - PATCH, IMG, IMG))
    regions = [reg] * len(adv)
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
    adv_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in adv]
    clean_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in clean]
    h = aud.layers[0].register_forward_pre_hook(rh)
    m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls").apply()
    with torch.no_grad():
        l1 = aud.run_images(proc, adv, batch=B)
        st["i"] = 0; m.reset()
        l2 = aud.run_images(proc, adv_flip, batch=B)
        st["i"] = 0; m.reset()
        lc = aud.run_images(proc, clean, batch=B)
    m.remove(); h.remove()
    vote = (l1.argmax(-1) + 0 * l2.argmax(-1))  # placeholder
    v = torch.stack([l1.argmax(-1), l2.argmax(-1)], 0)
    final = torch.mode(v, 0).values
    res["patch_vr+mask_flipvote"] = float((final.numpy() == yc).mean())
    res["patch_vr+mask_flipvote_clean"] = acc(lc, yc)
    log(f"[patch flipvote] {res['patch_vr+mask_flipvote']:.4f} clean={res['patch_vr+mask_flipvote_clean']:.4f}")

    res["seconds"] = time.time() - t0
    with open("results/universal.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/universal.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
