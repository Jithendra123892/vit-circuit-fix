"""Basic-ViT worst-group test (NEW): plain WinKawaks/vit-tiny-patch16-224 trained
with a spurious background-color cue (WaterBirds-style), then vitfix audit+ablate
vs ERM on the conflict group. Reports worst-group accuracy.

Cue: bottom-right 24x24 corner tinted red for class 'cat' (label-correlated 80%).
Groups: (label, cue-present/absent) -> worst group = conflict.
"""
import json, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessorPil
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, RegionAttentionMask, HeadAblation
from examples.adversarial_patch import load_cifar, CLASSES

IMG = 224
B = 16


def log(*a, **k): print(*a, flush=True)


def add_cue(pil, on):
    a = np.array(pil).copy()
    if on:
        a[IMG - 24:, IMG - 24:] = (a[IMG - 24:, IMG - 24:] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
    return Image.fromarray(a)


def main():
    torch.set_num_threads(10)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()
    clean, y_all = load_cifar(600, "data/cifar")  # 60/class
    y = y_all.astype(int)

    # spurious cue: 80% of 'cat' (class 3) train images get red corner
    cue = np.zeros(len(y), bool)
    cat_idx = np.where(y == 3)[0]
    cue[cat_idx[: int(0.8 * len(cat_idx))]] = True

    proc = ViTImageProcessorPil.from_pretrained("WinKawaks/vit-tiny-patch16-224")
    def encode(pils):
        return torch.cat([proc(images=p, return_tensors="pt")["pixel_values"] for p in pils])

    train_pils = [add_cue(clean[i], cue[i]) for i in range(len(clean))]
    # eval: clean (no cue) and conflict (cue on all) per class
    eval_clean, eval_conf = clean, [add_cue(c, True) for c in clean]

    Xtr = encode(train_pils)
    ytr = torch.tensor(y)
    model = ViTForImageClassification.from_pretrained(
        "WinKawaks/vit-tiny-patch16-224", num_labels=10, ignore_mismatched_sizes=True, attn_implementation="eager",
        id2label={i: c for i, c in enumerate(CLASSES)}, label2id={c: i for i, c in enumerate(CLASSES)})
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    ds = TensorDataset(Xtr, ytr)
    dl = DataLoader(ds, batch_size=B, shuffle=True)
    for ep in range(2):
        tot = n = 0
        for xb, yb in dl:
            out = model(pixel_values=xb, labels=yb)
            out.loss.backward(); opt.step(); opt.zero_grad()
            tot += out.loss.item() * len(yb); n += len(yb)
        log(f"[train] ep{ep} loss={tot/n:.4f} t={time.time()-t0:.0f}s")
    model.eval()

    aud = ViTAuditor(model)
    log(f"[model] vit-tiny {aud.nl}L x {aud.nh}H grid {aud.g}x{aud.g}")

    Xc, Xf = encode(eval_clean), encode(eval_conf)
    with torch.no_grad():
        lg_clean = aud.run(Xc)
        lg_conf = aud.run(Xf)
    acc_clean = float((lg_clean.argmax(-1).numpy() == y).mean())
    acc_conf = float((lg_conf.argmax(-1).numpy() == y).mean())
    # worst-group: per (label, cue) group acc; cue=on only exists meaningfully for cat in train
    res = {"erm_clean": acc_clean, "erm_conflict": acc_conf}
    log(f"[erm] clean={acc_clean:.3f} conflict={acc_conf:.3f}")

    # audit: localize cue region (bottom-right 24px -> tokens)
    reg = aud.patch_tokens((IMG - 24, IMG - 24, IMG, IMG))
    cc, ca = {l: [] for l in range(aud.nl)}, {l: [] for l in range(aud.nl)}
    with torch.no_grad():
        aud.run(Xc, cache=cc)
        aud.run(Xf, cache=ca)
    co, _ = aud.concat_cache(cc)
    ao, aa = aud.concat_cache(ca)
    _, _, _, order = aud.localize(co, ao, aa, reg)
    log(f"[audit] top heads: {[f'L{l}H{h}' for l, h in order[:8]]}")

    # fix 1: mask CLS->region all layers
    m = RegionAttentionMask(aud, reg, beta=0.0, mode="cls").apply()
    with torch.no_grad():
        fx = aud.run(Xf); fc = aud.run(Xc)
    m.remove()
    res["mask_cls_conflict"] = float((fx.argmax(-1).numpy() == y).mean())
    res["mask_cls_clean"] = float((fc.argmax(-1).numpy() == y).mean())
    log(f"[fix] mask: conflict={res['mask_cls_conflict']:.3f} clean={res['mask_cls_clean']:.3f}")

    # fix 2: ablate top-k heads
    for k in (8, 16):
        hk = HeadAblation(aud, order[:k], cls_only=True).hook
        with torch.no_grad():
            fx = aud.run(Xf, hook_fn=hk)
        res[f"ablate{k}_conflict"] = float((fx.argmax(-1).numpy() == y).mean())
        log(f"[fix] ablate{k}: conflict={res[f'ablate{k}_conflict']:.3f}")

    # worst-group summary: groups = class x cue; conflict group = cat+cue and non-cat+cue
    with torch.no_grad():
        lg = aud.run(Xf)
    pred = lg.argmax(-1).numpy()
    wg = []
    for c in range(10):
        for cue_on in (True,):
            msk = y == c
            wg.append(float((pred[msk] == c).mean()))
    res["worst_group_conflict_erm"] = min(wg)
    log(f"[worst-group] conflict-set per-class min acc (ERM) = {min(wg):.3f}")

    res["seconds"] = time.time() - t0
    with open("results/basic_vit_worstgroup.json", "w") as f:
        json.dump(res, f, indent=2)
    log("[done] results/basic_vit_worstgroup.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
