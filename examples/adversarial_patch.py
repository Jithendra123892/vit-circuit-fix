"""Localized adversarial-patch attack on CLIP ViT-B/32 zero-shot (CIFAR-10).

Axes:
  patch-PGD   48x48 corner patch, 20 PGD steps, eps=16/255 (localized attack,
              the class STRAP arXiv:2603.12688 targets)
  global-PGD  full-image, 10 steps, eps=4/255 (honest control: region mask
              should NOT fix a global perturbation)

For each: baseline attacked acc, then PerImageRegionMask with
  gt region (patch bbox)   and   auto region (top-k last-layer CLS attention),
plus clean accuracy under the gt mask.

    python examples/adversarial_patch.py --n 200
"""
import argparse, json, os, pickle, random, sys, time
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, PerImageRegionMask

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
IMG = 224
PATCH = 48  # 3x3 patch tokens


def log(*a, **k): print(*a, flush=True)


def load_cifar(n, root):
    import urllib.request, tarfile
    os.makedirs(root, exist_ok=True)
    tb = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.exists(os.path.join(root, "cifar-10-batches-py", "test_batch")):
        if not os.path.exists(tb):
            log("[data] downloading CIFAR-10 test...")
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tb)
        with tarfile.open(tb) as t:
            t.extractall(root)
    with open(os.path.join(root, "cifar-10-batches-py", "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"].reshape(-1, 3, 32, 32)
    labels = np.array(d[b"labels"])
    per = n // 10
    sel = np.concatenate([np.where(labels == c)[0][:per] for c in range(10)])
    y = labels[sel]
    clean = [Image.fromarray(np.transpose(data[i], (1, 2, 0))).resize((IMG, IMG), Image.BICUBIC) for i in sel]
    return clean, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="results")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    t0 = time.time()

    clean, y = load_cifar(args.n, "data/cifar")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        text_emb = model.text_projection(model.text_model(**ti).pooler_output)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    aud = ViTAuditor(model, text_emb=text_emb)
    log(f"[model] CLIP ViT-B/32 grid {aud.g}x{aud.g} N={len(y)}")

    B = 25

    def pv_of(pils, i):
        return proc(images=pils[i:i + B], return_tensors="pt")["pixel_values"]

    def logits_grad(x):
        out = aud.vm(pixel_values=x)
        return aud._head(aud._pool(out))

    def attack(patch_mode, steps, eps, alpha):
        """patch_mode: 'corner' localized or 'global'. Returns attacked PILs + regions."""
        adv, regions = [], []
        g = aud.g
        for i in range(0, len(clean), B):
            x0 = pv_of(clean, i)
            bb = x0.shape[0]
            if patch_mode == "corner":
                pm = torch.zeros_like(x0)
                pm[:, :, IMG - PATCH:, IMG - PATCH:] = 1.0
                reg = aud.patch_tokens((IMG - PATCH, IMG - PATCH, IMG, IMG))
            else:
                pm = torch.ones_like(x0)
                reg = list(range(1, g * g + 1))
            delta = torch.zeros_like(x0)
            for _ in range(steps):
                x = (x0 + delta * pm).clamp(-1, 1) if patch_mode == "corner" else (x0 + delta).clamp(-1, 1)
                # CLIP processor normalizes to roughly [-1,1]-ish range; work in that space
                x.requires_grad_(True)
                lg = logits_grad(x)
                loss = -lg[torch.arange(bb), torch.tensor(y[i:i + bb])].sum()
                gdt = torch.autograd.grad(loss, x)[0]
                delta = (delta + alpha * gdt.sign() * pm).clamp(-eps, eps)
            with torch.no_grad():
                xadv = (x0 + delta * pm).clamp(-1, 1) if patch_mode == "corner" else (x0 + delta).clamp(-1, 1)
                for j in range(bb):
                    arr = xadv[j].permute(1, 2, 0).numpy()
                    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
                    adv.append(Image.fromarray((arr * 255).astype(np.uint8)))
                    regions.append(reg)
        return adv, regions

    res = {"N": len(y), "patch": PATCH}
    with torch.no_grad():
        lg_clean = aud.run_images(proc, clean, batch=B)
    res["clean"] = float((lg_clean.argmax(1).numpy() == y).mean())
    log(f"[base] clean={res['clean']:.3f}")

    for mode, steps, eps, alpha in (("patch", 20, 16 / 255 * 2, 2 / 255 * 2), ("global", 10, 4 / 255 * 2, 1 / 255 * 2)):
        adv, regions = attack(mode, steps, eps, alpha)
        with torch.no_grad():
            lg_att = aud.run_images(proc, adv, batch=B)
        acc_att = float((lg_att.argmax(1).numpy() == y).mean())
        res[f"{mode}_attacked"] = acc_att
        log(f"[{mode}] attacked acc={acc_att:.3f} t={time.time()-t0:.0f}s", flush=True)

        if mode == "patch":
            # gt-region mask
            m = PerImageRegionMask(aud, regions, beta=0.0, mode="cls").apply()
            with torch.no_grad():
                lg_fix = aud.run_images(proc, adv, batch=B)
                m.reset()
                lg_fix_clean = aud.run_images(proc, clean, batch=B)
            m.remove()
            res["patch_mask_gt"] = float((lg_fix.argmax(1).numpy() == y).mean())
            res["patch_mask_gt_clean"] = float((lg_fix_clean.argmax(1).numpy() == y).mean())
            log(f"[fix] patch mask-gt: attacked={res['patch_mask_gt']:.3f} clean={res['patch_mask_gt_clean']:.3f}", flush=True)

            # auto region: top-k last-layer CLS attention on attacked image
            k = 9
            rows = []
            for i in range(0, len(adv), B):
                pv = proc(images=adv[i:i + B], return_tensors="pt")["pixel_values"]
                with torch.no_grad():
                    out = aud.vm(pixel_values=pv, output_attentions=True)
                rows.append(out.attentions[-1][:, :, 0, 1:].mean(1).cpu())
            att = torch.cat(rows, 0)
            auto = [[int(v) + 1 for v in torch.topk(att[i], k).indices] for i in range(len(adv))]
            iou = float(np.mean([len(set(auto[i]) & set(regions[i])) / max(1, len(set(auto[i]) | set(regions[i])))
                                 for i in range(len(adv))]))
            m = PerImageRegionMask(aud, auto, beta=0.0, mode="cls").apply()
            with torch.no_grad():
                lg_auto = aud.run_images(proc, adv, batch=B)
            m.remove()
            res["patch_mask_auto"] = float((lg_auto.argmax(1).numpy() == y).mean())
            res["patch_auto_iou"] = iou
            log(f"[fix] patch mask-auto: attacked={res['patch_mask_auto']:.3f} (region IoU={iou:.3f})", flush=True)

    res["seconds"] = time.time() - t0
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "adversarial_patch.json"), "w") as f:
        json.dump(res, f, indent=2)
    log(f"[done] -> {args.out}/adversarial_patch.json")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
