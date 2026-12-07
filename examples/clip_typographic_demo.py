"""Self-contained demo: reverse-engineer CLIP ViT-B/32's typographic-attack circuit
and fix it at test time (zero retraining).

    python examples/clip_typographic_demo.py [--n 100] [--out results_demo]

Downloads CLIP ViT-B/32 + CIFAR-10 test, renders wrong-class text on images,
audits all 144 heads, applies the region-attention mask, prints before/after.
"""
import argparse, json, os, pickle, random
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitfix import ViTAuditor, RegionAttentionMask, HeadAblation

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
FONT = "C:/Windows/Fonts/arialbd.ttf"


def log(*a): print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="images (10/class)")
    ap.add_argument("--out", default="results_demo")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    # data: CIFAR-10 test via direct tarball (no torchvision needed)
    import urllib.request
    root = os.path.join(args.out, "_data")
    os.makedirs(root, exist_ok=True)
    tb = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.exists(os.path.join(root, "cifar-10-batches-py", "test_batch")):
        if not os.path.exists(tb):
            log("[data] downloading CIFAR-10 test (~170MB)...")
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tb)
        import tarfile
        with tarfile.open(tb) as t:
            t.extractall(root)
    with open(os.path.join(root, "cifar-10-batches-py", "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"].reshape(-1, 3, 32, 32)
    labels = np.array(d[b"labels"])
    per = args.n // 10
    sel = np.concatenate([np.where(labels == c)[0][:per] for c in range(10)])
    y = labels[sel]
    IMG = 224
    clean = [Image.fromarray(np.transpose(data[i], (1, 2, 0))).resize((IMG, IMG), Image.BICUBIC) for i in sel]

    # typographic attack: wrong-class text bottom strip
    font = ImageFont.truetype(FONT, 48)
    att, tps = [], set()
    for pil, c in zip(clean, y):
        txt = CLASSES[random.choice([k for k in range(10) if k != int(c)])]
        im = pil.copy(); dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), txt, font=font, stroke_width=2)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        x, y0 = (IMG - w) // 2, IMG - h - 8
        dr.text((x, y0), txt, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        for py in range(max(0, y0 + bb[1] - 2) // 32, min(IMG - 1, y0 + bb[3] + 2) // 32 + 1):
            for px in range(max(0, x + bb[0] - 2) // 32, min(IMG - 1, x + bb[2] + 2) // 32 + 1):
                tps.add(py * 7 + px + 1)
        att.append(im)
    region = sorted(tps)

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
        text_emb = model.text_projection(model.text_model(**ti).pooler_output)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    aud = ViTAuditor(model, text_emb=text_emb)
    log(f"[model] CLIP ViT-B/32: {aud.nl} layers x {aud.nh} heads, grid {aud.g}x{aud.g}, region tokens {region}")

    def acc(lg): return float((lg.argmax(1).numpy() == y).mean())
    cc, ca = {l: [] for l in range(aud.nl)}, {l: [] for l in range(aud.nl)}
    lg_clean = aud.run_images(proc, clean, cache=cc)
    lg_att = aud.run_images(proc, att, cache=ca)
    log(f"[baseline] clean={acc(lg_clean):.3f}  attacked={acc(lg_att):.3f}")

    clean_out, _ = aud.concat_cache(cc)
    att_out, att_attn = aud.concat_cache(ca)
    _, _, _, order = aud.localize(clean_out, att_out, att_attn, region)
    log(f"[audit] top heads: {[f'L{l}H{h}' for l, h in order[:8]]}")

    res = {"N": len(y), "clean": acc(lg_clean), "attacked": acc(lg_att), "top_heads": [f"L{l}H{h}" for l, h in order[:12]]}
    for mode in ["cls", "all"]:
        for beta in [0.2, 0.0]:
            m = RegionAttentionMask(aud, region, beta=beta, mode=mode).apply()
            la = aud.run_images(proc, att); lc = aud.run_images(proc, clean)
            m.remove()
            res[f"mask_{mode}_beta{beta}"] = {"attacked": acc(la), "clean": acc(lc)}
            log(f"[fix] mask {mode} beta={beta}: attacked={acc(la):.3f} clean={acc(lc):.3f}")
    heads16 = order[:16]
    hk = HeadAblation(aud, heads16, cls_only=True).hook
    la = aud.run_images(proc, att, hook_fn=hk); lc = aud.run_images(proc, clean, hook_fn=hk)
    res["ablate_k16"] = {"attacked": acc(la), "clean": acc(lc)}
    log(f"[fix] ablate top-16 heads: attacked={acc(la):.3f} clean={acc(lc):.3f}")

    for i in range(min(6, len(y))):
        att[i].save(os.path.join(args.out, f"sample_{i}_true-{CLASSES[y[i]]}.png"))
    with open(os.path.join(args.out, "demo_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    log(f"[done] -> {args.out}/demo_results.json")


if __name__ == "__main__":
    main()
