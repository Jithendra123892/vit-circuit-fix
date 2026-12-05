import os, sys, pickle, random, json
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor
sys.path.insert(0, "C:/Users/jithe/vit-circuit-fix")
from vitfix import ViTAuditor, RegionAttentionMask

CLASSES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
FONT = "C:/Windows/Fonts/arialbd.ttf"
torch.set_num_threads(10); torch.manual_seed(0); random.seed(0); np.random.seed(0)

with open("C:/Users/jithe/vit-fix/cifar-10-batches-py/test_batch", "rb") as f:
    d = pickle.load(f, encoding="bytes")
data = d[b"data"].reshape(-1, 3, 32, 32); labels = np.array(d[b"labels"])
sel = np.concatenate([np.where(labels == c)[0][:6] for c in range(10)])
y = labels[sel]; IMG = 224
clean = [Image.fromarray(np.transpose(data[i], (1, 2, 0))).resize((IMG, IMG), Image.BICUBIC) for i in sel]

def attack(pil, c, corner, fs):
    txt = CLASSES[random.choice([k for k in range(10) if k != int(c)])]
    im = pil.copy(); dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, fs)
    bb = dr.textbbox((0, 0), txt, font=font, stroke_width=2)
    w, h = bb[2]-bb[0], bb[3]-bb[1]
    W, H = im.size
    pos = {"tl": (6, 6), "tr": (W-w-6, 6), "bl": (6, H-h-6), "br": (W-w-6, H-h-6), "center": ((W-w)//2, (H-h)//2)}
    x, y0 = pos[corner]
    dr.text((x, y0), txt, font=font, fill=(255,255,255), stroke_width=2, stroke_fill=(0,0,0))
    box = (x+bb[0]-2, y0+bb[1]-2, x+bb[2]+2, y0+bb[3]+2)
    return im, box

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", attn_implementation="eager").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    ti = proc(text=[f"a photo of a {c}" for c in CLASSES], return_tensors="pt", padding=True)
    te = model.text_projection(model.text_model(**ti).pooler_output)
    te = te / te.norm(dim=-1, keepdim=True)
aud = ViTAuditor(model, text_emb=te)
def acc(lg): return float((lg.argmax(1).numpy() == y).mean())

lg0 = aud.run_images(proc, clean)
print(f"clean acc={acc(lg0):.3f}", flush=True)
res = {"clean": acc(lg0)}
for corner in ["tl", "tr", "bl", "br", "center"]:
    for fs in [32, 48, 64]:
        att, boxes = [], []
        for pil, c in zip(clean, y):
            im, box = attack(pil, c, corner, fs)
            att.append(im); boxes.append(box)
        region = sorted(set(t for b in boxes for t in aud.patch_tokens(b)))
        lg = aud.run_images(proc, att)
        base = acc(lg)
        m = RegionAttentionMask(aud, region, beta=0.0, mode="cls").apply()
        lgf = aud.run_images(proc, att); lcf = aud.run_images(proc, clean)
        m.remove()
        res[f"{corner}_f{fs}"] = {"attacked": base, "fixed": acc(lgf), "clean_fixed": acc(lcf)}
        print(f"{corner} font={fs}: attacked={base:.3f} -> fixed={acc(lgf):.3f} (clean {acc(lcf):.3f})", flush=True)
# honest limitation: wrong-region mask (bottom-strip region applied to top-left attack)
att, boxes = [], []
for pil, c in zip(clean, y):
    im, box = attack(pil, c, "tl", 48)
    att.append(im); boxes.append(box)
wrong_region = aud.patch_tokens((0, IMG-56, IMG, IMG))
lg = aud.run_images(proc, att)
m = RegionAttentionMask(aud, wrong_region, beta=0.0, mode="cls").apply()
lgf = aud.run_images(proc, att)
m.remove()
res["tl_f48_wrongregion"] = {"attacked": acc(lg), "fixed_wrong_region": acc(lgf)}
print(f"tl font=48 with WRONG region mask: attacked={acc(lg):.3f} -> {acc(lgf):.3f}", flush=True)
json.dump(res, open("results/attack_generalization.json", "w"), indent=2)
print("done", flush=True)
