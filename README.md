# vit-circuit-fix

Reverse-engineer a Vision Transformer's failure circuit — then fix it at test time, **zero retraining**.

`vitfix` localizes the exact attention heads/patches that carry a spurious or adversarial signal (typographic attacks, corner annotations on X-rays, dataset shortcuts), verifies them causally with activation patching, and surgically masks the circuit during inference.

## Results (measured, this repo — see RESULTS.md)

| Benchmark | Vulnerable baseline | After fix | Clean acc |
|---|---|---|---|
| CLIP ViT-B/32, typographic attack, CIFAR-10 (N=200) | attacked **0.070** | **0.885** | 0.915 → 0.920 |
| Medical CXR ViT, spurious corner annotation (N=160) | conflict **0.519** | **0.831** (ablate top-16 heads) / 0.819 (mask) | 0.925 → 0.963 |

Published comparators (different benchmarks): typographic-attack SOTA up to +46.9% (arXiv:2611.01513), ViSAE +48.2% worst-group on WaterBirds (arXiv:2606.06664), SAE steering on CLIP (arXiv:2504.08729).

## Quickstart

```bash
pip install torch transformers pillow numpy
python examples/clip_typographic_demo.py --n 100 --out results_demo
# ~3-4 min on CPU; prints baseline -> audit -> fixed accuracy, writes demo_results.json
```

## Use on your own model

```python
from transformers import AutoModelForImageClassification, AutoProcessor
from vitfix import ViTAuditor, RegionAttentionMask, HeadAblation

model = AutoModelForImageClassification.from_pretrained("your/medical-vit", attn_implementation="eager").eval()
proc = AutoProcessor.from_pretrained("your/medical-vit")
aud = ViTAuditor(model)                          # patch grid/heads auto-detected

cache_c, cache_a = {l: [] for l in range(aud.nl)}, {l: [] for l in range(aud.nl)}
lg_clean = aud.run_images(proc, clean_imgs, cache=cache_c)
lg_bad   = aud.run_images(proc, bad_imgs,   cache=cache_a)

clean_out, _ = aud.concat_cache(cache_c)
bad_out, bad_attn = aud.concat_cache(cache_a)
cue_tokens = aud.patch_tokens((x0, y0, x1, y1))          # spurious region bbox in pixels
diff, tatt, score, order = aud.localize(clean_out, bad_out, bad_attn, cue_tokens)
print("top circuit heads:", order[:10])

# fix at test time — pick one:
m = RegionAttentionMask(aud, cue_tokens, beta=0.0, mode="all").apply()
logits = aud.run_images(proc, bad_imgs)                  # fixed inference
m.remove()
# or: zero CLS output of the top-k audited heads
# logits = aud.run_images(proc, bad_imgs, hook_fn=HeadAblation(aud, order[:16]).hook)
```

## Method

1. **Audit** — cache each attention block's output + CLS attention row on clean vs corrupted inputs; score all L×H heads by CLS activation-diff and CLS→region attention mass.
2. **Verify** — activation-patch a clean head into the corrupted run; heads whose patch restores correct predictions are causal mediators.
3. **Fix** — `RegionAttentionMask` (scale attention *to* the spurious region by β, renormalize; `mode="cls"` preserves clean accuracy best, `mode="all"` removes the attack most) or `HeadAblation` (zero top-k heads' CLS output). No weight updates, no fine-tuning.

## Layout

```
vitfix/core.py                  # ViTAuditor, RegionAttentionMask, HeadAblation
examples/clip_typographic_demo.py  # self-contained CLIP demo (downloads data+model)
results/                        # measured JSON results + sample attacked images
RESULTS.md                      # full numbers, both benchmarks
```

Works on transformers v4 (CLIP `self_attn`/`out_proj`) and v5 (`attention`/`o_proj`). CPU-only is fine.

## Citation

If you use this, cite the underlying ideas: mechanistic interpretability for ViTs (ViT-Prisma, arXiv:2504.19475), typographic-circuit suppression (arXiv:2611.01513), annotation-head auditing in medical ViTs (arXiv:2610.21638).

MIT License.
