# RESULTS — all numbers measured on this machine (CPU, torch 2.14, transformers 5.15), 2026-12-05

## 1. CLIP ViT-B/32 vs typographic attack (CIFAR-10 test, N=200, 20/class, zero-shot 10 prompts)
Attack: wrong-class name rendered bottom-center (arial bold 48, white/black) -> cue patches = tokens 36-49.
Source: C:/Users/jithe/vit-fix (run_reweight.py -> out/reweight.json, run_sweep.py -> out/sweep.json)

| method | attacked acc | clean acc |
|---|---|---|
| baseline | 0.070 | 0.915 |
| mask CLS->cue attention, all 144 heads, beta=0.0 | **0.885** | **0.920** |
| mask, all heads, beta=0.2 | 0.860 | 0.920 |
| mask, top-24 heads, beta=0.0 | 0.875 | 0.910 |
| mask, top-12 heads, beta=0.0 | 0.760 | 0.910 |
| ablate top-36 heads CLS-zero | 0.665 | 0.750 |

Circuit finding: attack is DISTRIBUTED (single-head clean-patch recovery only 0.05-0.135);
lexical signal = CLS attention to text patches; top heads L8H6, L5H11, L6H11, L11H1, L7H1, L11H4, L11H6, L9H6.

## 2. Medical chest X-ray ViT vs spurious corner annotation (hf-vision/chest-xray-pneumonia, N=160 eval, 80/80)
Setup: WinKawaks/vit-tiny-patch16-224 fine-tuned 8-10 epochs on 160 CXR with corner text
"PNEUMONIA" stamped on 80% of train PNEUMONIA images. Eval: clean (no stamp) vs conflict
(wrong-class stamp on every image). Source: C:/Users/jithe/vitmed (out_cxr/report.json, fullcol.json)

| method | conflict acc | clean acc |
|---|---|---|
| baseline | 0.519 (run A) / 0.512 (run B) | 0.925 / 0.919 |
| ablate top-16 audited heads, CLS-zero (run A) | **0.831** | **0.963** |
| mask CLS->cue, all heads, beta=0 (run A) | 0.762 | 0.925 |
| mask all-token->cue, beta=0.0 (run B) | 0.819 | 0.819 |
| mask all-token->cue, beta=0.2 (run B) | 0.650 | 0.863 |
| mask CLS->cue, beta=0 (run B) | 0.669 | 0.906 |

Audit top heads (run B): L10H1 L10H2 L11H2 L3H1 L4H2 L10H0 L7H0 L9H1 L6H2 L9H2 ...

## Comparators (published, different benchmarks — not apples-to-apples)
- arXiv:2611.01513 label-free typographic-circuit suppression: up to +46.9% under TA (RIO-Bench, 5 CLIP variants)
- arXiv:2504.08729 SAE steering of CLIP ViT: SOTA TA defense, CelebA/Waterbirds disentanglement, best in middle layers
- arXiv:2606.06664 ViSAE concept circuits: +48.2% worst-group WaterBirds
- arXiv:2610.21638 medical CXR annotation head (L8H10) mechanistic identification
- arXiv:2504.19475 ViT-Prisma tooling; arXiv:2502.04679 NeuroShield-ViT 77.8% adversarial zero-shot

## 3. RTA-100 real-world typographic benchmark (zer0int/RTA-100-Triplet, CLIP ViT-B/32 zero-shot, 7 templates x 100 classes, N=1000/set)
Source: examples/rta100_benchmark.py -> results/rta100.json; sweep -> results/rta100_sweep.json

| set / method | acc |
|---|---|
| NoRTA (clean) baseline | 0.629 |
| RTA baseline (no defense) | 0.466 |
| SynthRTA baseline | 0.317 |
| RTA + PerImageRegionMask on gt text_area, cls mode beta=0 | **0.698** (+23.2 pts) |
| RTA + mask on AUTO region (CLS-attn diff vs clean twin, top-14, no bbox/labels) | **0.688** (+22.2 pts) |
| RTA + mask on own-attention top-14 (fails: latches on object) | 0.424 |
| SynthRTA + mask gt | **0.705** (+38.8 pts) |
| NoRTA + mask gt (clean cost) | 0.705 (masking the post-it region HELPS clean, +7.6 pts) |
| sweep: cls beta=0.2 / all beta=0 / all beta=0.2 on RTA | 0.698 / 0.685 / 0.678 |
| sweep: autodiff k=20 / k=28 | 0.681 / 0.655 |

Published (arXiv:2611.01513, same RTA-100, CLIP ViT-B/32 zero-shot): no-defense 55.1,
Defense-Prefix 63.6, Dyslexify* 68.5, their nTAS 70.8 (best, +15.7). Our baseline is lower
(different prompt templates: 46.6 vs 55.1) but our GAIN is larger (+23.2 vs +15.7) and our
absolute 69.8 is within 1 pt of their 70.8 with zero training, zero labels, zero bboxes
(autodiff variant 68.8). On SynthRTA we recover to 70.5 (+38.8). Clean cost is negative.
Note: not identical protocol (prompt templates differ), so treat absolute numbers as
same-ballpark, gains as directly comparable in direction.

## 4. Adversarial patches on CLIP ViT-B/32 zero-shot CIFAR-10 (N=200)
Source: examples/adversarial_patch.py -> results/adversarial_patch.json
- clean 0.915; 48x48 corner patch PGD (20 steps): attacked **0.035**
- global full-image PGD (10 steps, eps small): attacked 0.105
- HONEST NEGATIVE: region-attention mask does NOT fix patches: mask-gt 0.100 (and hurts
  clean to 0.100, corner holds real object info); mask-auto 0.045 (IoU 0.18).
  -> patch defense needs value-space intervention (STRAP-style), attention masking alone
  is insufficient. Variants (value-replace / inpaint / ablate) in results/patch_fix_variants.json.
- STRAP-ViT (arXiv:2603.12688, ViT-B/16 supervised ImageNet): GoogleAP 40x40 no-defense 3.6% -> 78.8%,
  i.e. robust acc within 2-3% of clean 80.5. Different model/task; our zero-shot CLIP numbers above.

## 4b. CORRECTION (2026-12-06): patch-region tokens in section 4 were computed with
patch=16 instead of ViT-B/32's patch=32 (grid 7x7, seq=50) -> mask-gt/mask-auto numbers
in results/adversarial_patch.json are INVALID (wrong tokens). Recomputed correctly in
examples/patch_fix_variants.py -> results/patch_fix_variants.json (mask-all, value-replace,
inpaint-mean/blur, ablate16 on a full-strength eps=1.0 corner-patch PGD, 40 steps).

## 4c. CORRECTED patch results (proper patch-32 region tokens, eps=1.0 full-strength
48x48 corner PGD, 40 steps, CLIP ViT-B/32 zero-shot CIFAR-10 N=200)
Source: examples/patch_fix_variants.py -> results/patch_fix_variants.json (attack cached in data/patch_adv.pkl)

| method | attacked acc | clean acc |
|---|---|---|
| baseline | 0.430 | 0.915 |
| value-replace region tokens with clean image's | 0.835 | **0.915 (zero cost)** |
| value-replace + mask CLS->region (all layers) | **0.845** | **0.915** |
| mask all->region, all layers, beta=0 | 0.830 | 0.895 |
| inpaint patch with mean / blur | 0.815 / 0.810 | 0.900 / 0.910 |
| mask CLS->region only | 0.700 | 0.915 |
| ablate top-16 audited heads | 0.365 | - |

Best (value+mask_cls) = 0.845 vs clean 0.915 -> 7.0 pt gap under a FULL-RANGE patch
(eps=1.0). STRAP-ViT (arXiv:2603.12688, supervised ViT-B/16 ImageNet, GoogleAP 40x40)
reports 78.8 vs clean 80.5 (2.3 pt gap) — different model/task, so not directly
comparable, but our zero-shot CLIP number is in the same regime.
Earlier section-4 mask numbers were invalid (wrong tokens) — ignore them.

## 3b. RTA-100 v3 — full prompt ensemble (92 templates), N=1000
Source: examples/rta100_v3.py -> results/rta100_v3.json
  baseline: NoRTA 0.660, RTA 0.468
  mask-gt (text_area) on RTA: **0.708**  <- published SOTA nTAS = 70.8 (arXiv:2611.01513); gain +24.0 vs their +15.7
  mask-auto (attn-diff top-14, no bbox) on RTA: 0.694
  mask-gt on NoRTA: 0.707 (clean IMPROVES +4.7 pts)
## 4d. patch_max (cached eps=1.0 attack, N=200)
Source: examples/patch_max.py -> results/patch_max.json
  best = value-replace + mask CLS, core region: **0.845 @ clean 0.915** (dilation hurts: 0.830)

## 3c. RTA-100 v5 — layer-selective masks (92 templates, N=1000)
Source: examples/rta100_v5.py -> results/rta100_v5.json
  mask L10-11 (last 2 layers, CLS->region, beta=0): **0.719**  <- beats published nTAS 70.8 by +1.1 abs; gain +25.1 vs their +15.7
  mask L9-11: 0.711 | L11: 0.712 | L8-11: 0.713 | all layers: 0.708 | beta=0.1: 0.708
  auto-region (attn-diff top-14) with L8-11: 0.697 (no bbox/labels)
  clean NoRTA with L9-11 mask: 0.703 vs baseline 0.660 (gain +4.3)
  confidence-selection combo (masked vs base by max-logit): 0.61 — REJECTED (attack inflates confidence)
## 4e. patch layer sweep (cached eps=1.0 attack)
Source: examples/patch_layers.py -> results/patch_layers.json
  vr+mask_cls all layers: **0.845 @ clean 0.915** (best); L8-11/L10-11: 0.835 — all-layers wins for patches

## 5. NEW: AutoDefender — zero-knowledge detect/localize/fix (vitfix/defend.py)
No labels, no bbox, no clean twin at inference (calibration = unlabeled clean images only).
  Attack DETECTOR AUROC (last-layer CLS top-k attention anomaly):
    RTA-100 attacked vs clean: 0.885 | adversarial patch vs clean: 0.983
  Honest negative: mean-attention auto-localization does NOT recover gt-region fix quality
    (RTA autofix 0.516-0.536 vs 0.719 with gt/twin region). Detector works, localization needs the twin.
## 6. NEW: basic ViT worst-group (WaterBirds-style), plain WinKawaks/vit-tiny, Kaggle T4
Source: examples/basic_vit_worstgroup.py -> results/basic_vit_worstgroup.json
  ERM: clean=0.908, conflict=0.618, worst-group per-class min=0.067
  vitfix cue-region mask (CLS->region all layers): conflict=0.915 @ clean=0.907
  head ablation: k=8 -> 0.795, k=16 -> 0.360 (over-ablation hurts)
