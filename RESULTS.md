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
