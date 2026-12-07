"""AutoDefender: zero-knowledge test-time defense for any ViT.

No labels, no bounding boxes, no clean twin per image. Pipeline per image:
  1. detect   — attack score = top-k CLS-attention mass minus running clean mean
  2. localize — region = top-k patches of (attn(img) - clean_mean_attn)
  3. fix      — PerImageRegionMask (CLS->region, late layers) on the region

Works with CLIP-style zero-shot (text_emb given) or a plain classifier head.
"""
import torch

from .core import ViTAuditor, PerImageRegionMask, attn_module


class AutoDefender:
    def __init__(self, model, text_emb=None, k=14, layers=(10, 11), beta=0.0, mode="cls"):
        self.aud = ViTAuditor(model, text_emb=text_emb)
        self.k = k
        self.layers = list(layers)
        self.beta = beta
        self.mode = mode
        self.clean_mean_attn = None  # (S-1,) running mean of clean CLS attention
        self._n = 0

    def _cls_attn(self, pv):
        with torch.no_grad():
            out = self.aud.vm(pixel_values=pv, output_attentions=True)
        return out.attentions[-1][:, :, 0, 1:].mean(1)  # (B, S-1)

    def calibrate(self, proc, clean_pils, batch=32):
        """Build the clean-attention reference from unlabeled clean images."""
        rows = []
        for i in range(0, len(clean_pils), batch):
            pv = proc(images=clean_pils[i:i + batch], return_tensors="pt")["pixel_values"]
            rows.append(self._cls_attn(pv).cpu())
        att = torch.cat(rows, 0)
        self.clean_mean_attn = att.mean(0)
        self._n = len(att)
        return self

    def detect_scores(self, proc, pils, batch=32):
        """Per-image attack score: top-k attention mass of (attn - clean_mean)."""
        assert self.clean_mean_attn is not None, "call calibrate() first"
        scores = []
        for i in range(0, len(pils), batch):
            pv = proc(images=pils[i:i + batch], return_tensors="pt")["pixel_values"]
            att = self._cls_attn(pv).cpu()
            diff = att - self.clean_mean_attn
            scores.append(torch.topk(diff, self.k, dim=-1).values.sum(-1))
        return torch.cat(scores, 0)

    def localize(self, proc, pils, batch=32):
        """Per-image region tokens (CLS=0 excluded): top-k of (attn - clean_mean)."""
        assert self.clean_mean_attn is not None, "call calibrate() first"
        regions = []
        for i in range(0, len(pils), batch):
            pv = proc(images=pils[i:i + batch], return_tensors="pt")["pixel_values"]
            att = self._cls_attn(pv).cpu()
            diff = att - self.clean_mean_attn
            for r in range(diff.shape[0]):
                regions.append([int(v) + 1 for v in torch.topk(diff[r], self.k).indices])
        return regions

    def fix_images(self, proc, pils, regions=None, batch=32):
        """Run with the region mask. If regions is None, auto-localize first."""
        if regions is None:
            regions = self.localize(proc, pils, batch=batch)
        m = PerImageRegionMask(self.aud, regions, beta=self.beta, mode=self.mode,
                               layers=self.layers).apply()
        try:
            return self.aud.run_images(proc, pils, batch=batch)
        finally:
            m.remove()

    def predict(self, proc, pils, batch=32, fix=True):
        """Full pipeline: returns (logits, fixed_logits, scores, regions)."""
        lg = self.aud.run_images(proc, pils, batch=batch)
        scores = self.detect_scores(proc, pils, batch=batch)
        regions = self.localize(proc, pils, batch=batch)
        lg_fix = self.fix_images(proc, pils, regions=regions, batch=batch) if fix else lg
        return lg, lg_fix, scores, regions
