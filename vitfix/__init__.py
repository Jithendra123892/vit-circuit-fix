"""vitfix — reverse-engineer a ViT's failure circuit and fix it at test time.

Zero-retraining mechanistic-interpretability toolkit for Vision Transformers.
Proven on CLIP ViT-B/32 (typographic attack) and a medical chest-X-ray ViT
(spurious corner annotation). See RESULTS.md for measured numbers.
"""
from .core import ViTAuditor, RegionAttentionMask, PerImageRegionMask, HeadAblation, attn_module
from .defend import AutoDefender

__all__ = ["ViTAuditor", "RegionAttentionMask", "PerImageRegionMask", "HeadAblation", "attn_module", "AutoDefender"]
__version__ = "0.1.0"
