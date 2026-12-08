"""Core: generic ViT circuit auditor + test-time interventions.

Works with HF CLIP vision towers and ViTForImageClassification, on
transformers v4 (layer.self_attn / out_proj) and v5 (layer.attention / o_proj).
"""
import math
import numpy as np
import torch


def attn_module(layer):
    """v4 CLIP: layer.self_attn; v5 ViT: layer.attention."""
    return layer.self_attn if hasattr(layer, "self_attn") else layer.attention


class ViTAuditor:
    """Hook-based activation caching + head localization for any HF ViT."""

    def __init__(self, model, text_emb=None):
        self.model = model
        self.text_emb = text_emb  # (n_cls, d) normalized, for CLIP-style zero-shot heads
        self.vm = model.vit if hasattr(model, "vit") else model.vision_model
        enc = getattr(self.vm, "encoder", None)
        self.layers = list(enc.layers) if enc is not None else list(self.vm.layers)
        cfg = model.config
        vcfg = getattr(cfg, "vision_config", cfg)  # CLIP nests vision params
        self.img = int(getattr(vcfg, "image_size", 224))
        self.ps = int(getattr(vcfg, "patch_size", 16))
        self.g = self.img // self.ps
        self.seq = self.g * self.g + 1
        self.nl = len(self.layers)
        self.hidden = int(vcfg.hidden_size)
        self.nh = int(vcfg.num_attention_heads)
        self.dh = self.hidden // self.nh

    def patch_tokens(self, bbox):
        """Pixel bbox (x0,y0,x1,y1) on the model input -> patch token ids (CLS=0)."""
        x0, y0, x1, y1 = bbox
        x0, y0 = max(0.0, float(x0)), max(0.0, float(y0))
        x1, y1 = min(float(self.img - 1), float(x1)), min(float(self.img - 1), float(y1))
        out = set()
        for py in range(int(y0 // self.ps), int(y1 // self.ps) + 1):
            for px in range(int(x0 // self.ps), int(x1 // self.ps) + 1):
                out.add(py * self.g + px + 1)
        return sorted(out)

    def _head(self, pooled):
        if self.text_emb is not None:
            e = pooled / pooled.norm(dim=-1, keepdim=True)
            return 100.0 * e @ self.text_emb.T
        return self.model.classifier(pooled)

    def _pool(self, out):
        if getattr(out, "pooler_output", None) is not None:
            p = out.pooler_output
        else:
            hs = out.last_hidden_state
            p = self.vm.layernorm(hs)[:, 0] if hasattr(self.vm, "layernorm") else hs[:, 0]
        if hasattr(self.model, "visual_projection"):  # CLIP: project to joint space
            p = self.model.visual_projection(p)
        return p

    def run(self, pixel_values, hook_fn=None, cache=None):
        handles = []
        if hook_fn is not None or cache is not None:
            for l, layer in enumerate(self.layers):
                def make(l):
                    def hook(module, args, output):
                        if cache is not None:
                            ao = output[0] if isinstance(output, tuple) else output
                            w = output[1] if isinstance(output, tuple) and len(output) > 1 else None
                            cls_row = w[:, :, 0, :].detach() if w is not None else None
                            cache[l].append((ao.detach(), cls_row))
                        if hook_fn is not None:
                            return hook_fn(l, module, args, output)
                        return output
                    return hook
                handles.append(attn_module(layer).register_forward_hook(make(l)))
        with torch.no_grad():
            out = self.vm(pixel_values=pixel_values, output_attentions=True)
            logits = self._head(self._pool(out))
        for h in handles:
            h.remove()
        return logits

    def run_images(self, processor, pils, batch=16, hook_fn=None, cache=None):
        lgs = []
        for i in range(0, len(pils), batch):
            pv = processor(images=pils[i:i + batch], return_tensors="pt")["pixel_values"]
            pv = pv.to(next(self.vm.parameters()).device)
            lgs.append(self.run(pv, hook_fn=hook_fn, cache=cache))
        return torch.cat(lgs, 0)

    def concat_cache(self, cache):
        out, attn = {}, {}
        for l in range(self.nl):
            out[l] = torch.cat([b[0] for b in cache[l]], 0)
            attn[l] = torch.cat([b[1] for b in cache[l]], 0) if cache[l][0][1] is not None else None
        return out, attn

    @staticmethod
    def _z(x):
        x = x - x.mean()
        s = x.std()
        return x / s if s > 0 else x * 0

    def localize(self, clean_out, att_out, att_attn, region_tokens):
        """Score every (layer, head): CLS activation-diff + CLS->region attention mass."""
        tp = torch.tensor(region_tokens)
        diff = np.zeros((self.nl, self.nh))
        tatt = np.zeros((self.nl, self.nh))
        for l in range(self.nl):
            co, ao = clean_out[l][:, 0, :], att_out[l][:, 0, :]
            for h in range(self.nh):
                s, e = h * self.dh, (h + 1) * self.dh
                diff[l, h] = (torch.norm(co[:, s:e] - ao[:, s:e], dim=1) /
                              (torch.norm(co[:, s:e], dim=1) + 1e-9)).mean().item()
            if att_attn[l] is not None:
                tatt[l] = att_attn[l][:, :, tp].sum(-1).mean(0).numpy()
        score = (self._z(diff.flatten()) + self._z(tatt.flatten())).reshape(self.nl, self.nh)
        order = [(int(l), int(h)) for l, h in
                 [np.unravel_index(int(i), (self.nl, self.nh)) for i in np.argsort(-score.flatten())]]
        return diff, tatt, score, order

    def make_patch_hook(self, l, h, clean_out_l):
        """Causal verification: patch clean head output into a corrupted run."""
        s, e = h * self.dh, (h + 1) * self.dh
        state = {"i": 0}
        def hook(l_, module, args, output):
            if l_ != l:
                return output
            o = output[0] if isinstance(output, tuple) else output
            o = o.clone()
            b = o.shape[0]
            o[:, :, s:e] = clean_out_l[state["i"]:state["i"] + b, :, s:e]
            state["i"] += b
            return (o, output[1]) if isinstance(output, tuple) and len(output) > 1 else o
        return hook


class RegionAttentionMask:
    """Test-time fix: scale attention TO region patches by beta (0 = full mask), renormalize.

    mode='cls' masks only the CLS query row (best clean-accuracy preservation);
    mode='all' masks all query tokens -> region keys (strongest attack removal).
    """

    def __init__(self, auditor, region_tokens, beta=0.0, layers=None, heads=None, mode="cls"):
        self.aud = auditor
        self.tp = torch.tensor(sorted(region_tokens))
        self.beta = beta
        self.mode = mode
        self.layer_ids = layers if layers is not None else list(range(auditor.nl))
        self.heads = heads
        self._orig = {}

    def apply(self):
        aud = self.aud
        for l in self.layer_ids:
            attn = attn_module(aud.layers[l])
            self._orig[l] = attn.forward
            heads = self.heads.get(l) if self.heads else None
            tp, beta, nh, dh, mode = self.tp, self.beta, aud.nh, aud.dh, self.mode
            def custom(hidden_states, attention_mask=None, causal_attention_mask=None,
                       output_attentions=False, _attn=attn, _heads=heads, _tp=tp,
                       _beta=beta, _nh=nh, _dh=dh, _mode=mode, **kw):
                B, S, D = hidden_states.shape
                q = _attn.q_proj(hidden_states).view(B, S, _nh, _dh).transpose(1, 2)
                k = _attn.k_proj(hidden_states).view(B, S, _nh, _dh).transpose(1, 2)
                v = _attn.v_proj(hidden_states).view(B, S, _nh, _dh).transpose(1, 2)
                sc = q @ k.transpose(-1, -2) / math.sqrt(_dh)
                mask = attention_mask if attention_mask is not None else causal_attention_mask
                if mask is not None:
                    sc = sc + mask
                w = torch.softmax(sc, dim=-1)
                hs = _heads if _heads is not None else range(_nh)
                for h in hs:
                    if _mode == "cls":
                        w[:, h, 0, _tp] = w[:, h, 0, _tp] * _beta
                    else:
                        w[:, h, :, _tp] = w[:, h, :, _tp] * _beta
                w = w / w.sum(dim=-1, keepdim=True)
                o = (w @ v).transpose(1, 2).reshape(B, S, D)
                o = _attn.out_proj(o) if hasattr(_attn, "out_proj") else _attn.o_proj(o)
                return (o, w) if output_attentions else (o, None)
            attn.forward = custom
        return self

    def remove(self):
        for l, fn in self._orig.items():
            attn_module(self.aud.layers[l]).forward = fn
        self._orig.clear()
        return self


class PerImageRegionMask:
    """RegionAttentionMask with a different region per sample in the batch.

    region_tokens_list: list aligned with the dataset order; batches are
    consumed in order via an internal counter (like make_patch_hook).
    """
    def __init__(self, auditor, region_tokens_list, beta=0.0, mode="cls", layers=None):
        self.aud = auditor
        self.regions = [torch.tensor(sorted(r)) for r in region_tokens_list]
        self.beta = beta
        self.mode = mode
        self.layers = list(layers) if layers is not None else list(range(auditor.nl))
        self._orig = {}
        self._i = 0

    def apply(self):
        aud = self.aud
        for l in self.layers:
            attn = attn_module(aud.layers[l])
            self._orig[l] = attn.forward
            regions, beta, nh, dh, mode, self_ref, l_id = self.regions, self.beta, aud.nh, aud.dh, self.mode, self, l
            _last = max(self.layers)
            def custom(hidden_states, attention_mask=None, causal_attention_mask=None,
                       output_attentions=False, _attn=attn, _regions=regions, _beta=beta,
                       _nh=nh, _dh=dh, _mode=mode, _self=self_ref, _l=l_id, _last=_last, **kw):
                B, S, D = hidden_states.shape
                q = _attn.q_proj(hidden_states).view(B, S, _nh, _dh).transpose(1, 2)
                k = _attn.k_proj(hidden_states).view(B, S, _nh, _dh).transpose(1, 2)
                v = _attn.v_proj(hidden_states).view(B, S, _nh, _dh).transpose(1, 2)
                sc = q @ k.transpose(-1, -2) / math.sqrt(_dh)
                mask = attention_mask if attention_mask is not None else causal_attention_mask
                if mask is not None:
                    sc = sc + mask
                w = torch.softmax(sc, dim=-1)
                for b in range(B):
                    tp = _regions[_self._i + b].to(w.device).long()
                    for h in range(_nh):
                        if _mode == "cls":
                            w[b, h, 0, tp] = w[b, h, 0, tp] * _beta
                        else:
                            w[b, h, :, tp] = w[b, h, :, tp] * _beta
                if _l == _last:
                    _self._i += B
                w = w / w.sum(dim=-1, keepdim=True)
                o = (w @ v).transpose(1, 2).reshape(B, S, D)
                o = _attn.out_proj(o) if hasattr(_attn, "out_proj") else _attn.o_proj(o)
                return (o, w) if output_attentions else (o, None)
            attn.forward = custom
        return self

    def remove(self):
        for l, fn in self._orig.items():
            attn_module(self.aud.layers[l]).forward = fn
        self._orig.clear()
        return self

    def reset(self):
        self._i = 0


class HeadAblation:
    """Zero the CLS-token (or full) head output of given [(l, h), ...] heads."""

    def __init__(self, auditor, heads, cls_only=True):
        self.aud = auditor
        self.heads = heads
        self.cls_only = cls_only

    def hook(self, l, module, args, output):
        o = output[0] if isinstance(output, tuple) else output
        o = o.clone()
        for (lh, hh) in self.heads:
            if lh != l:
                continue
            s, e = hh * self.aud.dh, (hh + 1) * self.aud.dh
            if self.cls_only:
                o[:, 0, s:e] = 0.0
            else:
                o[:, :, s:e] = 0.0
        return (o, output[1]) if isinstance(output, tuple) and len(output) > 1 else o
