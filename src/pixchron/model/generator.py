"""Compact Decoder-Only Transformer with untied head, Pointer-Generator Copy Head & KV-cache."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixchron.tokenizer.fsm import (
    PixchronFSM,
    StageGrammarConfig,
    build_batch_fsm_mask,
    build_batch_quad_features,
)
from pixchron.tokenizer.grammar import (
    DEFAULT_VOCAB,
    END_IMAGE_TOKEN,
    NUM_HEX_NIBBLES,
    PAD_TOKEN,
    PixchronVocab,
)


class ReferenceImageEncoder(Protocol):
    """Modular Stage 2+ hook encoding reference RGBA images into prefix embeddings."""

    def __call__(self, ref_images: torch.Tensor) -> torch.Tensor:
        """Encode (B, 4, H, W) uint8/float images into (B, N_vis, d_model) embeddings."""
        ...


@dataclass(frozen=True)
class PixchronModelConfig:
    """Architecture hyperparameters for the compact Pixchron generator."""

    vocab_size: int = DEFAULT_VOCAB.size
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 768
    max_seq_len: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False  # Untied output head prevents ±1 neighbor logit blur
    enable_copy_head: bool = True  # Pointer-Generator copy head over prompt tokens
    enable_quad_pos: bool = True  # 2D active-quadrant spatial conditioning (zero extra tokens)
    d_copy: int = 128

    @classmethod
    def tiny(cls, vocab_size: int = DEFAULT_VOCAB.size) -> PixchronModelConfig:
        """~2M params: ultra-fast Stage 0 debugging & unit tests."""
        return cls(
            vocab_size=vocab_size,
            d_model=192,
            n_layers=4,
            n_heads=6,
            n_kv_heads=2,
            d_ff=512,
            max_seq_len=512,
            d_copy=64,
        )

    @classmethod
    def small(cls, vocab_size: int = DEFAULT_VOCAB.size) -> PixchronModelConfig:
        """~25M params: rapid Stage 0–1 training on NVIDIA GB10."""
        return cls(
            vocab_size=vocab_size,
            d_model=512,
            n_layers=8,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1408,
            max_seq_len=1024,
            d_copy=128,
        )

    @classmethod
    def base(cls, vocab_size: int = DEFAULT_VOCAB.size) -> PixchronModelConfig:
        """~180M params: target in-game model (< 1 GB VRAM quantized)."""
        return cls(
            vocab_size=vocab_size,
            d_model=1024,
            n_layers=16,
            n_heads=16,
            n_kv_heads=4,
            d_ff=2816,
            max_seq_len=2048,
            d_copy=256,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _precompute_rope(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos[None, None, :, :].to(x.dtype)
    s = sin[None, None, :, :].to(x.dtype)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PixchronModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = kv_cache is None and attn_mask is None
        out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), new_cache


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: PixchronModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, new_cache = self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask, kv_cache=kv_cache)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


@dataclass
class RolloutBatch:
    """Output of batched FSM-constrained autoregressive generation."""

    full_ids: torch.Tensor  # (B, L_prompt + L_gen) int64
    prompt_len: int
    gen_ids: torch.Tensor  # (B, L_gen) int64
    gen_mask: torch.Tensor  # (B, L_gen) bool (True for emitted tokens including [END_IMAGE])
    old_logprobs: torch.Tensor  # (B, L_gen) float32
    fsm_masks: torch.Tensor  # (B, L_gen, V) bool
    key_padding_mask: torch.Tensor  # (B, L_prompt + L_gen) bool (True = real token, False = PAD)
    sequences: list[list[int]]  # Per-item visual token IDs (from [CANVAS] to [END_IMAGE])
    quad_feats: torch.Tensor | None = None  # (B, L_gen, 8) float32 2D quadrant spatial features


def _apply_inference_filters(
    probs: torch.Tensor,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> torch.Tensor:
    """Inference-only nucleus (`top_p`) and `min_p` filtering (never used in RL rollouts)."""
    filtered = probs
    if min_p > 0.0:
        max_p = filtered.max(dim=-1, keepdim=True).values
        keep = filtered >= (min_p * max_p)
        # Always retain argmax
        top1 = filtered.argmax(dim=-1, keepdim=True)
        keep.scatter_(-1, top1, True)
        filtered = torch.where(keep, filtered, torch.zeros_like(filtered))

    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(filtered, descending=True, dim=-1)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove_sorted = (cum_p - sorted_p) >= top_p
        remove_sorted[:, 0] = False  # Always retain top-1
        sorted_p = torch.where(remove_sorted, torch.zeros_like(sorted_p), sorted_p)
        filtered = torch.zeros_like(filtered).scatter_(-1, sorted_idx, sorted_p)

    denom = filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return filtered / denom


class PixchronGenerator(nn.Module):
    """Unified 1D causal generator with untied head, pointer-generator copy head & Stage 2 hook."""

    def __init__(
        self,
        config: PixchronModelConfig,
        ref_encoder: ReferenceImageEncoder | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.ref_encoder = ref_encoder

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        if config.enable_copy_head:
            self.copy_q = nn.Linear(config.d_model, config.d_copy, bias=False)
            self.copy_k = nn.Linear(config.d_model, config.d_copy, bias=False)
            self.copy_gate = nn.Linear(config.d_model, 1, bias=True)
            self.copy_scale = 1.0 / math.sqrt(config.d_copy)
        else:
            self.copy_q = None
            self.copy_k = None
            self.copy_gate = None
            self.copy_scale = 1.0

        if config.enable_quad_pos:
            self.quad_in_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(8, 128),
                nn.SiLU(),
                nn.Linear(128, config.d_model),
            )
            self.quad_pos_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(8, 128),
                nn.SiLU(),
                nn.Linear(128, config.d_model),
            )
        else:
            self.quad_in_mlp = None
            self.quad_pos_mlp = None

        cos, sin = _precompute_rope(
            config.d_model // config.n_heads,
            config.max_seq_len,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._init_ordinal_embeddings(DEFAULT_VOCAB)
        if self.copy_gate is not None:
            # Start copy gate slightly conservative (~0.27) so both copy & gen receive gradient
            nn.init.constant_(self.copy_gate.bias, -1.0)
        if self.quad_in_mlp is not None:
            # Zero-init final projection so Stage 0/1A checkpoints warm-start with identical logits
            nn.init.zeros_(self.quad_in_mlp[2].weight)
            nn.init.zeros_(self.quad_in_mlp[2].bias)
        if self.quad_pos_mlp is not None:
            # Zero-init final projection so Stage 0 checkpoints warm-start with identical logits
            nn.init.zeros_(self.quad_pos_mlp[2].weight)
            nn.init.zeros_(self.quad_pos_mlp[2].bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _make_ordinal_bank(self, count: int) -> torch.Tensor:
        d = self.config.d_model
        half = d // 2
        pos = torch.arange(count, dtype=torch.float32)[:, None] / max(1.0, float(count - 1))
        freqs = torch.logspace(math.log10(0.25), math.log10(32.0), steps=half) * math.pi
        angles = pos * freqs[None, :]
        enc = torch.zeros((count, d), dtype=torch.float32)
        enc[:, 0 : 2 * half : 2] = torch.sin(angles)
        enc[:, 1 : 2 * half : 2] = torch.cos(angles)
        enc = enc * (0.02 / enc.std().clamp(min=1e-6))
        return enc + torch.randn_like(enc) * 0.002

    def _init_ordinal_embeddings(self, vocab: PixchronVocab) -> None:
        """Initialize [V:0..256] and [H:0..F] input embeddings with smooth ordinal geometry.

        Because `lm_head` is untied by default (`tie_word_embeddings=False`), input representations
        understand numeric proximity while output projections remain free to separate adjacent
        numbers (e.g. 37 vs 38) sharply.
        """
        with torch.no_grad():
            n_vals = 257
            if vocab.val_offset + n_vals <= self.config.vocab_size:
                self.tok_emb.weight[vocab.val_offset : vocab.val_offset + n_vals].copy_(
                    self._make_ordinal_bank(n_vals)
                )
            if vocab.hex_offset + NUM_HEX_NIBBLES <= self.config.vocab_size:
                self.tok_emb.weight[vocab.hex_offset : vocab.hex_offset + NUM_HEX_NIBBLES].copy_(
                    self._make_ordinal_bank(NUM_HEX_NIBBLES)
                )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _build_causal_mask(
        self,
        q_len: int,
        k_len: int,
        key_padding_mask: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        if key_padding_mask is None and q_len == k_len:
            return None
        if q_len == k_len:
            causal = torch.ones((q_len, k_len), dtype=torch.bool, device=device).tril()
        else:
            past_len = k_len - q_len
            q_pos = torch.arange(past_len, k_len, device=device)[:, None]
            k_pos = torch.arange(k_len, device=device)[None, :]
            causal = k_pos <= q_pos

        if key_padding_mask is None:
            return causal[None, None, :, :]

        combined = causal[None, None, :, :] & key_padding_mask[:, None, None, :]
        any_valid = combined.any(dim=-1, keepdim=True)
        diag_fallback = torch.eye(q_len, k_len, dtype=torch.bool, device=device)[None, None, :, :]
        return torch.where(any_valid, combined, diag_fallback)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
        ref_images: torch.Tensor | None = None,
        in_quad_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run Transformer backbone and return `(final_norm_hidden, new_kv_caches)`."""
        x = self.tok_emb(input_ids)
        if self.quad_in_mlp is not None and in_quad_feats is not None:
            q_in = in_quad_feats.to(x.dtype)
            x = x + q_in[..., :1] * self.quad_in_mlp(q_in)
        if ref_images is not None:
            if self.ref_encoder is None:
                raise RuntimeError("ref_images passed but no ref_encoder is attached")
            if kv_caches is None:
                vis_emb = self.ref_encoder(ref_images)
                x = torch.cat([vis_emb, x], dim=1)

        seq_len = x.shape[1]
        needed_len = pos_offset + seq_len
        if needed_len > self.rope_cos.shape[0]:
            new_max = max(needed_len, self.rope_cos.shape[0] * 2)
            cos_ext, sin_ext = _precompute_rope(
                self.config.d_model // self.config.n_heads,
                new_max,
                theta=self.config.rope_theta,
            )
            self.rope_cos = cos_ext.to(x.device)
            self.rope_sin = sin_ext.to(x.device)
        cos = self.rope_cos[pos_offset : pos_offset + seq_len]
        sin = self.rope_sin[pos_offset : pos_offset + seq_len]

        k_len = (kv_caches[0][0].shape[2] if kv_caches is not None else 0) + seq_len
        attn_mask = self._build_causal_mask(seq_len, k_len, key_padding_mask, x.device)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, updated_cache = block(x, cos, sin, attn_mask=attn_mask, kv_cache=layer_cache)
            new_caches.append(updated_cache)

        return self.final_norm(x), new_caches

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
        ref_images: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run forward pass and return raw unmasked generator `(logits, new_kv_caches)`."""
        hidden, new_caches = self.forward_hidden(
            input_ids,
            key_padding_mask=key_padding_mask,
            kv_caches=kv_caches,
            pos_offset=pos_offset,
            ref_images=ref_images,
        )
        return self.lm_head(hidden), new_caches

    def compute_masked_log_probs(
        self,
        hidden: torch.Tensor,
        fsm_masks: torch.Tensor,
        *,
        prompt_copy_keys: torch.Tensor | None = None,
        prompt_ids: torch.Tensor | None = None,
        prompt_valid: torch.Tensor | None = None,
        quad_feats: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact FSM-masked log-probabilities (with Pointer-Generator & 2D quad pos)."""
        inv_temp = 1.0 / max(1e-5, float(temperature))
        bsz, t_steps, _ = hidden.shape
        vocab_size = fsm_masks.shape[-1]

        if self.quad_pos_mlp is not None and quad_feats is not None:
            hidden = hidden + self.quad_pos_mlp(quad_feats.to(hidden.dtype))

        gen_logits = self.lm_head(hidden).float() * inv_temp
        masked_gen = gen_logits.masked_fill(~fsm_masks, float("-inf"))
        log_p_gen = F.log_softmax(masked_gen, dim=-1)

        if (
            not self.config.enable_copy_head
            or self.copy_q is None
            or self.copy_gate is None
            or prompt_copy_keys is None
            or prompt_ids is None
            or prompt_valid is None
            or prompt_ids.shape[1] == 0
        ):
            zero_gate = torch.zeros((bsz, t_steps), dtype=torch.float32, device=hidden.device)
            return log_p_gen, zero_gate

        lp = prompt_ids.shape[1]
        q_copy = self.copy_q(hidden).float()  # (B, T, D_copy)
        k_copy = prompt_copy_keys.float()  # (B, L_p, D_copy)
        attn_scores = torch.matmul(q_copy, k_copy.transpose(-1, -2)) * (self.copy_scale * inv_temp)

        idx_exp = prompt_ids[:, None, :].expand(bsz, t_steps, lp)  # (B, T, L_p)
        tok_allowed = torch.gather(fsm_masks, 2, idx_exp)
        copy_eligible = prompt_valid[:, None, :] & tok_allowed  # (B, T, L_p)
        any_eligible = copy_eligible.any(dim=-1)  # (B, T)

        # Safe row fallback when no prompt token is allowed by the current FSM state
        fallback_mask = torch.zeros_like(copy_eligible)
        fallback_mask[:, :, 0] = True
        safe_eligible = torch.where(any_eligible.unsqueeze(-1), copy_eligible, fallback_mask)
        log_p_attn = F.log_softmax(
            attn_scores.masked_fill(~safe_eligible, float("-inf")),
            dim=-1,
        )

        # Exact log-space scatter-logsumexp across duplicate tokens in the prompt
        active_lp = torch.where(
            copy_eligible,
            log_p_attn,
            torch.full_like(log_p_attn, float("-inf")),
        )
        max_lp = torch.full(
            (bsz, t_steps, vocab_size),
            float("-inf"),
            dtype=torch.float32,
            device=hidden.device,
        )
        max_lp.scatter_reduce_(2, idx_exp, active_lp, reduce="amax", include_self=True)
        has_tok = torch.isfinite(max_lp)
        gathered_max = torch.gather(max_lp, 2, idx_exp)
        shifted_exp = torch.where(
            copy_eligible,
            (active_lp - gathered_max).exp(),
            torch.zeros_like(active_lp),
        )
        sum_exp = torch.zeros(
            (bsz, t_steps, vocab_size),
            dtype=torch.float32,
            device=hidden.device,
        )
        sum_exp.scatter_add_(2, idx_exp, shifted_exp)
        log_p_copy = torch.where(
            has_tok,
            max_lp + sum_exp.clamp(min=1e-30).log(),
            torch.full_like(max_lp, float("-inf")),
        )

        gate_logit = self.copy_gate(hidden).float().squeeze(-1)  # (B, T)
        log_g = F.logsigmoid(gate_logit).unsqueeze(-1)
        log_1mg = F.logsigmoid(-gate_logit).unsqueeze(-1)

        # Keep inputs to logaddexp strictly finite everywhere so backward never sees (-inf - -inf)
        gen_term_finite = torch.where(fsm_masks, log_1mg + log_p_gen, torch.zeros_like(log_p_gen))
        copy_term_finite = torch.where(
            has_tok & fsm_masks,
            log_g + log_p_copy,
            torch.zeros_like(log_p_copy),
        )
        both_branch = torch.logaddexp(gen_term_finite, copy_term_finite)
        mixed_finite = torch.where(has_tok & fsm_masks, both_branch, gen_term_finite)

        base_finite = torch.where(fsm_masks, log_p_gen, torch.zeros_like(log_p_gen))
        final_finite = torch.where(any_eligible.unsqueeze(-1), mixed_finite, base_finite)
        final_lp = final_finite.masked_fill(~fsm_masks, float("-inf"))
        gate_prob = torch.where(
            any_eligible,
            torch.sigmoid(gate_logit),
            torch.zeros_like(gate_logit),
        )
        return final_lp, gate_prob

    def evaluate_rollout(
        self,
        rollout: RolloutBatch,
        *,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parallel forward evaluation of a `RolloutBatch`.

        Returns:
            ``(token_log_probs, token_entropy, copy_gate_probs)``, each of shape ``(B, L_gen)``.
        """
        p_len = rollout.prompt_len
        gen_len = rollout.gen_ids.shape[1]
        in_quad_feats: torch.Tensor | None = None
        if self.quad_in_mlp is not None and rollout.quad_feats is not None and gen_len > 0:
            bsz = rollout.full_ids.shape[0]
            in_len = rollout.full_ids.shape[1] - 1
            in_quad_feats = torch.zeros(
                (bsz, in_len, rollout.quad_feats.shape[-1]),
                dtype=rollout.quad_feats.dtype,
                device=rollout.full_ids.device,
            )
            in_quad_feats[:, p_len - 1 : p_len - 1 + gen_len, :] = rollout.quad_feats

        hidden, _ = self.forward_hidden(
            rollout.full_ids[:, :-1],
            key_padding_mask=rollout.key_padding_mask[:, :-1],
            in_quad_feats=in_quad_feats,
        )
        gen_hidden = hidden[:, p_len - 1 : p_len - 1 + gen_len, :]

        prompt_copy_keys: torch.Tensor | None = None
        prompt_ids: torch.Tensor | None = None
        prompt_valid: torch.Tensor | None = None
        if self.config.enable_copy_head and self.copy_k is not None:
            prompt_copy_keys = self.copy_k(hidden[:, :p_len, :])
            prompt_ids = rollout.full_ids[:, :p_len]
            prompt_valid = rollout.key_padding_mask[:, :p_len]

        log_probs_all, gate_probs = self.compute_masked_log_probs(
            gen_hidden,
            rollout.fsm_masks,
            prompt_copy_keys=prompt_copy_keys,
            prompt_ids=prompt_ids,
            prompt_valid=prompt_valid,
            quad_feats=rollout.quad_feats,
            temperature=temperature,
        )

        safe_gen_ids = rollout.gen_ids.clamp(min=0)
        raw_token_lp = log_probs_all.gather(-1, safe_gen_ids.unsqueeze(-1)).squeeze(-1)
        # Zero out post-EOS padded positions (~gen_mask) so (ref_lp - new_lp) is never (-inf - -inf)
        token_log_probs = torch.where(
            rollout.gen_mask,
            raw_token_lp,
            torch.zeros_like(raw_token_lp),
        )

        probs = log_probs_all.exp()
        safe_lp = torch.where(rollout.fsm_masks, log_probs_all, torch.zeros_like(log_probs_all))
        token_entropy = -(probs * safe_lp).sum(dim=-1)
        return token_log_probs, token_entropy, gate_probs

    @torch.no_grad()
    def generate_with_fsm(
        self,
        prompt_token_lists: list[list[int]],
        stage_config: StageGrammarConfig,
        *,
        max_new_tokens: int = 68,
        temperature: float = 1.0,
        greedy: bool = False,
        top_p: float = 1.0,
        min_p: float = 0.0,
        seed: int | None = None,
        vocab: PixchronVocab = DEFAULT_VOCAB,
    ) -> RolloutBatch:
        """Sample a batch of FSM-constrained Pixchron programs with KV-caching on GPU.

        Note: `top_p` and `min_p` are strictly inference-time controls for in-game asset variety
        and must remain `(1.0, 0.0)` during on-policy RL rollouts.
        """
        device = next(self.parameters()).device
        bsz = len(prompt_token_lists)
        pad_id = vocab.tid(PAD_TOKEN)
        end_img_id = vocab.tid(END_IMAGE_TOKEN)
        is_greedy = greedy or temperature <= 0.0
        eff_temp = 1.0 if is_greedy else temperature

        rng: torch.Generator | None = None
        if seed is not None:
            rng = torch.Generator(device=device)
            rng.manual_seed(int(seed))

        prompt_len = max(len(p) for p in prompt_token_lists)
        prompt_ids = torch.full((bsz, prompt_len), pad_id, dtype=torch.long, device=device)
        prompt_valid = torch.zeros((bsz, prompt_len), dtype=torch.bool, device=device)
        for i, seq in enumerate(prompt_token_lists):
            pad_n = prompt_len - len(seq)
            prompt_ids[i, pad_n:] = torch.tensor(seq, dtype=torch.long, device=device)
            prompt_valid[i, pad_n:] = True

        # Prefill KV-cache on prompt tokens & cache pointer-generator keys once
        prompt_hidden, kv_caches = self.forward_hidden(
            prompt_ids,
            key_padding_mask=prompt_valid,
            pos_offset=0,
        )
        prompt_copy_keys = (
            self.copy_k(prompt_hidden)
            if (self.config.enable_copy_head and self.copy_k is not None)
            else None
        )
        next_hidden = prompt_hidden[:, -1:, :]  # (B, 1, D)

        fsms = [PixchronFSM(config=stage_config, vocab=vocab) for _ in range(bsz)]
        pin_buf = torch.zeros(
            (bsz, vocab.size),
            dtype=torch.bool,
            pin_memory=(device.type == "cuda"),
        )
        finished = [False] * bsz
        sequences: list[list[int]] = [[] for _ in range(bsz)]

        gen_ids_list: list[torch.Tensor] = []
        gen_mask_list: list[torch.Tensor] = []
        old_lp_list: list[torch.Tensor] = []
        fsm_mask_list: list[torch.Tensor] = []
        quad_feat_list: list[torch.Tensor] = []

        running_pad_mask = prompt_valid
        pos_offset = prompt_len
        step_quad_feats = build_batch_quad_features(fsms, device=device)

        for _ in range(max_new_tokens):
            if all(finished):
                break

            step_fsm_mask = build_batch_fsm_mask(fsms, device=device, pin_buffer=pin_buf)
            log_probs_3d, _ = self.compute_masked_log_probs(
                next_hidden,
                step_fsm_mask[:, None, :],
                prompt_copy_keys=prompt_copy_keys,
                prompt_ids=prompt_ids,
                prompt_valid=prompt_valid,
                quad_feats=step_quad_feats[:, None, :],
                temperature=eff_temp,
            )
            log_probs = log_probs_3d.squeeze(1)  # (B, V)

            if is_greedy:
                chosen = log_probs.argmax(dim=-1)
            else:
                probs = log_probs.exp()
                if top_p < 1.0 or min_p > 0.0:
                    probs = _apply_inference_filters(probs, top_p=top_p, min_p=min_p)
                chosen = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)

            chosen_lp = log_probs.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
            active_now = torch.tensor([not f for f in finished], dtype=torch.bool, device=device)
            chosen_masked = torch.where(active_now, chosen, torch.full_like(chosen, pad_id))

            gen_ids_list.append(chosen_masked)
            gen_mask_list.append(active_now)
            old_lp_list.append(torch.where(active_now, chosen_lp, torch.zeros_like(chosen_lp)))
            fsm_mask_list.append(step_fsm_mask)
            quad_feat_list.append(step_quad_feats)

            chosen_cpu = chosen.tolist()
            for i in range(bsz):
                if not finished[i]:
                    tok_id = chosen_cpu[i]
                    sequences[i].append(tok_id)
                    fsms[i].step(tok_id)
                    if fsms[i].is_done or tok_id == end_img_id:
                        finished[i] = True

            if all(finished):
                break

            step_quad_feats = build_batch_quad_features(fsms, device=device)
            running_pad_mask = torch.cat([running_pad_mask, active_now[:, None]], dim=1)
            step_in = chosen_masked[:, None]
            next_hidden, kv_caches = self.forward_hidden(
                step_in,
                key_padding_mask=running_pad_mask,
                kv_caches=kv_caches,
                pos_offset=pos_offset,
                in_quad_feats=step_quad_feats[:, None, :],
            )
            pos_offset += 1

        gen_ids = torch.stack(gen_ids_list, dim=1)
        gen_mask = torch.stack(gen_mask_list, dim=1)
        old_logprobs = torch.stack(old_lp_list, dim=1)
        fsm_masks = torch.stack(fsm_mask_list, dim=1)
        quad_feats = torch.stack(quad_feat_list, dim=1)

        full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
        full_valid = torch.cat([prompt_valid, gen_mask], dim=1)

        return RolloutBatch(
            full_ids=full_ids,
            prompt_len=prompt_len,
            gen_ids=gen_ids,
            gen_mask=gen_mask,
            old_logprobs=old_logprobs,
            fsm_masks=fsm_masks,
            key_padding_mask=full_valid,
            sequences=sequences,
            quad_feats=quad_feats,
        )
