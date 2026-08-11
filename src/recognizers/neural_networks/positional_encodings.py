"""
Positional encoding implementations for the FLaRe transformer recognizer.

Encodings implemented:
  - none        : NoPE — no positional information added anywhere
  - sinusoidal  : Vaswani et al. (2017) — added to input embeddings (rau default)
  - rope        : RoPE, Su et al. (2021) — rotates Q/K inside each attention head
  - alibi       : ALiBi, Press et al. (2021) — adds a head-specific linear bias to attn logits
  - txl         : Transformer-XL relative PE, Dai et al. (2019) — content/positional bias in attn

Design notes:
  - rau is a frozen installed package; we never modify it.
  - sinusoidal re-uses rau's SinusoidalPositionalEncodingCacher unchanged.
  - For none: we replace get_transformer_input_unidirectional with a variant that
    skips the SinusoidalPositionalEncodingLayer.
  - For rope/alibi/txl: we subclass torch.nn.TransformerEncoderLayer to intercept
    the self-attention computation, then wrap it in a custom
    UnidirectionalTransformerEncoderLayers subclass.
  - The causal mask is always preserved; alibi adds on top of it, rope/txl embed
    position into Q/K or attention scores internally.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F

from rau.unidirectional import SimpleLayerUnidirectional, DropoutUnidirectional
from rau.models.transformer.positional_encodings import SinusoidalPositionalEncodingCacher
from rau.models.transformer.input_layer import ScaledEmbeddingLayer
from rau.models.transformer.unidirectional_encoder import UnidirectionalTransformerEncoderLayers

VALID_POS_ENCODINGS = ('none', 'sinusoidal', 'rope', 'alibi', 'txl')


# ---------------------------------------------------------------------------
# Input-layer helpers
# ---------------------------------------------------------------------------

def get_transformer_input_nope(
    vocabulary_size: int,
    d_model: int,
    dropout: Optional[float],
    use_padding: bool,
    shared_embeddings=None,
):
    """Scaled embeddings with NO positional encoding added (NoPE)."""
    result = SimpleLayerUnidirectional(ScaledEmbeddingLayer(
        vocabulary_size=vocabulary_size,
        output_size=d_model,
        use_padding=use_padding,
        shared_embeddings=shared_embeddings,
    ))
    if dropout:
        result = result @ DropoutUnidirectional(dropout)
    return result


# ---------------------------------------------------------------------------
# RoPE — Rotary Position Embedding (Su et al., 2021)
# ---------------------------------------------------------------------------

def _rope_freqs(head_dim: int, seq_len: int, device: torch.device, base: int = 10000):
    """Precompute cos/sin tables for RoPE."""
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, theta)          # (seq_len, head_dim // 2)
    freqs = torch.cat([freqs, freqs], dim=-1)      # (seq_len, head_dim)
    return freqs.cos(), freqs.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs: [..., x1, x2] -> [..., -x2, x1]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor x of shape (batch, heads, seq, head_dim)."""
    cos = cos[None, None, :x.size(2), :]
    sin = sin[None, None, :x.size(2), :]
    return x * cos + _rotate_half(x) * sin


class RoPEAttention(torch.nn.Module):
    """Multi-head self-attention with RoPE applied to Q and K."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.batch_first = True

        self.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.k_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.v_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.out_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.in_proj_bias = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        **kwargs,
    ):
        B, T, C = query.shape
        
        def project_and_split(proj, x):
            return proj(x).view(B, x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

        q = project_and_split(self.q_proj, query)
        k = project_and_split(self.k_proj, key)
        v = project_and_split(self.v_proj, value)

        cos, sin = _rope_freqs(self.head_dim, T, query.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_scores = attn_scores + attn_mask[None, None, :, :]
            else:
                attn_scores = attn_scores + attn_mask.view(B, self.num_heads, T, T)

        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask[:, None, None, :], float('-inf')
            )

        attn_weights = F.softmax(attn_scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn_weights = F.dropout(attn_weights, p=self.dropout)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)

        if need_weights:
            return out, attn_weights.mean(dim=1)
        return out, None


class RoPETransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
    """TransformerEncoderLayer with RoPE self-attention."""

    def __init__(self, d_model: int, nhead: int, **kwargs):
        super().__init__(d_model=d_model, nhead=nhead, **kwargs)
        dropout = kwargs.get('dropout', 0.0)
        self.self_attn = RoPEAttention(d_model, nhead, dropout=dropout)


# ---------------------------------------------------------------------------
# ALiBi — Attention with Linear Biases (Press et al., 2021)
# ---------------------------------------------------------------------------

def _alibi_slopes(num_heads: int) -> torch.Tensor:
    """Compute the per-head ALiBi slope vector."""
    def _slopes_for_pow2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return torch.tensor([start * (start ** i) for i in range(n)])

    if math.log2(num_heads).is_integer():
        return _slopes_for_pow2(num_heads)

    nearest_pow2 = 2 ** math.floor(math.log2(num_heads))
    slopes_base = _slopes_for_pow2(nearest_pow2)
    extra = num_heads - nearest_pow2
    slopes_extra = _slopes_for_pow2(2 * nearest_pow2)[0::2][:extra]
    return torch.cat([slopes_base, slopes_extra])


class ALiBiTransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
    """TransformerEncoderLayer that adds ALiBi bias to attention logits."""

    def __init__(self, d_model: int, nhead: int, **kwargs):
        super().__init__(d_model=d_model, nhead=nhead, **kwargs)
        self.num_heads = nhead
        self.register_buffer(
            'alibi_slopes',
            _alibi_slopes(nhead),
            persistent=False
        )

    def build_alibi_causal_mask(self, seq_len: int, dtype: torch.dtype) -> torch.Tensor:
        device = self.alibi_slopes.device
        positions = torch.arange(seq_len, device=device)
        dist = positions.unsqueeze(1) - positions.unsqueeze(0)  # (T, T)

        causal = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)
        causal = causal.masked_fill(dist < 0, float('-inf'))

        # ALiBi bias: penalise each token by its distance from the query.
        # We use dist.abs() here, which is symmetric (equal penalty in both
        # directions).  That is safe in this causal context because future
        # positions are already set to -inf above and will never be attended
        # to; for any valid (past/present) position j ≤ i, dist[i,j] ≥ 0 so
        # abs() is a no-op.  In a bidirectional setting dist.abs() would
        # incorrectly penalise both directions equally — the ALiBi paper
        # (Press et al. 2022) uses the signed difference (i − j) for j ≤ i.
        alibi = -self.alibi_slopes[:, None, None] * dist.abs()[None, :, :]
        alibi = alibi.to(dtype)

        return causal[None, :, :] + alibi  # (H, T, T)


class ALiBiTransformerEncoderLayers(UnidirectionalTransformerEncoderLayers):
    """UnidirectionalTransformerEncoderLayers variant that uses ALiBi attention."""

    def __init__(self, num_layers, d_model, num_heads, feedforward_size, dropout,
                 use_final_layer_norm):
        torch.nn.Module.__init__(self)
        self._tags = set()
        self.layers = torch.nn.TransformerEncoder(
            encoder_layer=ALiBiTransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=feedforward_size,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=num_layers,
            norm=torch.nn.LayerNorm(d_model) if use_final_layer_norm else None,
            enable_nested_tensor=False,
        )
        self.d_model = d_model
        self._num_heads = num_heads

    def forward(self, input_sequence, is_padding_mask=None, initial_state=None,
                return_state=False, include_first=True):
        if initial_state is not None or return_state:
            raise NotImplementedError
        if include_first:
            raise ValueError('include_first must be False')

        seq_len = input_sequence.size(1)
        first_layer = self.layers.layers[0]
        combined_mask = first_layer.build_alibi_causal_mask(seq_len, input_sequence.dtype)
        
        B = input_sequence.size(0)
        H = self._num_heads
        expanded_mask = combined_mask.unsqueeze(0).expand(B, -1, -1, -1)
        expanded_mask = expanded_mask.reshape(B * H, seq_len, seq_len)

        return self.layers(
            src=input_sequence,
            mask=expanded_mask,
            src_key_padding_mask=is_padding_mask,
        )


class RoPETransformerEncoderLayers(UnidirectionalTransformerEncoderLayers):
    """UnidirectionalTransformerEncoderLayers variant with RoPE attention."""

    def __init__(self, num_layers, d_model, num_heads, feedforward_size, dropout,
                 use_final_layer_norm):
        torch.nn.Module.__init__(self)
        self._tags = set()
        self.layers = torch.nn.TransformerEncoder(
            encoder_layer=RoPETransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=feedforward_size,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=num_layers,
            norm=torch.nn.LayerNorm(d_model) if use_final_layer_norm else None,
            enable_nested_tensor=False,
        )
        self.d_model = d_model


# ---------------------------------------------------------------------------
# Transformer-XL relative positional encoding (Dai et al., 2019)
# ---------------------------------------------------------------------------

class TransformerXLAttention(torch.nn.Module):
    """Transformer-XL relative position attention without segment memory recurrence."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.scale = math.sqrt(self.head_dim)
        self.batch_first = True

        self.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.kE_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.v_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.kR_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.out_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.in_proj_bias = None

        self.u = torch.nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.v = torch.nn.Parameter(torch.zeros(num_heads, self.head_dim))

    @staticmethod
    def _sinusoidal_encoding(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
        """Sinusoidal positional encoding of shape (seq_len, d_model), as in Dai et al. (2019).

        Positions run 0 … seq_len-1 (ascending).  The learned kR_proj projection
        that consumes this encoding makes the ordering convention irrelevant in
        practice, but d_model — not head_dim — is the correct size to produce
        here so that kR_proj receives the expected input dimension.
        """
        position = torch.arange(seq_len, device=device).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device).float() *
            (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    @staticmethod
    def _rel_shift(x: torch.Tensor) -> torch.Tensor:
        """Shift the BD term so that BD[b,h,i,j] is the positional bias for
        query-position i attending to key-position j.

        This implements the standard Transformer-XL relative-shift trick
        (Dai et al. 2019, Appendix B) for the non-memory (square) case.

        The input x has shape (B, H, T, T) where x[b,h,i,j] is the raw
        dot-product of (q_i + v) with the positional encoding R_j *before*
        alignment.  After shifting, row i contains the biases for relative
        distances (i-0), (i-1), …, (i-(T-1)), i.e. the entry at column j
        becomes the bias for distance i-j.

        NOTE: This implementation is only correct for square (T×T) matrices
        (i.e. no segment memory / recurrence).  An assertion guards this.
        """
        B, H, q_len, k_len = x.shape
        assert q_len == k_len, (
            "_rel_shift is only valid for square attention matrices (q_len == k_len). "
            "For Transformer-XL with memory recurrence a more general shift is needed."
        )
        T = q_len
        # Pad a zero column on the left of the key dimension.
        # Shape: (B, H, T, T+1)
        x_padded = F.pad(x, (1, 0))
        # Re-interpret the last two dims as (T+1, T) so that slicing off the
        # first row of the new leading dimension achieves the cyclic shift.
        # Shape: (B, H, T+1, T)
        x_padded = x_padded.view(B, H, T + 1, T)
        # Drop the first row and restore shape (B, H, T, T).
        x = x_padded[:, :, 1:, :].view(B, H, T, T)
        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        **kwargs,
    ):
        B, T, C = query.shape
        H, D = self.num_heads, self.head_dim

        def split_heads(x):
            return x.view(B, x.size(1), H, D).transpose(1, 2)

        q = split_heads(self.q_proj(query))   # (B, H, T, D)
        kE = split_heads(self.kE_proj(key))   # (B, H, T, D)
        v = split_heads(self.v_proj(value))   # (B, H, T, D)

        # Generate positional keys directly relative to head structural dim
        R_raw = self._sinusoidal_encoding(T, self.d_model, query.device)
        kR = self.kR_proj(R_raw).view(T, H, D).permute(1, 0, 2)  # (H, T, D)

        u = self.u[None, :, None, :]   # (1, H, 1, D)
        v_ = self.v[None, :, None, :]  # (1, H, 1, D)

        AC = torch.matmul(q + u, kE.transpose(-2, -1))
        BD_raw = torch.matmul(q + v_, kR[None].transpose(-2, -1))  # (B, H, T, T)
        BD = self._rel_shift(BD_raw)

        attn_scores = (AC + BD) / self.scale

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_scores = attn_scores + attn_mask[None, None]
            else:
                attn_scores = attn_scores + attn_mask.view(B, H, T, T)

        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask[:, None, None, :], float('-inf')
            )

        attn_weights = F.softmax(attn_scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn_weights = F.dropout(attn_weights, p=self.dropout)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)

        if need_weights:
            return out, attn_weights.mean(dim=1)
        return out, None


class TransformerXLEncoderLayer(torch.nn.TransformerEncoderLayer):
    """TransformerEncoderLayer with Transformer-XL relative PE attention."""

    def __init__(self, d_model: int, nhead: int, **kwargs):
        super().__init__(d_model=d_model, nhead=nhead, **kwargs)
        dropout = kwargs.get('dropout', 0.0)
        self.self_attn = TransformerXLAttention(d_model, nhead, dropout=dropout)


class TransformerXLEncoderLayers(UnidirectionalTransformerEncoderLayers):
    """UnidirectionalTransformerEncoderLayers variant with Transformer-XL attention."""

    def __init__(self, num_layers, d_model, num_heads, feedforward_size, dropout,
                 use_final_layer_norm):
        torch.nn.Module.__init__(self)
        self._tags = set()
        self.layers = torch.nn.TransformerEncoder(
            encoder_layer=TransformerXLEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=feedforward_size,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=num_layers,
            norm=torch.nn.LayerNorm(d_model) if use_final_layer_norm else None,
            enable_nested_tensor=False,
        )
        self.d_model = d_model


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_encoder_layers(
    pos_enc: str,
    num_layers: int,
    d_model: int,
    num_heads: int,
    feedforward_size: int,
    dropout: float,
    use_final_layer_norm: bool = True,
) -> UnidirectionalTransformerEncoderLayers:
    """Return the appropriate encoder layers module for the given pos_enc."""
    kwargs = dict(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        feedforward_size=feedforward_size,
        dropout=dropout,
        use_final_layer_norm=use_final_layer_norm,
    )
    if pos_enc in ('none', 'sinusoidal'):
        return UnidirectionalTransformerEncoderLayers(**kwargs)
    elif pos_enc == 'rope':
        return RoPETransformerEncoderLayers(**kwargs)
    elif pos_enc == 'alibi':
        return ALiBiTransformerEncoderLayers(**kwargs)
    elif pos_enc == 'txl':
        return TransformerXLEncoderLayers(**kwargs)
    else:
        raise ValueError(f'Unknown positional encoding: {pos_enc!r}. '
                         f'Choose from {VALID_POS_ENCODINGS}.')
