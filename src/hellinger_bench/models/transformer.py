"""From-scratch encoder-only Transformer for gate sequences.

Mapped to ARENA "Transformer from Scratch" vocabulary:

- Each **token** is one gate in the circuit's topological order; the **vocabulary**
  (``d_vocab``) is the set of gate types (plus a PAD token).
- The **residual stream** is the ``[batch, seq, d_model]`` tensor that flows through
  the model. Every block *reads* from it and *writes* its output back by addition.
- We seed the residual stream with a **token embedding** (W_E) plus a **positional
  embedding** (W_pos), then apply a stack of encoder blocks (attention + MLP), and
  finally read out with pooling + an MLP head.
- This is an **encoder** (bidirectional / non-causal attention): unlike GPT there is
  no causal mask, so every token attends to every other token. We are doing
  regression (predict one Hellinger scalar), so the readout is a scalar, not
  **logits** over the vocabulary — there is no unembedding W_U.
-   Key architecture decisions: ncoder-only, bidirectional, gate-sequence + angle features → pooled Hellinger regressor. 
    Same attention block family as the paper; different architecture (no decoder), 
    objective, and quantum-circuit tokenization.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed (non-learned) positional embedding W_pos.

    Attention is permutation-invariant on its own, so — exactly as in ARENA — we must
    inject position information into the residual stream. ARENA usually uses a *learned*
    ``W_pos``; here we use the original sinusoidal table instead (no parameters, and it
    extrapolates to sequence lengths unseen in training). Each position gets a unique
    ``d_model``-dim vector: even channels are sines, odd channels cosines, with
    geometrically decreasing frequencies (``div_term``).
    """

    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        # pe: [max_len, d_model] — one positional vector per sequence position.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        # div_term sets each channel's frequency; wavelengths grow geometrically.
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # even channels
        pe[:, 1::2] = torch.cos(position * div_term)  # odd channels
        # persistent=False: it's derived, not a learned param, so keep it out of state_dict.
        # Leading unit axis broadcasts over the batch: [1, max_len, d_model].
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Add W_pos into the residual stream, truncated to this batch's seq length.
        # x: [batch, seq, d_model]  +  pe[:, :seq]: [1, seq, d_model]
        return x + self.pe[:, : x.size(1)]


class CircuitTransformer(nn.Module):
    """Small encoder-only Transformer trained from scratch (no pretrained weights)."""

    def __init__(
        self,
        n_gate_types: int,
        cont_dim: int = 9,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        max_len: int = 2048,
        pooling: str = "mean",
    ) -> None:
        """
        n_gate_types: vocabulary size d_vocab (number of distinct gate tokens).
        cont_dim:     width of the per-token continuous features (see cont_proj below).
        d_model:      residual-stream width (a.k.a. d_model / the embedding dim).
        nhead:        number of attention heads per block; d_head = d_model // nhead.
        num_layers:   n_layers — how many (attention + MLP) blocks are stacked.
        dim_feedforward: MLP hidden width d_mlp (defaults to 4*d_model, the usual ratio).
        """
        super().__init__()
        if pooling not in ("mean", "sum"):
            msg = f"pooling must be 'mean' or 'sum', got {pooling!r}"
            raise ValueError(msg)
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model  # d_mlp = 4 * d_model, the standard expansion
        self.d_model = d_model
        self.pooling = pooling

        # --- Embeddings: what we write into the residual stream at layer 0 ---
        # Token embedding W_E: gate-type id -> d_model vector. One extra row (index
        # n_gate_types) is the PAD token; padding_idx keeps its embedding at zero and
        # frozen so padded positions contribute nothing.
        self.gate_emb = nn.Embedding(n_gate_types + 1, d_model, padding_idx=n_gate_types)
        # Extra input embedding: each gate also carries continuous features (sin/cos of
        # rotation angles, arity, #controls, #params). We linearly project them to
        # d_model and *add* them to the token embedding — same residual-stream slot.
        self.cont_proj = nn.Linear(cont_dim, d_model)
        # Positional embedding W_pos (added on top inside forward()).
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=max_len)

        # --- One encoder block = multi-head self-attention + MLP ---
        # PyTorch fuses QKV internally: it computes Q, K, V projections, the attention
        # pattern softmax(Q Kᵀ / sqrt(d_head)) over `nhead` heads, aggregates V, then a
        # position-wise MLP (Linear -> GELU -> Linear). Each sublayer is wrapped in a
        # residual connection + LayerNorm (PyTorch default is *post*-norm:
        # x = LayerNorm(x + sublayer(x))). batch_first=True => [batch, seq, d_model].
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        # Stack num_layers identical blocks. enable_nested_tensor=False: avoids an
        # MPS crash when a padding mask is present.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )

        # --- Readout head: pooled residual stream -> single regression value ---
        # Not an unembedding (no logits over vocab); just an MLP mapping d_model -> 1.
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.pad_id = n_gate_types

    def forward(
        self,
        gate_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        gate_ids: [batch, seq] token ids (which gate at each position)
        cont_feats: [batch, seq, cont_dim] per-token continuous features
        key_padding_mask: [batch, seq], True where PAD (those keys are ignored by attention)
        returns: [batch, 1] predicted Hellinger distance
        """
        # Initialise the residual stream: token embedding + continuous-feature embedding.
        # x: [batch, seq, d_model]
        x = self.gate_emb(gate_ids) + self.cont_proj(cont_feats)
        # Add positional embedding W_pos so the stream carries "where" as well as "what".
        x = self.pos(x)
        # Run the attention+MLP blocks. Non-causal: every real token attends to every
        # other real token; PAD keys are masked out via key_padding_mask.
        # h is the final residual stream: [batch, seq, d_model].
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)

        # --- Pool the sequence axis: [batch, seq, d_model] -> [batch, d_model] ---
        # This collapses the per-token residual vectors into one circuit vector.
        # mean pooling normalizes away sequence (gate) count; sum preserves it — the
        # magnitude signal that dominates Hellinger under our noise model.
        if key_padding_mask is None:
            pooled = h.sum(dim=1) if self.pooling == "sum" else h.mean(dim=1)
        else:
            # Zero out PAD positions before reducing so they don't leak into the pool.
            mask = (~key_padding_mask).unsqueeze(-1).float()  # [batch, seq, 1], 1 on real tokens
            summed = (h * mask).sum(dim=1)  # [batch, d_model]
            if self.pooling == "sum":
                pooled = summed
            else:
                # Divide by the real-token count (clamped to avoid div-by-zero) for the mean.
                pooled = summed / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)
