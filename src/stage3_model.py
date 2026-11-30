"""Reduced last-query attention model for binary target detection."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SimplifiedLastQueryAttentionClassifier(nn.Module):
    """Minimal trainable model matching the simplified attention setup."""

    def __init__(
        self,
        *,
        d_head: int,
        alpha_mode: str,
        alpha_log_scale_init: float,
        target_token_count: int = 1,
        non_target_token_count: int = 1,
    ) -> None:
        super().__init__()
        if d_head < 1:
            raise ValueError("d_head must be positive.")
        if alpha_mode not in {"constant", "log", "learned_log"}:
            raise ValueError(f"Unsupported alpha_mode: {alpha_mode}")
        if target_token_count < 1:
            raise ValueError("target_token_count must be at least 1.")
        if non_target_token_count < 1:
            raise ValueError("non_target_token_count must be at least 1.")

        self.d_head = d_head
        self.alpha_mode = alpha_mode
        self.target_token_count = target_token_count
        self.non_target_token_count = non_target_token_count
        self.score_vocab_size = target_token_count + non_target_token_count
        self.query_projection = nn.Linear(self.score_vocab_size, d_head, bias=False)
        self.key_projection = nn.Linear(self.score_vocab_size, d_head, bias=False)
        self.classifier = nn.Linear(2, 1)
        self.alpha_log_scale_unconstrained = nn.Parameter(
            torch.tensor(float(alpha_log_scale_init))
        )

    def project_tokens(self, tokens: torch.Tensor, projection: nn.Linear) -> torch.Tensor:
        """Apply a no-bias one-hot linear projection using an embedding lookup."""

        return F.embedding(tokens, projection.weight.transpose(0, 1))

    def token_value_output(
        self,
        tokens: torch.Tensor,
        attention_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Map all non-target token values to [0, 1] and target values to [1, 0]."""

        target_mass = attention_weights.masked_fill(
            tokens.ge(self.target_token_count),
            0.0,
        ).sum(dim=1)
        return torch.stack([target_mass, 1.0 - target_mass], dim=1)

    def key_vectors_for_token_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return key vectors for token ids without constructing sequence one-hots."""

        return self.project_tokens(token_ids, self.key_projection)

    def alpha_for_length(self, length: int, device: torch.device) -> torch.Tensor:
        """Return the inverse-temperature scale for a sequence length."""

        if length < 2:
            raise ValueError("length must be at least 2.")

        if self.alpha_mode == "constant":
            return torch.ones((), device=device)
        if self.alpha_mode == "log":
            return torch.tensor(math.log(length), device=device, dtype=torch.float32)

        coefficient = F.softplus(self.alpha_log_scale_unconstrained)
        return 1.0 + coefficient * math.log1p(length)

    def learned_alpha_coefficient(self) -> float:
        """Return the learned log-length coefficient when applicable."""

        if self.alpha_mode != "learned_log":
            return float("nan")
        return F.softplus(self.alpha_log_scale_unconstrained.detach()).item()

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run last-query attention and optional mechanism tracing."""

        length = tokens.shape[1]
        keys = self.project_tokens(tokens, self.key_projection)
        last_query = self.project_tokens(tokens[:, -1], self.query_projection)
        raw_scores = torch.einsum("bd,bld->bl", last_query, keys) / math.sqrt(self.d_head)
        alpha = self.alpha_for_length(length, tokens.device)
        corrected_scores = alpha * raw_scores
        attention_weights = torch.softmax(corrected_scores, dim=-1)
        attention_output = self.token_value_output(tokens, attention_weights)
        logits = self.classifier(attention_output).squeeze(-1)

        if not return_details:
            return logits

        details = {
            "raw_scores": raw_scores,
            "corrected_scores": corrected_scores,
            "attention_weights": attention_weights,
            "attention_output": attention_output,
            "last_query": last_query,
            "alpha": alpha.expand(tokens.shape[0]),
        }
        return logits, details
