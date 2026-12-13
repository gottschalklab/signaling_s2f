"""Feature-wise Linear Modulation (FiLM) layer."""

import torch
import torch.nn as nn


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation.

    Projects stat_embed into gamma and beta vectors of size seq_dim, then
    applies: out = gamma * seq_embed + beta

    gamma weights are initialized to 1 and beta weights to 0, so training
    starts from an identity transformation.
    """

    def __init__(self, stat_embed_dim: int, seq_dim: int):
        super().__init__()
        self.gamma_proj = nn.Linear(stat_embed_dim, seq_dim)
        self.beta_proj = nn.Linear(stat_embed_dim, seq_dim)

        # Start from identity: gamma=1 (scale), beta=0 (shift)
        nn.init.ones_(self.gamma_proj.weight)
        nn.init.zeros_(self.gamma_proj.bias)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(self, seq_embed: torch.Tensor, stat_embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq_embed:  [B, seq_dim]
            stat_embed: [B, stat_embed_dim]
        Returns:
            modulated:  [B, seq_dim]
        """
        gamma = self.gamma_proj(stat_embed)  # [B, seq_dim]
        beta = self.beta_proj(stat_embed)    # [B, seq_dim]
        return gamma * seq_embed + beta      # [B, seq_dim]
