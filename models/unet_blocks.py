"""UNet building blocks for 1D temporal diffusion model."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for timesteps."""

    def __init__(self, dim: int, max_period: int = 10000):
        """Initialize positional embedding.

        Args:
            dim: Embedding dimension
            max_period: Maximum period for sinusoidal encoding
        """
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            timesteps: Timestep tensor, shape (batch_size,)

        Returns:
            Positional embeddings, shape (batch_size, dim)
        """
        device = timesteps.device
        half_dim = self.dim // 2

        # Create frequency embeddings
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half_dim, device=device) / half_dim
        )

        # Apply to timesteps
        args = timesteps[:, None] * freqs[None, :]
        embeddings = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        # Handle odd dimensions
        if self.dim % 2 == 1:
            embeddings = torch.cat([embeddings, torch.zeros_like(embeddings[:, :1])], dim=-1)

        return embeddings


class TimestepEmbedding(nn.Module):
    """Timestep embedding layer with MLP."""

    def __init__(self, timestep_dim: int, embedding_dim: int, activation: str = "silu"):
        """Initialize timestep embedding.

        Args:
            timestep_dim: Input timestep dimension
            embedding_dim: Output embedding dimension
            activation: Activation function name
        """
        super().__init__()

        self.linear1 = nn.Linear(timestep_dim, embedding_dim)
        self.linear2 = nn.Linear(embedding_dim, embedding_dim)

        if activation == "silu":
            self.activation = nn.SiLU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, timestep_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            timestep_emb: Timestep embeddings

        Returns:
            Processed embeddings
        """
        x = self.linear1(timestep_emb)
        x = self.activation(x)
        x = self.linear2(x)
        return x


class ResidualBlock1D(nn.Module):
    """1D Residual block with group normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        timestep_emb_dim: int,
        groups: int = 8,
        activation: str = "silu",
        dropout: float = 0.0,
    ):
        """Initialize residual block.

        Args:
            in_channels: Input channels
            out_channels: Output channels
            timestep_emb_dim: Timestep embedding dimension
            groups: Number of groups for GroupNorm
            activation: Activation function
            dropout: Dropout rate
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # First convolution
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(min(groups, out_channels), out_channels)

        # Timestep embedding projection
        self.timestep_proj = nn.Linear(timestep_emb_dim, out_channels)

        # Second convolution
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_channels), out_channels)

        # Activation
        if activation == "silu":
            self.activation = nn.SiLU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Skip connection
        if in_channels != out_channels:
            self.skip_connection = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_connection = nn.Identity()

    def forward(self, x: torch.Tensor, timestep_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor, shape (batch_size, in_channels, sequence_length)
            timestep_emb: Timestep embeddings, shape (batch_size, timestep_emb_dim)

        Returns:
            Output tensor, shape (batch_size, out_channels, sequence_length)
        """
        skip = self.skip_connection(x)

        # First convolution block
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.activation(h)

        # Add timestep embedding
        timestep_proj = self.timestep_proj(timestep_emb)
        h = h + timestep_proj[:, :, None]  # Broadcast over sequence dimension

        # Second convolution block
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.dropout(h)
        h = self.activation(h)

        return h + skip


class AttentionBlock1D(nn.Module):
    """1D Self-attention block."""

    def __init__(self, channels: int, num_heads: int = 8, groups: int = 8):
        """Initialize attention block.

        Args:
            channels: Number of channels
            num_heads: Number of attention heads
            groups: Number of groups for GroupNorm
        """
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor, shape (batch_size, channels, sequence_length)

        Returns:
            Output tensor, shape (batch_size, channels, sequence_length)
        """
        batch_size, channels, seq_len = x.shape
        skip = x

        # Normalize
        x = self.norm(x)

        # Compute Q, K, V
        qkv = self.qkv(x)  # (batch_size, channels * 3, seq_len)
        qkv = qkv.reshape(batch_size, 3, self.num_heads, self.head_dim, seq_len)
        q, k, v = qkv.unbind(1)  # Each: (batch_size, num_heads, head_dim, seq_len)

        # Transpose for attention computation
        q = q.transpose(-2, -1)  # (batch_size, num_heads, seq_len, head_dim)
        k = k.transpose(-2, -1)  # (batch_size, num_heads, seq_len, head_dim)
        v = v.transpose(-2, -1)  # (batch_size, num_heads, seq_len, head_dim)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = F.softmax(attn_weights, dim=-1)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)  # (batch_size, num_heads, seq_len, head_dim)

        # Reshape and project
        attn_output = attn_output.transpose(-2, -1)  # (batch_size, num_heads, head_dim, seq_len)
        attn_output = attn_output.reshape(batch_size, channels, seq_len)

        # Final projection
        out = self.proj_out(attn_output)

        return out + skip


class DownsampleBlock1D(nn.Module):
    """1D Downsampling block."""

    def __init__(self, channels: int, use_conv: bool = True):
        """Initialize downsample block.

        Args:
            channels: Number of channels
            use_conv: Whether to use convolution for downsampling
        """
        super().__init__()

        if use_conv:
            self.downsample = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)
        else:
            self.downsample = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor

        Returns:
            Downsampled tensor
        """
        return self.downsample(x)


class UpsampleBlock1D(nn.Module):
    """1D Upsampling block."""

    def __init__(self, channels: int, use_conv: bool = True):
        """Initialize upsample block.

        Args:
            channels: Number of channels
            use_conv: Whether to use convolution for upsampling
        """
        super().__init__()

        self.use_conv = use_conv
        if use_conv:
            self.upsample_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor

        Returns:
            Upsampled tensor
        """
        # Upsample by factor of 2
        x = F.interpolate(x, scale_factor=2, mode="nearest")

        if self.use_conv:
            x = self.upsample_conv(x)

        return x


class ConditionalEmbedding(nn.Module):
    """Embedding layer for conditional features."""

    def __init__(self, condition_dim: int, embedding_dim: int, dropout: float = 0.1):
        """Initialize conditional embedding.

        Args:
            condition_dim: Input condition dimension
            embedding_dim: Output embedding dimension
            dropout: Dropout rate for classifier-free guidance
        """
        super().__init__()

        self.embedding = nn.Linear(condition_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(
        self, conditions: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            conditions: Conditional features, shape (batch_size, seq_len, condition_dim)
            mask: Optional mask for classifier-free guidance

        Returns:
            Embedded conditions, shape (batch_size, seq_len, embedding_dim)
        """
        x = self.embedding(conditions)
        x = self.norm(x)

        # Apply dropout mask for classifier-free guidance
        if mask is not None:
            # Reshape mask for proper broadcasting: (batch_size,) -> (batch_size, 1, 1)
            mask_reshaped = mask.view(-1, 1, 1)
            x = x * mask_reshaped
        else:
            x = self.dropout(x)

        return x
