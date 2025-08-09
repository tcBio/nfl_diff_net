"""1D UNet architecture for NFL team season diffusion model."""

from typing import List, Optional

import torch
import torch.nn as nn

from models.unet_blocks import (
    AttentionBlock1D,
    ConditionalEmbedding,
    DownsampleBlock1D,
    ResidualBlock1D,
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    UpsampleBlock1D,
)


class UNet1D(nn.Module):
    """1D UNet for temporal diffusion modeling of NFL team statistics."""

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        hidden_dims: List[int] = [128, 256, 512, 256],
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [2, 4],
        dropout: float = 0.1,
        num_heads: int = 8,
        activation: str = "silu",
        use_classifier_free_guidance: bool = True,
        cfg_dropout: float = 0.1,
    ):
        """Initialize 1D UNet.

        Args:
            input_dim: Input feature dimension
            condition_dim: Conditional feature dimension
            hidden_dims: Hidden dimensions for each scale
            num_res_blocks: Number of residual blocks per scale
            attention_resolutions: Resolutions where to apply attention
            dropout: Dropout rate
            num_heads: Number of attention heads
            activation: Activation function
            use_classifier_free_guidance: Whether to support CFG
            cfg_dropout: Dropout rate for CFG
        """
        super().__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dims = hidden_dims
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.use_classifier_free_guidance = use_classifier_free_guidance

        # Timestep embedding
        timestep_dim = hidden_dims[0]
        self.timestep_embedding = SinusoidalPositionalEmbedding(timestep_dim)
        self.timestep_mlp = TimestepEmbedding(timestep_dim, timestep_dim * 4, activation)

        # Conditional embedding
        self.condition_embedding = ConditionalEmbedding(condition_dim, hidden_dims[0], cfg_dropout)

        # Input projection
        self.input_proj = nn.Conv1d(input_dim, hidden_dims[0], kernel_size=3, padding=1)

        # Condition projection (from sequence to channels)
        self.condition_proj = nn.Conv1d(hidden_dims[0], hidden_dims[0], kernel_size=1)

        # Encoder (downsampling path)
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downsample = nn.ModuleList()

        in_channels = hidden_dims[0]
        for i, out_channels in enumerate(hidden_dims):
            # Residual blocks
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(
                    ResidualBlock1D(
                        in_channels,
                        out_channels,
                        timestep_dim * 4,
                        activation=activation,
                        dropout=dropout,
                    )
                )
                in_channels = out_channels

            # Attention block if specified
            if i in attention_resolutions:
                blocks.append(AttentionBlock1D(out_channels, num_heads))

            self.encoder_blocks.append(blocks)

            # Downsampling (except for last layer)
            if i < len(hidden_dims) - 1:
                self.encoder_downsample.append(DownsampleBlock1D(out_channels))
            else:
                self.encoder_downsample.append(nn.Identity())

        # Middle block
        mid_channels = hidden_dims[-1]
        self.middle_block = nn.ModuleList(
            [
                ResidualBlock1D(
                    mid_channels,
                    mid_channels,
                    timestep_dim * 4,
                    activation=activation,
                    dropout=dropout,
                ),
                AttentionBlock1D(mid_channels, num_heads),
                ResidualBlock1D(
                    mid_channels,
                    mid_channels,
                    timestep_dim * 4,
                    activation=activation,
                    dropout=dropout,
                ),
            ]
        )

        # Decoder (upsampling path)
        self.decoder_blocks = nn.ModuleList()
        self.decoder_upsample = nn.ModuleList()

        # Reverse hidden dims for decoder
        decoder_dims = list(reversed(hidden_dims))

        for i, out_channels in enumerate(decoder_dims):
            # Upsampling (except for first layer)
            if i > 0:
                self.decoder_upsample.append(UpsampleBlock1D(decoder_dims[i - 1]))
            else:
                self.decoder_upsample.append(nn.Identity())

            # Skip connection channels
            skip_channels = hidden_dims[len(hidden_dims) - 1 - i]
            in_channels = (
                mid_channels + skip_channels if i == 0 else decoder_dims[i - 1] + skip_channels
            )

            # Residual blocks
            blocks = nn.ModuleList()
            for j in range(num_res_blocks + 1):  # +1 for skip connection processing
                block_in_channels = in_channels if j == 0 else out_channels
                blocks.append(
                    ResidualBlock1D(
                        block_in_channels,
                        out_channels,
                        timestep_dim * 4,
                        activation=activation,
                        dropout=dropout,
                    )
                )

            # Attention block if specified
            decoder_attention_idx = len(hidden_dims) - 1 - i
            if decoder_attention_idx in attention_resolutions:
                blocks.append(AttentionBlock1D(out_channels, num_heads))

            self.decoder_blocks.append(blocks)
            mid_channels = out_channels

        # Output projection
        self.output_norm = nn.GroupNorm(min(8, hidden_dims[0]), hidden_dims[0])
        self.output_proj = nn.Conv1d(hidden_dims[0], input_dim, kernel_size=3, padding=1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Zero out output projection for stable training
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        conditions: torch.Tensor,
        condition_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor, shape (batch_size, input_dim, sequence_length)
            timesteps: Timestep tensor, shape (batch_size,)
            conditions: Conditional features, shape (batch_size, sequence_length, condition_dim)
            condition_mask: Optional mask for CFG, shape (batch_size,)

        Returns:
            Output tensor, shape (batch_size, input_dim, sequence_length)
        """
        batch_size, _, seq_len = x.shape

        # Timestep embedding
        timestep_emb = self.timestep_embedding(timesteps)
        timestep_emb = self.timestep_mlp(timestep_emb)

        # Conditional embedding
        # conditions: (batch_size, seq_len, condition_dim)
        if self.use_classifier_free_guidance and condition_mask is not None:
            # Apply mask for classifier-free guidance
            cond_emb = self.condition_embedding(conditions, condition_mask)
        else:
            cond_emb = self.condition_embedding(conditions)

        # Project conditions to channel space and transpose
        # cond_emb: (batch_size, seq_len, hidden_dim) -> (batch_size, hidden_dim, seq_len)
        cond_emb = cond_emb.transpose(1, 2)
        cond_emb = self.condition_proj(cond_emb)

        # Input projection
        h = self.input_proj(x)

        # Add conditional information
        h = h + cond_emb

        # Store skip connections
        skip_connections = []

        # Encoder
        for i, (blocks, downsample) in enumerate(zip(self.encoder_blocks, self.encoder_downsample)):
            for block in blocks:
                if isinstance(block, ResidualBlock1D):
                    h = block(h, timestep_emb)
                else:  # AttentionBlock1D
                    h = block(h)

            skip_connections.append(h)
            h = downsample(h)

        # Middle block
        for block in self.middle_block:
            if isinstance(block, ResidualBlock1D):
                h = block(h, timestep_emb)
            else:  # AttentionBlock1D
                h = block(h)

        # Decoder
        for i, (blocks, upsample) in enumerate(zip(self.decoder_blocks, self.decoder_upsample)):
            h = upsample(h)

            # Skip connection
            skip = skip_connections.pop()
            # Ensure skip connection has the right size
            if h.shape[2] != skip.shape[2]:  # sequence length mismatch
                # Interpolate skip to match h's sequence length
                skip = torch.nn.functional.interpolate(skip, size=h.shape[2], mode="nearest")
            h = torch.cat([h, skip], dim=1)

            for block in blocks:
                if isinstance(block, ResidualBlock1D):
                    h = block(h, timestep_emb)
                else:  # AttentionBlock1D
                    h = block(h)

        # Output projection
        h = self.output_norm(h)
        h = nn.SiLU()(h)
        h = self.output_proj(h)

        # Ensure output sequence length matches input
        if h.shape[2] != x.shape[2]:
            h = torch.nn.functional.interpolate(
                h, size=x.shape[2], mode="linear", align_corners=False
            )

        return h

    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_num_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_unet_1d(
    input_dim: int, condition_dim: int, hidden_dims: Optional[List[int]] = None, **kwargs
) -> UNet1D:
    """Factory function to create 1D UNet.

    Args:
        input_dim: Input feature dimension
        condition_dim: Conditional feature dimension
        hidden_dims: Hidden dimensions (default: [128, 256, 512, 256])
        **kwargs: Additional arguments for UNet1D

    Returns:
        UNet1D model
    """
    if hidden_dims is None:
        hidden_dims = [128, 256, 512, 256]

    return UNet1D(
        input_dim=input_dim, condition_dim=condition_dim, hidden_dims=hidden_dims, **kwargs
    )
