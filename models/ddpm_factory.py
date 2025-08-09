"""Factory function for creating DDPM models."""

from models.ddpm_core import DDPM
from models.ddpm_sampling import _add_sampling_methods


def create_ddpm(input_dim: int, condition_dim: int, timesteps: int = 1000, **kwargs) -> DDPM:
    """Factory function to create DDPM model.

    Args:
        input_dim: Input feature dimension
        condition_dim: Conditional feature dimension
        timesteps: Number of diffusion timesteps
        **kwargs: Additional arguments

    Returns:
        DDPM model
    """
    from models.unet_1d import create_unet_1d

    # Separate UNet kwargs from DDPM kwargs
    unet_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in [
            "hidden_dims",
            "num_res_blocks",
            "attention_resolutions",
            "dropout",
            "num_heads",
            "activation",
            "use_classifier_free_guidance",
            "cfg_dropout",
        ]
    }

    ddpm_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in [
            "beta_schedule",
            "prediction_type",
            "loss_type",
            "clip_denoised",
            "use_classifier_free_guidance",
            "cfg_scale",
        ]
    }

    # Create UNet model
    unet = create_unet_1d(input_dim, condition_dim, **unet_kwargs)

    # Create DDPM with UNet
    ddpm = DDPM(unet, timesteps=timesteps, **ddpm_kwargs)

    # Ensure sampling methods are attached
    _add_sampling_methods()

    return ddpm
