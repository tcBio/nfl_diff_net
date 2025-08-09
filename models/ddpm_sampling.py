"""DDPM sampling and training methods."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from models.ddpm_core import DDPM


class DDPMSampler:
    """Extended sampling and training methods for DDPM."""

    @staticmethod
    def sample(
        ddpm: DDPM,
        shape: Tuple[int, ...],
        conditions: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        guidance_scale: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Generate samples using DDPM.

        Args:
            ddpm: DDPM model instance
            shape: Shape of samples to generate
            conditions: Conditional features
            num_inference_steps: Number of inference steps (default: ddpm.timesteps)
            guidance_scale: Classifier-free guidance scale
            device: Device to run on

        Returns:
            Generated samples
        """
        if device is None:
            device = next(ddpm.parameters()).device

        if num_inference_steps is None:
            num_inference_steps = ddpm.timesteps

        batch_size = shape[0]

        # Start from pure noise
        x = torch.randn(shape, device=device)

        # Create timestep schedule
        timesteps = torch.linspace(
            ddpm.timesteps - 1, 0, num_inference_steps, dtype=torch.long, device=device
        )

        for i, t in enumerate(timesteps):
            t_batch = t.repeat(batch_size)

            if ddpm.use_classifier_free_guidance and guidance_scale != 1.0:
                # Classifier-free guidance
                # Run model twice: once with conditions, once without
                condition_mask_guided = torch.ones(batch_size, device=device)
                condition_mask_unguided = torch.zeros(batch_size, device=device)

                # Concatenate for batch processing
                x_input = torch.cat([x, x], dim=0)
                t_input = torch.cat([t_batch, t_batch], dim=0)
                conditions_input = torch.cat([conditions, conditions], dim=0)
                mask_input = torch.cat([condition_mask_guided, condition_mask_unguided], dim=0)

                # Get model predictions
                model_output = ddpm.model(x_input, t_input, conditions_input, mask_input)

                # Split predictions
                guided_output, unguided_output = model_output.chunk(2, dim=0)

                # Apply guidance
                model_output = unguided_output + guidance_scale * (guided_output - unguided_output)

                # Manually compute mean and variance with guided output
                if ddpm.prediction_type == "epsilon":
                    pred_x_start = ddpm.predict_start_from_noise(x, t_batch, model_output)
                else:  # v-parameterization
                    sqrt_alphas_cumprod_t = ddpm.sqrt_alphas_cumprod[t_batch][:, None, None]
                    sqrt_one_minus_alphas_cumprod_t = ddpm.sqrt_one_minus_alphas_cumprod[t_batch][
                        :, None, None
                    ]
                    pred_x_start = (
                        sqrt_alphas_cumprod_t * x - sqrt_one_minus_alphas_cumprod_t * model_output
                    )

                if ddpm.clip_denoised:
                    pred_x_start = torch.clamp(pred_x_start, -1.0, 1.0)

                mean, variance = ddpm.q_posterior_mean_variance(pred_x_start, x, t_batch)

                noise = torch.randn_like(x)
                nonzero_mask = (t_batch != 0).float()[:, None, None]
                x = mean + nonzero_mask * torch.sqrt(variance) * noise
            else:
                # Standard sampling without guidance
                x = ddpm.p_sample(x, t_batch, conditions)

        return x

    @staticmethod
    def training_loss(
        ddpm: DDPM,
        x_start: torch.Tensor,
        conditions: torch.Tensor,
        condition_mask: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute training loss.

        Args:
            ddpm: DDPM model instance
            x_start: Clean data
            conditions: Conditional features
            condition_mask: Optional mask for CFG training
            noise: Optional noise tensor

        Returns:
            Loss tensor
        """
        batch_size = x_start.shape[0]

        if noise is None:
            noise = torch.randn_like(x_start)

        # Sample random timesteps
        t = torch.randint(0, ddpm.timesteps, (batch_size,), device=x_start.device, dtype=torch.long)

        # Forward process
        x_t = ddpm.q_sample(x_start, t, noise)

        # Get model prediction
        model_output = ddpm.model(x_t, t, conditions, condition_mask)

        # Compute target based on prediction type
        if ddpm.prediction_type == "epsilon":
            target = noise
        elif ddpm.prediction_type == "v":
            sqrt_alphas_cumprod_t = ddpm.sqrt_alphas_cumprod[t][:, None, None]
            sqrt_one_minus_alphas_cumprod_t = ddpm.sqrt_one_minus_alphas_cumprod[t][:, None, None]
            target = sqrt_alphas_cumprod_t * noise - sqrt_one_minus_alphas_cumprod_t * x_start
        else:
            raise ValueError(f"Unknown prediction type: {ddpm.prediction_type}")

        # Compute loss
        if ddpm.loss_type == "mse":
            loss = F.mse_loss(model_output, target, reduction="mean")
        elif ddpm.loss_type == "l1":
            loss = F.l1_loss(model_output, target, reduction="mean")
        else:
            raise ValueError(f"Unknown loss type: {ddpm.loss_type}")

        return loss


# Add methods to DDPM class
def _add_sampling_methods():
    """Add sampling and training methods to DDPM class."""

    def sample(self, *args, **kwargs):
        return DDPMSampler.sample(self, *args, **kwargs)

    def training_loss(self, *args, **kwargs):
        return DDPMSampler.training_loss(self, *args, **kwargs)

    DDPM.sample = sample
    DDPM.training_loss = training_loss


# Apply the methods
_add_sampling_methods()
