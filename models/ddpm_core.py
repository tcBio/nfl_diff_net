"""Core DDPM implementation for NFL forecasting."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.beta_schedules import get_beta_schedule
from models.unet_1d import UNet1D


class DDPM(nn.Module):
    """Denoising Diffusion Probabilistic Model."""

    def __init__(
        self,
        model: UNet1D,
        timesteps: int = 1000,
        beta_schedule: str = "cosine",
        prediction_type: str = "epsilon",
        loss_type: str = "mse",
        clip_denoised: bool = True,
        use_classifier_free_guidance: bool = True,
        cfg_scale: float = 1.0,
    ):
        """Initialize DDPM.

        Args:
            model: UNet model for denoising
            timesteps: Number of diffusion timesteps
            beta_schedule: Beta schedule type ("cosine" or "linear")
            prediction_type: What the model predicts ("epsilon" or "v")
            loss_type: Loss function type ("mse" or "l1")
            clip_denoised: Whether to clip denoised samples
            use_classifier_free_guidance: Whether to use CFG
            cfg_scale: Classifier-free guidance scale
        """
        super().__init__()

        self.model = model
        self.timesteps = timesteps
        self.prediction_type = prediction_type
        self.loss_type = loss_type
        self.clip_denoised = clip_denoised
        self.use_classifier_free_guidance = use_classifier_free_guidance
        self.cfg_scale = cfg_scale

        # Create beta schedule
        betas = get_beta_schedule(beta_schedule, timesteps)

        # Register buffers for diffusion parameters
        self.register_buffer("betas", betas)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

        # Log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer(
            "posterior_log_variance_clipped", torch.log(torch.clamp(posterior_variance, min=1e-20))
        )
        self.register_buffer(
            "posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Sample from q(x_t | x_0) - forward diffusion process.

        Args:
            x_start: Clean data, shape (batch_size, channels, sequence_length)
            t: Timesteps, shape (batch_size,)
            noise: Optional noise tensor

        Returns:
            Noisy samples at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        # Handle tensor dimensions dynamically based on input shape
        if len(x_start.shape) == 3:  # (batch, channels, seq_len)
            sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None]
            sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        else:  # Handle other dimensions
            sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(
                -1, *([1] * (len(x_start.shape) - 1))
            )
            sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(
                -1, *([1] * (len(x_start.shape) - 1))
            )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def predict_start_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Predict x_0 from x_t and predicted noise.

        Args:
            x_t: Noisy samples at timestep t
            t: Timesteps
            noise: Predicted noise

        Returns:
            Predicted x_0
        """
        # Handle tensor dimensions dynamically based on input shape
        if len(x_t.shape) == 3:  # (batch, channels, seq_len)
            sqrt_recip_alphas_cumprod_t = self.sqrt_recip_alphas_cumprod[t][:, None, None]
            sqrt_recipm1_alphas_cumprod_t = self.sqrt_recipm1_alphas_cumprod[t][:, None, None]
        else:  # Handle other dimensions
            sqrt_recip_alphas_cumprod_t = self.sqrt_recip_alphas_cumprod[t].view(
                -1, *([1] * (len(x_t.shape) - 1))
            )
            sqrt_recipm1_alphas_cumprod_t = self.sqrt_recipm1_alphas_cumprod[t].view(
                -1, *([1] * (len(x_t.shape) - 1))
            )

        return sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise

    def q_posterior_mean_variance(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and variance of posterior q(x_{t-1} | x_t, x_0).

        Args:
            x_start: Clean data
            x_t: Noisy data at timestep t
            t: Timesteps

        Returns:
            Tuple of (posterior_mean, posterior_variance)
        """
        # Handle tensor dimensions dynamically
        if len(x_t.shape) == 3:  # (batch, channels, seq_len)
            posterior_mean_coef1_t = self.posterior_mean_coef1[t][:, None, None]
            posterior_mean_coef2_t = self.posterior_mean_coef2[t][:, None, None]
            posterior_variance_t = self.posterior_variance[t][:, None, None]
        else:
            posterior_mean_coef1_t = self.posterior_mean_coef1[t].view(
                -1, *([1] * (len(x_t.shape) - 1))
            )
            posterior_mean_coef2_t = self.posterior_mean_coef2[t].view(
                -1, *([1] * (len(x_t.shape) - 1))
            )
            posterior_variance_t = self.posterior_variance[t].view(
                -1, *([1] * (len(x_t.shape) - 1))
            )

        posterior_mean = posterior_mean_coef1_t * x_start + posterior_mean_coef2_t * x_t

        return posterior_mean, posterior_variance_t

    def p_mean_variance(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        conditions: torch.Tensor,
        condition_mask: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and variance for reverse process p(x_{t-1} | x_t).

        Args:
            x_t: Noisy samples at timestep t
            t: Timesteps
            conditions: Conditional features
            condition_mask: Optional mask for CFG
            clip_denoised: Whether to clip denoised samples

        Returns:
            Tuple of (mean, variance)
        """
        # Get model prediction
        model_output = self.model(x_t, t, conditions, condition_mask)

        # Predict x_0
        if self.prediction_type == "epsilon":
            pred_x_start = self.predict_start_from_noise(x_t, t, model_output)
        elif self.prediction_type == "v":
            sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None]
            sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
            pred_x_start = (
                sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * model_output
            )
        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")

        if clip_denoised:
            pred_x_start = torch.clamp(pred_x_start, -1.0, 1.0)

        # Compute posterior mean and variance
        mean, variance = self.q_posterior_mean_variance(pred_x_start, x_t, t)

        return mean, variance

    def p_sample(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        conditions: torch.Tensor,
        condition_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample from reverse process p(x_{t-1} | x_t).

        Args:
            x_t: Noisy samples at timestep t
            t: Timesteps
            conditions: Conditional features
            condition_mask: Optional mask for CFG

        Returns:
            Samples at timestep t-1
        """
        mean, variance = self.p_mean_variance(
            x_t, t, conditions, condition_mask, self.clip_denoised
        )

        noise = torch.randn_like(x_t)
        # No noise when t == 0
        nonzero_mask = (t != 0).float()[:, None, None]

        return mean + nonzero_mask * torch.sqrt(variance) * noise
