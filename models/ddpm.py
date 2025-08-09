"""Denoising Diffusion Probabilistic Model (DDPM) for NFL forecasting.

This module provides the main DDPM interface by importing from refactored components.
"""

# Import refactored DDPM components
from models.beta_schedules import cosine_beta_schedule, linear_beta_schedule
from models.ddpm_core import DDPM
from models.ddpm_factory import create_ddpm

# Import sampling methods to ensure they're attached to DDPM class
from models.ddpm_sampling import _add_sampling_methods

# Ensure sampling methods are available
_add_sampling_methods()

# Export main components
__all__ = ["DDPM", "create_ddpm", "cosine_beta_schedule", "linear_beta_schedule"]
