"""Base configuration for NFL Diffusion Forecasting project."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""

    # Data sources
    seasons: List[int] = None  # Will default to range(2010, 2024)
    data_dir: Path = Path("data")
    cache_dir: Path = Path("data/cache")

    # Feature engineering
    window_size: int = 18  # NFL regular season weeks
    normalize_features: bool = True
    normalization_method: str = "zscore"  # "zscore" or "minmax"

    # Train/val/test splits
    train_seasons: Optional[List[int]] = None
    val_seasons: Optional[List[int]] = None
    test_seasons: Optional[List[int]] = None

    def __post_init__(self):
        """Set default values after initialization."""
        if self.seasons is None:
            self.seasons = list(range(2010, 2024))

        if self.train_seasons is None:
            self.train_seasons = list(range(2010, 2020))

        if self.val_seasons is None:
            self.val_seasons = [2020, 2021]

        if self.test_seasons is None:
            self.test_seasons = [2022, 2023]


@dataclass
class ModelConfig:
    """Configuration for UNet and DDPM model."""

    # UNet architecture
    input_dim: int = 64  # Feature dimension
    hidden_dims: List[int] = None  # Will default to [128, 256, 512, 256]
    num_scales: int = 4
    activation: str = "silu"
    normalization: str = "group"
    dropout_rate: float = 0.1

    # DDPM parameters
    num_timesteps: int = 200
    beta_schedule: str = "cosine"  # "linear" or "cosine"
    prediction_type: str = "epsilon"  # "epsilon" or "v"

    # Conditioning
    use_classifier_free_guidance: bool = True
    cfg_dropout_rate: float = 0.1
    cfg_scale: float = 1.5

    def __post_init__(self):
        """Set default values after initialization."""
        if self.hidden_dims is None:
            self.hidden_dims = [128, 256, 512, 256]


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    # Training parameters
    batch_size: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 100
    warmup_steps: int = 1000

    # Optimization
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0

    # Checkpointing and logging
    save_every: int = 10
    eval_every: int = 5
    log_every: int = 100

    # Device
    device: str = "auto"  # "auto", "cpu", "cuda"
    mixed_precision: bool = True


@dataclass
class InferenceConfig:
    """Configuration for model inference."""

    # Sampling parameters
    num_samples: int = 1000
    num_inference_steps: int = 50  # Can be less than training timesteps
    guidance_scale: float = 1.5

    # Output
    output_dir: Path = Path("artifacts/inference")
    save_samples: bool = True
    generate_plots: bool = True


@dataclass
class Config:
    """Main configuration class combining all sub-configs."""

    data: DataConfig = None
    model: ModelConfig = None
    training: TrainingConfig = None
    inference: InferenceConfig = None

    # Project paths
    project_root: Path = Path(".")
    artifacts_dir: Path = Path("artifacts")

    def __post_init__(self):
        """Initialize sub-configs if not provided."""
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.inference is None:
            self.inference = InferenceConfig()

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create config from dictionary."""
        return cls(
            data=DataConfig(**config_dict.get("data", {})),
            model=ModelConfig(**config_dict.get("model", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
            inference=InferenceConfig(**config_dict.get("inference", {})),
        )
