"""Training script for NFL diffusion model."""

import argparse
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from configs.base_config import Config
from models.ddpm import create_ddpm
from src.data_loader import get_data_loader
from src.feature_engineering import create_feature_engineer

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class NFLDataset(Dataset):
    """PyTorch dataset for NFL diffusion training."""

    def __init__(
        self,
        targets: np.ndarray,
        conditions: np.ndarray,
        target_mask: np.ndarray,
        condition_mask: np.ndarray,
    ):
        """Initialize dataset.

        Args:
            targets: Target features array
            conditions: Conditional features array
            target_mask: Mask for valid target data
            condition_mask: Mask for valid condition data
        """
        self.targets = torch.FloatTensor(targets)
        self.conditions = torch.FloatTensor(conditions)
        self.target_mask = torch.BoolTensor(target_mask)
        self.condition_mask = torch.BoolTensor(condition_mask)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "targets": self.targets[idx],
            "conditions": self.conditions[idx],
            "target_mask": self.target_mask[idx],
            "condition_mask": self.condition_mask[idx],
        }


class NFLDiffusionTrainer:
    """Trainer for NFL diffusion model."""

    def __init__(self, config: Config):
        """Initialize trainer.

        Args:
            config: Training configuration
        """
        self.config = config
        self.device = self._get_device()
        logger.info(f"Using device: {self.device}")

        # Initialize model
        self.model = None
        self.optimizer = None
        self.scheduler = None

        # Training state
        self.current_epoch = 0
        self.best_loss = float("inf")

    def _get_device(self) -> torch.device:
        """Get training device."""
        if self.config.training.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            return torch.device(self.config.training.device)

    def prepare_data(self) -> Dict[str, DataLoader]:
        """Prepare training data.

        Returns:
            Dictionary of data loaders
        """
        logger.info("Preparing training data...")

        # Load and engineer features
        data_loader = get_data_loader(self.config.data)
        feature_engineer = create_feature_engineer(self.config.data)

        # For now, create mock data for testing
        # In production, this would load real NFL data
        logger.info("Creating mock data for testing...")

        # Mock feature set
        batch_size = 32
        seq_len = self.config.data.window_size
        target_dim = 6  # Number of target features
        condition_dim = 5  # Number of condition features

        targets = np.random.randn(batch_size, target_dim, seq_len)
        conditions = np.random.randn(batch_size, seq_len, condition_dim)
        target_mask = np.random.choice([True, False], size=(batch_size, seq_len), p=[0.8, 0.2])
        condition_mask = np.random.choice([True, False], size=(batch_size, seq_len), p=[0.9, 0.1])

        # Create datasets
        train_dataset = NFLDataset(targets, conditions, target_mask, condition_mask)
        val_dataset = NFLDataset(targets[:8], conditions[:8], target_mask[:8], condition_mask[:8])

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 for Windows compatibility
        )

        val_loader = DataLoader(
            val_dataset, batch_size=self.config.training.batch_size, shuffle=False, num_workers=0
        )

        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset)}")

        return {"train": train_loader, "val": val_loader}

    def build_model(self, target_dim: int, condition_dim: int):
        """Build the diffusion model.

        Args:
            target_dim: Target feature dimension
            condition_dim: Condition feature dimension
        """
        logger.info("Building diffusion model...")

        self.model = create_ddpm(
            input_dim=target_dim,
            condition_dim=condition_dim,
            timesteps=self.config.model.num_timesteps,
            hidden_dims=self.config.model.hidden_dims,
            beta_schedule=self.config.model.beta_schedule,
            prediction_type=self.config.model.prediction_type,
            use_classifier_free_guidance=self.config.model.use_classifier_free_guidance,
            cfg_scale=self.config.model.cfg_scale,
        ).to(self.device)

        # Print model info
        num_params = self.model.model.get_num_parameters()
        logger.info(f"Model parameters: {num_params:,}")

        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )

        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.config.training.num_epochs
        )

    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch.

        Args:
            train_loader: Training data loader

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")

        for batch in pbar:
            # Move to device
            targets = batch["targets"].to(self.device)  # (batch, target_dim, seq_len)
            conditions = batch["conditions"].to(self.device)  # (batch, seq_len, condition_dim)
            target_mask = batch["target_mask"].to(self.device)

            # Create condition mask for CFG training
            if self.config.model.use_classifier_free_guidance:
                # Randomly mask conditions for CFG training
                cfg_mask = (
                    torch.rand(targets.shape[0], device=self.device)
                    > self.config.model.cfg_dropout_rate
                )
            else:
                cfg_mask = None

            # Compute loss
            loss = self.model.training_loss(targets, conditions, cfg_mask)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config.training.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.training.gradient_clip_norm
                )

            self.optimizer.step()

            # Update metrics
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / num_batches

    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model.

        Args:
            val_loader: Validation data loader

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                targets = batch["targets"].to(self.device)
                conditions = batch["conditions"].to(self.device)

                # No CFG masking during validation
                loss = self.model.training_loss(targets, conditions)

                total_loss += loss.item()
                num_batches += 1

        return total_loss / num_batches

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")

        # Prepare data
        data_loaders = self.prepare_data()

        # Build model
        sample_batch = next(iter(data_loaders["train"]))
        target_dim = sample_batch["targets"].shape[1]
        condition_dim = sample_batch["conditions"].shape[2]

        self.build_model(target_dim, condition_dim)

        # Training loop
        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch

            # Train
            train_loss = self.train_epoch(data_loaders["train"])

            # Validate
            val_loss = self.validate(data_loaders["val"])

            # Update scheduler
            self.scheduler.step()

            # Log progress
            logger.info(f"Epoch {epoch + 1}/{self.config.training.num_epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            logger.info(f"LR: {self.scheduler.get_last_lr()[0]:.6f}")

            # Save best model
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_checkpoint("best_model.pt")
                logger.info("Saved best model")

            # Save regular checkpoint
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pt")

        logger.info("Training completed!")

    def save_checkpoint(self, filename: str):
        """Save model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_loss": self.best_loss,
            "config": self.config,
        }

        checkpoint_path = Path("artifacts") / "checkpoints" / filename
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(checkpoint, checkpoint_path)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train NFL Diffusion Model")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")

    args = parser.parse_args()

    # Create config
    config = Config()

    # Override with command line arguments
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr

    # Create trainer and start training
    trainer = NFLDiffusionTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
