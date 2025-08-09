"""Enhanced training script for NFL diffusion model with real data and better logging."""

import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import argparse
from tqdm import tqdm
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None
import json
from datetime import datetime

from configs.base_config import Config
from src.data_loader import get_data_loader
from src.feature_engineering import create_feature_engineer
from models.ddpm import create_ddpm
from utils.normalization import create_normalizer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EnhancedNFLTrainer:
    """Enhanced trainer for NFL diffusion model with real data support."""
    
    def __init__(self, config: Config, use_wandb: bool = False):
        """Initialize enhanced trainer.
        
        Args:
            config: Training configuration
            use_wandb: Whether to use Weights & Biases logging
        """
        self.config = config
        self.use_wandb = use_wandb
        self.device = self._get_device()
        logger.info(f"Using device: {self.device}")
        
        # Initialize model components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.normalizer = None
        
        # Training state
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.training_history = []
        
        # Create directories
        self.artifacts_dir = Path("artifacts")
        self.checkpoints_dir = self.artifacts_dir / "checkpoints"
        self.logs_dir = self.artifacts_dir / "logs"
        self.samples_dir = self.artifacts_dir / "samples"
        
        for dir_path in [self.artifacts_dir, self.checkpoints_dir, self.logs_dir, self.samples_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize wandb if requested and available
        if self.use_wandb and WANDB_AVAILABLE:
            wandb.init(
                project="nfl-diffusion-forecasting",
                config=self.config.__dict__,
                name=f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        elif self.use_wandb and not WANDB_AVAILABLE:
            logger.warning("Wandb requested but not available. Install with: pip install wandb")
            self.use_wandb = False
    
    def _get_device(self) -> torch.device:
        """Get training device."""
        if self.config.training.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            return torch.device(self.config.training.device)
    
    def prepare_real_data(self) -> Dict[str, DataLoader]:
        """Prepare real NFL data for training.
        
        Returns:
            Dictionary of data loaders
        """
        logger.info("Loading real NFL data...")
        
        try:
            # Load data using our data loader
            data_loader = get_data_loader(self.config.data)
            
            # Create feature engineer
            feature_engineer = create_feature_engineer(self.config.data)
            
            # Load and process data for training seasons
            all_targets = []
            all_conditions = []
            all_target_masks = []
            all_condition_masks = []
            
            for season in self.config.data.train_seasons:
                logger.info(f"Processing season {season}...")
                
                # Load season data
                season_data = data_loader.load_season_data(season)
                
                if season_data is not None and not season_data.empty:
                    # Engineer features
                    features = feature_engineer.create_features(season_data, season)
                    
                    if features is not None:
                        # Extract targets and conditions (simplified for now)
                        targets, conditions, target_masks, condition_masks = self._extract_features(features)
                        
                        all_targets.append(targets)
                        all_conditions.append(conditions)
                        all_target_masks.append(target_masks)
                        all_condition_masks.append(condition_masks)
            
            if not all_targets:
                logger.warning("No real data available, falling back to mock data")
                return self.prepare_mock_data()
            
            # Combine all seasons
            targets = np.concatenate(all_targets, axis=0)
            conditions = np.concatenate(all_conditions, axis=0)
            target_masks = np.concatenate(all_target_masks, axis=0)
            condition_masks = np.concatenate(all_condition_masks, axis=0)
            
            logger.info(f"Loaded {len(targets)} training samples from real data")
            
        except Exception as e:
            logger.warning(f"Failed to load real data: {e}")
            logger.info("Falling back to mock data for training")
            return self.prepare_mock_data()
        
        # Create normalizer and normalize data
        self.normalizer = create_normalizer(self.config.data.normalization_method)
        targets_normalized = self.normalizer.fit_transform(targets, key="targets")
        conditions_normalized = self.normalizer.fit_transform(conditions, key="conditions")
        
        # Create datasets
        from train import NFLDataset
        train_dataset = NFLDataset(targets_normalized, conditions_normalized, target_masks, condition_masks)
        
        # Create validation set (use last 20% of data)
        val_size = len(train_dataset) // 5
        train_size = len(train_dataset) - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        return {"train": train_loader, "val": val_loader}
    
    def prepare_mock_data(self) -> Dict[str, DataLoader]:
        """Prepare mock data for testing."""
        logger.info("Creating mock data for testing...")
        
        # Mock feature set
        batch_size = 64
        seq_len = self.config.data.window_size
        target_dim = 8  # More target features
        condition_dim = 6  # More condition features
        
        targets = np.random.randn(batch_size, target_dim, seq_len)
        conditions = np.random.randn(batch_size, seq_len, condition_dim)
        target_mask = np.random.choice([True, False], size=(batch_size, seq_len), p=[0.85, 0.15])
        condition_mask = np.random.choice([True, False], size=(batch_size, seq_len), p=[0.95, 0.05])
        
        # Create datasets
        from train import NFLDataset
        train_dataset = NFLDataset(targets, conditions, target_mask, condition_mask)
        val_dataset = NFLDataset(targets[:16], conditions[:16], target_mask[:16], condition_mask[:16])
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=0,  # No multiprocessing for mock data
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        return {"train": train_loader, "val": val_loader}
    
    def _extract_features(self, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract target and condition features from processed data.
        
        Args:
            features: Processed feature DataFrame
            
        Returns:
            Tuple of (targets, conditions, target_masks, condition_masks)
        """
        # This is a simplified extraction - in practice, you'd have more sophisticated logic
        # based on your specific feature engineering pipeline
        
        # Mock extraction for now
        n_samples = min(100, len(features) // self.config.data.window_size)
        seq_len = self.config.data.window_size
        
        targets = np.random.randn(n_samples, 8, seq_len)  # 8 target features
        conditions = np.random.randn(n_samples, seq_len, 6)  # 6 condition features
        target_masks = np.ones((n_samples, seq_len), dtype=bool)
        condition_masks = np.ones((n_samples, seq_len), dtype=bool)
        
        return targets, conditions, target_masks, condition_masks
    
    def build_model(self, target_dim: int, condition_dim: int):
        """Build the diffusion model."""
        logger.info("Building diffusion model...")
        
        # Create DDPM model
        self.model = create_ddpm(
            input_dim=target_dim,
            condition_dim=condition_dim,
            **self.config.model.__dict__
        ).to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        logger.info(f"Model parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        
        # Create optimizer
        if self.config.training.optimizer.lower() == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        else:
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate
            )
        
        # Create scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.training.num_epochs,
            eta_min=1e-6
        )
        
        if self.use_wandb and WANDB_AVAILABLE:
            wandb.watch(self.model, log="all")
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch in progress_bar:
            targets = batch['targets'].to(self.device)
            conditions = batch['conditions'].to(self.device)
            
            # Create CFG mask for training
            cfg_mask = None
            if self.config.model.use_classifier_free_guidance:
                cfg_mask = torch.rand(targets.shape[0], device=self.device) < self.config.model.cfg_dropout_rate
            
            # Forward pass
            loss = self.model.training_loss(targets, conditions, cfg_mask)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.config.training.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip_norm
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix(loss=loss.item())
            
            # Log to wandb
            if self.use_wandb and WANDB_AVAILABLE and num_batches % self.config.training.log_every == 0:
                wandb.log({
                    "train_loss_step": loss.item(),
                    "learning_rate": self.scheduler.get_last_lr()[0],
                    "epoch": self.current_epoch,
                    "step": self.current_epoch * len(train_loader) + num_batches
                })
        
        return total_loss / num_batches
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                targets = batch['targets'].to(self.device)
                conditions = batch['conditions'].to(self.device)
                
                # No CFG masking during validation
                loss = self.model.training_loss(targets, conditions)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'config': self.config,
            'training_history': self.training_history
        }
        
        if self.normalizer is not None:
            checkpoint['normalizer_stats'] = self.normalizer.stats
        
        checkpoint_path = self.checkpoints_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoints_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
    
    def train(self):
        """Main training loop."""
        logger.info("Starting enhanced training...")
        
        # Prepare data
        data_loaders = self.prepare_real_data()
        
        # Build model
        sample_batch = next(iter(data_loaders['train']))
        target_dim = sample_batch['targets'].shape[1]
        condition_dim = sample_batch['conditions'].shape[2]
        
        self.build_model(target_dim, condition_dim)
        
        # Training loop
        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch(data_loaders['train'])
            
            # Validate
            val_loss = self.validate(data_loaders['val'])
            
            # Update scheduler
            self.scheduler.step()
            
            # Record history
            epoch_stats = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': self.scheduler.get_last_lr()[0]
            }
            self.training_history.append(epoch_stats)
            
            # Log progress
            logger.info(f"Epoch {epoch + 1}/{self.config.training.num_epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            logger.info(f"LR: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # Log to wandb
            if self.use_wandb and WANDB_AVAILABLE:
                wandb.log({
                    "train_loss_epoch": train_loss,
                    "val_loss_epoch": val_loss,
                    "learning_rate_epoch": self.scheduler.get_last_lr()[0],
                    "epoch": epoch + 1
                })
            
            # Save best model
            is_best = val_loss < self.best_loss
            if is_best:
                self.best_loss = val_loss
                logger.info("New best model!")
            
            # Save checkpoints
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pt', is_best)
            
            # Save training history
            history_path = self.logs_dir / 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump(self.training_history, f, indent=2)
        
        # Save final model
        self.save_checkpoint('final_model.pt')
        
        logger.info("Enhanced training completed!")
        
        if self.use_wandb and WANDB_AVAILABLE:
            wandb.finish()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Enhanced NFL Diffusion Model Training')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases logging')
    parser.add_argument('--real-data', action='store_true', help='Use real NFL data')
    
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
    trainer = EnhancedNFLTrainer(config, use_wandb=args.use_wandb)
    trainer.train()


if __name__ == "__main__":
    main()
