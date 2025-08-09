"""Training script for NFL diffusion model using real NFL data."""

import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
import argparse
from tqdm import tqdm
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


class NFLRealDataset(Dataset):
    """PyTorch dataset for real NFL data."""
    
    def __init__(
        self, 
        targets: np.ndarray, 
        conditions: np.ndarray, 
        target_mask: np.ndarray, 
        condition_mask: np.ndarray,
        metadata: Optional[pd.DataFrame] = None
    ):
        """Initialize dataset with real NFL data.
        
        Args:
            targets: Target features array, shape (n_samples, n_features, seq_len)
            conditions: Conditional features array, shape (n_samples, seq_len, n_conditions)
            target_mask: Mask for valid target data
            condition_mask: Mask for valid condition data
            metadata: Optional metadata DataFrame with team/season info
        """
        self.targets = torch.FloatTensor(targets)
        self.conditions = torch.FloatTensor(conditions)
        self.target_mask = torch.BoolTensor(target_mask)
        self.condition_mask = torch.BoolTensor(condition_mask)
        self.metadata = metadata
        
        logger.info(f"Created dataset with {len(self.targets)} samples")
        logger.info(f"Target shape: {self.targets.shape}")
        logger.info(f"Condition shape: {self.conditions.shape}")
    
    def __len__(self) -> int:
        return len(self.targets)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            'targets': self.targets[idx],
            'conditions': self.conditions[idx],
            'target_mask': self.target_mask[idx],
            'condition_mask': self.condition_mask[idx]
        }
        
        if self.metadata is not None:
            item['metadata'] = self.metadata.iloc[idx].to_dict()
        
        return item


class NFLRealDataProcessor:
    """Processes real NFL data for diffusion model training."""
    
    def __init__(self, config: Config):
        """Initialize data processor.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize data loader and feature engineer
        self.data_loader = get_data_loader(config.data)
        self.feature_engineer = create_feature_engineer(config.data)
        
        # Define target and condition features
        self.target_features = [
            'points', 'epa_per_play', 'success_rate', 'total_plays',
            'passing_epa', 'rushing_epa'
        ]
        
        self.condition_features = [
            'is_home', 'week', 'rest_days', 'opponent_strength', 
            'division_game', 'weather_temp'
        ]
    
    def load_and_process_seasons(self, seasons: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Load and process multiple seasons of NFL data.
        
        Args:
            seasons: List of seasons to process
            
        Returns:
            Tuple of (targets, conditions, target_masks, condition_masks, metadata)
        """
        all_targets = []
        all_conditions = []
        all_target_masks = []
        all_condition_masks = []
        all_metadata = []
        
        for season in seasons:
            self.logger.info(f"Processing season {season}...")
            
            try:
                # Load season data
                season_data = self.data_loader.load_season_data(season)
                
                if season_data is None or season_data.empty:
                    self.logger.warning(f"No data available for season {season}")
                    continue
                
                # Process season data
                targets, conditions, target_masks, condition_masks, metadata = self._process_season_data(
                    season_data, season
                )
                
                if len(targets) > 0:
                    all_targets.append(targets)
                    all_conditions.append(conditions)
                    all_target_masks.append(target_masks)
                    all_condition_masks.append(condition_masks)
                    all_metadata.append(metadata)
                    
                    self.logger.info(f"Processed {len(targets)} sequences from season {season}")
                
            except Exception as e:
                self.logger.error(f"Failed to process season {season}: {e}")
                continue
        
        if not all_targets:
            raise ValueError("No data was successfully processed from any season")
        
        # Combine all seasons
        targets = np.concatenate(all_targets, axis=0)
        conditions = np.concatenate(all_conditions, axis=0)
        target_masks = np.concatenate(all_target_masks, axis=0)
        condition_masks = np.concatenate(all_condition_masks, axis=0)
        metadata = pd.concat(all_metadata, ignore_index=True)
        
        self.logger.info(f"Combined data: {len(targets)} total sequences")
        
        return targets, conditions, target_masks, condition_masks, metadata
    
    def _process_season_data(self, season_data: pd.DataFrame, season: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Process a single season of data into sequences.
        
        Args:
            season_data: DataFrame with season data
            season: Season year
            
        Returns:
            Tuple of processed arrays and metadata
        """
        # Get unique teams
        teams = season_data['team'].unique()
        
        sequences_targets = []
        sequences_conditions = []
        sequences_target_masks = []
        sequences_condition_masks = []
        sequences_metadata = []
        
        for team in teams:
            team_data = season_data[season_data['team'] == team].copy()
            team_data = team_data.sort_values('week')
            
            if len(team_data) < self.config.data.window_size:
                continue  # Skip teams with insufficient data
            
            # Create sliding windows
            for start_week in range(len(team_data) - self.config.data.window_size + 1):
                window_data = team_data.iloc[start_week:start_week + self.config.data.window_size]
                
                # Extract target features
                targets = self._extract_targets(window_data)
                
                # Extract conditional features
                conditions = self._extract_conditions(window_data, season_data)
                
                # Create masks (assume all data is valid for now)
                target_mask = np.ones(self.config.data.window_size, dtype=bool)
                condition_mask = np.ones(self.config.data.window_size, dtype=bool)
                
                sequences_targets.append(targets)
                sequences_conditions.append(conditions)
                sequences_target_masks.append(target_mask)
                sequences_condition_masks.append(condition_mask)
                
                # Store metadata
                metadata = {
                    'team': team,
                    'season': season,
                    'start_week': window_data['week'].iloc[0],
                    'end_week': window_data['week'].iloc[-1]
                }
                sequences_metadata.append(metadata)
        
        if not sequences_targets:
            return np.array([]), np.array([]), np.array([]), np.array([]), pd.DataFrame()
        
        targets = np.array(sequences_targets)
        conditions = np.array(sequences_conditions)
        target_masks = np.array(sequences_target_masks)
        condition_masks = np.array(sequences_condition_masks)
        metadata = pd.DataFrame(sequences_metadata)
        
        return targets, conditions, target_masks, condition_masks, metadata
    
    def _extract_targets(self, window_data: pd.DataFrame) -> np.ndarray:
        """Extract target features from window data.
        
        Args:
            window_data: DataFrame with window data
            
        Returns:
            Target features array, shape (n_features, seq_len)
        """
        targets = []
        
        for feature in self.target_features:
            if feature in window_data.columns:
                values = window_data[feature].fillna(0).values
            else:
                # Create default values if feature missing
                values = np.zeros(len(window_data))
            
            targets.append(values)
        
        return np.array(targets)
    
    def _extract_conditions(self, window_data: pd.DataFrame, full_season_data: pd.DataFrame) -> np.ndarray:
        """Extract conditional features from window data.
        
        Args:
            window_data: DataFrame with window data
            full_season_data: Full season data for context
            
        Returns:
            Conditional features array, shape (seq_len, n_conditions)
        """
        conditions = []
        
        for _, row in window_data.iterrows():
            row_conditions = []
            
            # Home/away indicator
            row_conditions.append(float(row.get('is_home', 0)))
            
            # Week number (normalized)
            row_conditions.append(row.get('week', 1) / 18.0)
            
            # Rest days (mock for now)
            row_conditions.append(7.0 / 14.0)  # Normalized to [0,1]
            
            # Opponent strength (simplified)
            opponent_strength = 0.0
            if 'away_team' in row and 'home_team' in row:
                opponent = row['away_team'] if row.get('is_home', False) else row['home_team']
                # Calculate opponent's average EPA (simplified)
                opponent_data = full_season_data[
                    (full_season_data['team'] == opponent) & 
                    (full_season_data['week'] < row.get('week', 1))
                ]
                if not opponent_data.empty:
                    opponent_strength = opponent_data['epa_per_play'].mean()
            
            row_conditions.append(np.clip(opponent_strength, -0.5, 0.5))  # Normalized
            
            # Division game indicator (mock)
            row_conditions.append(0.0)  # Would need division mapping
            
            # Weather temperature (mock)
            row_conditions.append(0.5)  # Normalized temperature
            
            conditions.append(row_conditions)
        
        return np.array(conditions)


class NFLRealDataTrainer:
    """Trainer for NFL diffusion model using real data."""
    
    def __init__(self, config: Config):
        """Initialize trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.data_processor = NFLRealDataProcessor(config)
        self.normalizer = create_normalizer(config.data.normalization_method)
        
        # Model components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        
        # Training state
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.training_history = []
        
        # Create directories
        self.artifacts_dir = Path("artifacts")
        self.checkpoints_dir = self.artifacts_dir / "checkpoints"
        self.logs_dir = self.artifacts_dir / "logs"
        
        for dir_path in [self.artifacts_dir, self.checkpoints_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def prepare_data(self) -> Dict[str, DataLoader]:
        """Prepare real NFL data for training.
        
        Returns:
            Dictionary of data loaders
        """
        self.logger.info("Loading and processing real NFL data...")
        
        # Load training data
        train_targets, train_conditions, train_target_masks, train_condition_masks, train_metadata = \
            self.data_processor.load_and_process_seasons(self.config.data.train_seasons)
        
        # Load validation data
        val_targets, val_conditions, val_target_masks, val_condition_masks, val_metadata = \
            self.data_processor.load_and_process_seasons(self.config.data.val_seasons)
        
        # Normalize data
        self.logger.info("Normalizing features...")
        train_targets_norm = self.normalizer.fit_transform(train_targets, key="targets")
        train_conditions_norm = self.normalizer.fit_transform(train_conditions, key="conditions")
        
        val_targets_norm = self.normalizer.transform(val_targets, key="targets")
        val_conditions_norm = self.normalizer.transform(val_conditions, key="conditions")
        
        # Create datasets
        train_dataset = NFLRealDataset(
            train_targets_norm, train_conditions_norm, 
            train_target_masks, train_condition_masks, train_metadata
        )
        
        val_dataset = NFLRealDataset(
            val_targets_norm, val_conditions_norm,
            val_target_masks, val_condition_masks, val_metadata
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
        
        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")
        
        return {"train": train_loader, "val": val_loader}
    
    def build_model(self, target_dim: int, condition_dim: int):
        """Build the diffusion model."""
        self.logger.info("Building diffusion model...")
        
        # Create DDPM model
        self.model = create_ddpm(
            input_dim=target_dim,
            condition_dim=condition_dim,
            **self.config.model.__dict__
        ).to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Model parameters: {total_params:,}")
        
        # Create optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Create scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.training.num_epochs,
            eta_min=1e-6
        )
    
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
            
            progress_bar.set_postfix(loss=loss.item())
        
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
            'training_history': self.training_history,
            'normalizer_stats': self.normalizer.stats
        }
        
        checkpoint_path = self.checkpoints_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoints_dir / 'best_real_model.pt'
            torch.save(checkpoint, best_path)
    
    def train(self):
        """Main training loop."""
        self.logger.info("Starting real data training...")
        
        # Prepare data
        data_loaders = self.prepare_data()
        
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
            self.logger.info(f"Epoch {epoch + 1}/{self.config.training.num_epochs}")
            self.logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            self.logger.info(f"LR: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # Save best model
            is_best = val_loss < self.best_loss
            if is_best:
                self.best_loss = val_loss
                self.logger.info("New best model!")
            
            # Save checkpoints
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(f'real_checkpoint_epoch_{epoch + 1}.pt', is_best)
            
            # Save training history
            history_path = self.logs_dir / 'real_training_history.json'
            with open(history_path, 'w') as f:
                json.dump(self.training_history, f, indent=2)
        
        # Save final model
        self.save_checkpoint('final_real_model.pt')
        
        self.logger.info("Real data training completed!")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train NFL Diffusion Model with Real Data')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--train-seasons', nargs='+', type=int, 
                       default=[2018, 2019, 2020, 2021], help='Training seasons')
    parser.add_argument('--val-seasons', nargs='+', type=int, 
                       default=[2022], help='Validation seasons')
    
    args = parser.parse_args()
    
    # Create config
    config = Config()
    
    # Override with command line arguments
    config.training.num_epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.data.train_seasons = args.train_seasons
    config.data.val_seasons = args.val_seasons
    
    # Create trainer and start training
    trainer = NFLRealDataTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
