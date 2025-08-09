"""Simplified real data training script that works with available NFL data."""

import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import argparse

try:
    import nfl_data_py as nfl
    NFL_DATA_AVAILABLE = True
except ImportError:
    NFL_DATA_AVAILABLE = False

from configs.base_config import Config
from models.ddpm import create_ddpm
from utils.normalization import create_normalizer
from train import NFLDataset, NFLDiffusionTrainer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SimpleNFLDataProcessor:
    """Simplified processor for real NFL data."""
    
    def __init__(self, config: Config):
        """Initialize processor."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Create cache directory
        self.cache_dir = Path("data/cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load_real_nfl_data(self, seasons: List[int]) -> pd.DataFrame:
        """Load real NFL data for specified seasons."""
        if not NFL_DATA_AVAILABLE:
            raise ImportError("nfl_data_py not available")
        
        all_data = []
        
        for season in seasons:
            try:
                self.logger.info(f"Loading real NFL data for season {season}...")
                
                # Load play-by-play data
                pbp_data = nfl.import_pbp_data([season], cache=False)
                
                if pbp_data is None or pbp_data.empty:
                    self.logger.warning(f"No PBP data for season {season}")
                    continue
                
                # Load schedule data
                schedule_data = nfl.import_schedules([season])
                
                if schedule_data is None or schedule_data.empty:
                    self.logger.warning(f"No schedule data for season {season}")
                    continue
                
                # Process data into team-game statistics
                team_stats = self._compute_team_game_stats(pbp_data, schedule_data, season)
                
                if not team_stats.empty:
                    all_data.append(team_stats)
                    self.logger.info(f"Processed {len(team_stats)} team-game records for season {season}")
                
            except Exception as e:
                self.logger.error(f"Failed to process season {season}: {e}")
                continue
        
        if not all_data:
            raise ValueError("No real NFL data could be loaded")
        
        # Combine all seasons
        combined_data = pd.concat(all_data, ignore_index=True)
        self.logger.info(f"Combined real NFL data: {len(combined_data)} total records")
        
        return combined_data
    
    def _compute_team_game_stats(self, pbp_data: pd.DataFrame, schedule_data: pd.DataFrame, season: int) -> pd.DataFrame:
        """Compute team-level statistics from play-by-play data."""
        team_stats_list = []
        
        # Get unique games
        games = pbp_data['game_id'].unique()
        
        for game_id in games[:50]:  # Limit to first 50 games for demo
            game_pbp = pbp_data[pbp_data['game_id'] == game_id]
            game_schedule = schedule_data[schedule_data['game_id'] == game_id]
            
            if game_pbp.empty or game_schedule.empty:
                continue
            
            # Get game info
            week = game_pbp['week'].iloc[0]
            home_team = game_pbp['home_team'].iloc[0]
            away_team = game_pbp['away_team'].iloc[0]
            
            # Process each team
            for team in [home_team, away_team]:
                if pd.isna(team):
                    continue
                
                team_plays = game_pbp[
                    (game_pbp['posteam'] == team) & 
                    (~game_pbp['play_type'].isin(['no_play', 'qb_kneel']))
                ]
                
                if team_plays.empty:
                    continue
                
                # Calculate statistics
                stats = {
                    'game_id': game_id,
                    'season': season,
                    'week': int(week) if not pd.isna(week) else 1,
                    'team': team,
                    'is_home': team == home_team,
                    'points': self._safe_get_score(team_plays, team, home_team),
                    'epa_per_play': team_plays['epa'].mean() if 'epa' in team_plays.columns else 0.0,
                    'success_rate': team_plays['success'].mean() if 'success' in team_plays.columns else 0.5,
                    'total_plays': len(team_plays),
                    'passing_epa': team_plays[team_plays['pass'] == 1]['epa'].mean() if 'epa' in team_plays.columns else 0.0,
                    'rushing_epa': team_plays[team_plays['rush'] == 1]['epa'].mean() if 'epa' in team_plays.columns else 0.0,
                }
                
                # Fill NaN values
                for key, value in stats.items():
                    if pd.isna(value):
                        stats[key] = 0.0 if key not in ['game_id', 'team'] else value
                
                team_stats_list.append(stats)
        
        return pd.DataFrame(team_stats_list)
    
    def _safe_get_score(self, team_plays: pd.DataFrame, team: str, home_team: str) -> float:
        """Safely extract team score."""
        try:
            if team == home_team:
                score_col = 'total_home_score'
            else:
                score_col = 'total_away_score'
            
            if score_col in team_plays.columns:
                scores = team_plays[score_col].dropna()
                return float(scores.iloc[-1]) if not scores.empty else 0.0
            else:
                return 0.0
        except:
            return 0.0
    
    def create_training_sequences(self, nfl_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create training sequences from NFL data."""
        target_features = ['points', 'epa_per_play', 'success_rate', 'total_plays', 'passing_epa', 'rushing_epa']
        
        all_targets = []
        all_conditions = []
        all_target_masks = []
        all_condition_masks = []
        
        # Process each team
        teams = nfl_data['team'].unique()
        
        for team in teams:
            team_data = nfl_data[nfl_data['team'] == team].sort_values(['season', 'week'])
            
            if len(team_data) < self.config.data.window_size:
                continue
            
            # Create sliding windows
            for start_idx in range(len(team_data) - self.config.data.window_size + 1):
                window = team_data.iloc[start_idx:start_idx + self.config.data.window_size]
                
                # Extract targets
                targets = []
                for feature in target_features:
                    if feature in window.columns:
                        values = window[feature].fillna(0).values
                    else:
                        values = np.zeros(len(window))
                    targets.append(values)
                
                targets = np.array(targets)  # Shape: (n_features, seq_len)
                
                # Extract conditions
                conditions = []
                for _, row in window.iterrows():
                    cond = [
                        float(row.get('is_home', 0)),
                        row.get('week', 1) / 18.0,
                        0.5,  # Mock opponent strength
                        7.0 / 14.0,  # Mock rest days
                        0.5,  # Mock weather
                        0.0   # Mock division game
                    ]
                    conditions.append(cond)
                
                conditions = np.array(conditions)  # Shape: (seq_len, n_conditions)
                
                # Create masks (assume all valid)
                target_mask = np.ones(self.config.data.window_size, dtype=bool)
                condition_mask = np.ones(self.config.data.window_size, dtype=bool)
                
                all_targets.append(targets)
                all_conditions.append(conditions)
                all_target_masks.append(target_mask)
                all_condition_masks.append(condition_mask)
        
        if not all_targets:
            raise ValueError("No training sequences could be created")
        
        return (
            np.array(all_targets),
            np.array(all_conditions), 
            np.array(all_target_masks),
            np.array(all_condition_masks)
        )


def main():
    """Main training function with real NFL data."""
    parser = argparse.ArgumentParser(description='Train NFL Diffusion Model with Real Data (Simplified)')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--seasons', nargs='+', type=int, default=[2023], help='Seasons to use')
    
    args = parser.parse_args()
    
    if not NFL_DATA_AVAILABLE:
        logger.error("nfl_data_py not available. Please install: pip install nfl-data-py")
        return
    
    logger.info("Starting simplified real NFL data training...")
    
    # Create config
    config = Config()
    config.training.num_epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.data.window_size = 6  # 6-game windows
    
    try:
        # Load and process real NFL data
        processor = SimpleNFLDataProcessor(config)
        nfl_data = processor.load_real_nfl_data(args.seasons)
        
        logger.info(f"Loaded real NFL data: {len(nfl_data)} records")
        logger.info(f"Teams: {sorted(nfl_data['team'].unique())}")
        logger.info(f"Weeks: {sorted(nfl_data['week'].unique())}")
        
        # Create training sequences
        targets, conditions, target_masks, condition_masks = processor.create_training_sequences(nfl_data)
        
        logger.info(f"Created {len(targets)} training sequences")
        logger.info(f"Target shape: {targets.shape}")
        logger.info(f"Condition shape: {conditions.shape}")
        
        # Normalize data
        normalizer = create_normalizer(config.data.normalization_method)
        targets_norm = normalizer.fit_transform(targets, key="targets")
        conditions_norm = normalizer.fit_transform(conditions, key="conditions")
        
        # Create dataset and split
        dataset = NFLDataset(targets_norm, conditions_norm, target_masks, condition_masks)
        
        # Simple train/val split
        val_size = len(dataset) // 5
        train_size = len(dataset) - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        # Create data loaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=config.training.batch_size, shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=config.training.batch_size, shuffle=False
        )
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset)}")
        
        # Create and train model
        sample_batch = next(iter(train_loader))
        target_dim = sample_batch['targets'].shape[1]
        condition_dim = sample_batch['conditions'].shape[2]
        
        logger.info(f"Model dimensions: target_dim={target_dim}, condition_dim={condition_dim}")
        
        # Use simplified trainer
        trainer = NFLDiffusionTrainer(config)
        trainer.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Build model
        trainer.model = create_ddpm(
            input_dim=target_dim,
            condition_dim=condition_dim,
            **config.model.__dict__
        ).to(trainer.device)
        
        # Create optimizer
        trainer.optimizer = torch.optim.AdamW(
            trainer.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
        
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer, T_max=config.training.num_epochs, eta_min=1e-6
        )
        
        # Training loop
        logger.info("Starting training with real NFL data...")
        
        for epoch in range(config.training.num_epochs):
            trainer.current_epoch = epoch
            
            # Train
            train_loss = trainer.train_epoch(train_loader)
            val_loss = trainer.validate(val_loader)
            
            trainer.scheduler.step()
            
            logger.info(f"Epoch {epoch + 1}/{config.training.num_epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            logger.info(f"LR: {trainer.scheduler.get_last_lr()[0]:.6f}")
        
        logger.info("🎉 Real NFL data training completed successfully!")
        logger.info("The model has been trained on actual NFL statistics!")
        
        # Save model
        checkpoint_dir = Path("artifacts/checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': trainer.model.state_dict(),
            'config': config,
            'normalizer_stats': normalizer.stats,
            'nfl_data_info': {
                'seasons': args.seasons,
                'num_records': len(nfl_data),
                'num_sequences': len(targets),
                'teams': sorted(nfl_data['team'].unique())
            }
        }, checkpoint_dir / 'real_nfl_model.pt')
        
        logger.info("Model saved to artifacts/checkpoints/real_nfl_model.pt")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.info("Falling back to mock data training...")
        
        # Fallback to original trainer
        trainer = NFLDiffusionTrainer(config)
        trainer.train()


if __name__ == "__main__":
    main()
