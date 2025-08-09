"""Main feature engineering orchestrator for NFL diffusion model."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

from configs.base_config import DataConfig
from src.conditional_features import create_conditional_feature_builder
from src.data_loader import NFLDataset
from src.feature_types import FeatureSet
from src.stats_computation import create_stats_computer
from utils.normalization import create_normalizer


class FeatureEngineer:
    """Main orchestrator for NFL feature engineering."""

    def __init__(self, config: DataConfig):
        """Initialize feature engineer.

        Args:
            config: Data configuration
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.stats_computer = create_stats_computer()
        self.conditional_builder = create_conditional_feature_builder()
        self.normalizer = create_normalizer(config.normalization_method)

        # Define target features (what we want to predict)
        self.target_features = [
            "points",
            "epa_per_play",
            "success_rate",
            "passing_epa",
            "rushing_epa",
            "total_plays",
        ]

        # Define conditional features (known future information)
        self.condition_features = [
            "is_home",
            "rest_days",
            "opponent_strength",
            "division_game",
            "conference_game",
        ]

    def engineer_features(self, dataset: NFLDataset) -> FeatureSet:
        """Engineer features from NFL dataset.

        Args:
            dataset: NFL dataset

        Returns:
            Engineered feature set
        """
        self.logger.info("Engineering features for diffusion model")

        # Create weekly team statistics
        weekly_stats = self._create_weekly_stats(dataset)

        # Create conditional features
        weekly_conditions = self._create_conditional_features(dataset)

        # Align data to fixed window size
        aligned_data = self._align_to_window(weekly_stats, weekly_conditions)

        # Normalize features
        normalized_data = self._normalize_features(aligned_data)

        return normalized_data

    def _create_weekly_stats(self, dataset: NFLDataset) -> pd.DataFrame:
        """Create weekly team statistics using stats computer.

        Args:
            dataset: NFL dataset

        Returns:
            DataFrame with weekly team stats
        """
        # Use team stats from dataset or compute from PBP data
        if dataset.team_stats is not None and not dataset.team_stats.empty:
            weekly_stats = dataset.team_stats.copy()
        else:
            # Compute from play-by-play data
            weekly_stats = self.stats_computer.compute_team_stats(dataset.pbp_data)

        # Add rolling features and adjustments
        weekly_stats = self.stats_computer.add_rolling_features(weekly_stats)
        weekly_stats = self.stats_computer.add_opponent_adjustments(weekly_stats, dataset)
        weekly_stats = self.stats_computer.fill_missing_values(weekly_stats)

        return weekly_stats

    def _create_conditional_features(self, dataset: NFLDataset) -> pd.DataFrame:
        """Create conditional features using conditional builder.

        Args:
            dataset: NFL dataset

        Returns:
            DataFrame with conditional features
        """
        return self.conditional_builder.create_conditional_features(dataset)

    def _align_to_window(
        self, weekly_stats: pd.DataFrame, weekly_conditions: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """Align data to fixed window size.

        Args:
            weekly_stats: Weekly team statistics
            weekly_conditions: Weekly conditional features

        Returns:
            Dictionary with aligned arrays
        """
        window_size = self.config.window_size
        team_seasons = []
        targets_list = []
        conditions_list = []
        target_masks = []
        condition_masks = []

        # Get all unique team-season combinations
        all_team_seasons = set(zip(weekly_stats["team"], weekly_stats["season"])).union(
            set(zip(weekly_conditions["team"], weekly_conditions["season"]))
        )

        for team, season in sorted(all_team_seasons):
            # Get data for this team-season
            team_stats = weekly_stats[
                (weekly_stats["team"] == team) & (weekly_stats["season"] == season)
            ].sort_values("week")

            team_conditions = weekly_conditions[
                (weekly_conditions["team"] == team) & (weekly_conditions["season"] == season)
            ].sort_values("week")

            # Create fixed-size arrays
            target_array = np.zeros((window_size, len(self.target_features)))
            condition_array = np.zeros((window_size, len(self.condition_features)))
            target_mask = np.zeros(window_size, dtype=bool)
            condition_mask = np.zeros(window_size, dtype=bool)

            # Fill in available data
            for _, row in team_stats.iterrows():
                week_idx = int(row["week"]) - 1  # Convert to 0-indexed
                if 0 <= week_idx < window_size:
                    for i, feature in enumerate(self.target_features):
                        if feature in row and pd.notna(row[feature]):
                            target_array[week_idx, i] = row[feature]
                    target_mask[week_idx] = True

            for _, row in team_conditions.iterrows():
                week_idx = int(row["week"]) - 1  # Convert to 0-indexed
                if 0 <= week_idx < window_size:
                    for i, feature in enumerate(self.condition_features):
                        if feature in row and pd.notna(row[feature]):
                            condition_array[week_idx, i] = row[feature]
                    condition_mask[week_idx] = True

            team_seasons.append((team, season))
            targets_list.append(target_array)
            conditions_list.append(condition_array)
            target_masks.append(target_mask)
            condition_masks.append(condition_mask)

        return {
            "targets": np.stack(targets_list),
            "conditions": np.stack(conditions_list),
            "team_seasons": team_seasons,
            "target_mask": np.stack(target_masks),
            "condition_mask": np.stack(condition_masks),
        }

    def _normalize_features(self, aligned_data: Dict[str, np.ndarray]) -> FeatureSet:
        """Normalize features using normalizer.

        Args:
            aligned_data: Aligned feature arrays

        Returns:
            FeatureSet with normalized features
        """
        targets = aligned_data["targets"]
        conditions = aligned_data["conditions"]
        target_mask = aligned_data["target_mask"]
        condition_mask = aligned_data["condition_mask"]

        scalers = {}

        if self.config.normalize_features:
            # Normalize targets
            targets_normalized = self.normalizer.fit_transform(
                targets, self.target_features, target_mask, "targets"
            )
            scalers["targets"] = self.normalizer.get_stats("targets").scaler

            # Normalize conditions
            conditions_normalized = self.normalizer.fit_transform(
                conditions, self.condition_features, condition_mask, "conditions"
            )
            scalers["conditions"] = self.normalizer.get_stats("conditions").scaler
        else:
            targets_normalized = targets
            conditions_normalized = conditions

        return FeatureSet(
            targets=targets_normalized,
            conditions=conditions_normalized,
            team_seasons=aligned_data["team_seasons"],
            feature_names={"targets": self.target_features, "conditions": self.condition_features},
            scalers=scalers,
            target_mask=target_mask,
            condition_mask=condition_mask,
        )


def create_feature_engineer(config: DataConfig) -> FeatureEngineer:
    """Factory function to create feature engineer.

    Args:
        config: Data configuration

    Returns:
        Configured FeatureEngineer instance
    """
    return FeatureEngineer(config)
