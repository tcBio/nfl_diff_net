"""Conditional feature engineering for NFL diffusion model."""

import logging
from typing import List, Optional

import pandas as pd

from src.data_loader import NFLDataset
from src.feature_types import (
    ConditionalFeatures,
    get_team_conference,
    get_team_division,
    is_conference_game,
    is_division_game,
)


class ConditionalFeatureBuilder:
    """Builds conditional features from NFL schedule data."""

    def __init__(self):
        """Initialize conditional feature builder."""
        self.logger = logging.getLogger(__name__)

    def create_conditional_features(self, dataset: NFLDataset) -> pd.DataFrame:
        """Create conditional features from schedule data.

        Args:
            dataset: NFL dataset

        Returns:
            DataFrame with conditional features
        """
        schedule = dataset.schedule_data.copy()

        # Create home/away features
        home_features = self._create_home_features(schedule)
        away_features = self._create_away_features(schedule)

        # Combine home and away
        conditions = pd.concat([home_features, away_features], ignore_index=True)

        # Add rest days (simplified - assume 7 days between games)
        conditions["rest_days"] = 7

        # Add opponent strength
        conditions = self._add_opponent_strength(conditions, dataset)

        # Add game type features
        conditions = self._add_game_type_features(conditions)

        return conditions

    def _create_home_features(self, schedule: pd.DataFrame) -> pd.DataFrame:
        """Create features for home teams.

        Args:
            schedule: Schedule data

        Returns:
            DataFrame with home team features
        """
        home_features = schedule[["game_id", "season", "week", "home_team"]].copy()
        home_features["team"] = home_features["home_team"]
        home_features["is_home"] = 1
        home_features["opponent"] = schedule["away_team"]

        return home_features.drop("home_team", axis=1)

    def _create_away_features(self, schedule: pd.DataFrame) -> pd.DataFrame:
        """Create features for away teams.

        Args:
            schedule: Schedule data

        Returns:
            DataFrame with away team features
        """
        away_features = schedule[["game_id", "season", "week", "away_team"]].copy()
        away_features["team"] = away_features["away_team"]
        away_features["is_home"] = 0
        away_features["opponent"] = schedule["home_team"]

        return away_features.drop("away_team", axis=1)

    def _add_opponent_strength(self, conditions: pd.DataFrame, dataset: NFLDataset) -> pd.DataFrame:
        """Add opponent strength features.

        Args:
            conditions: Conditional features
            dataset: Full NFL dataset

        Returns:
            Conditions with opponent strength added
        """
        # Compute season-long opponent EPA allowed (defensive strength)
        if hasattr(dataset, "team_stats") and dataset.team_stats is not None:
            team_defense = (
                dataset.team_stats.groupby(["team", "season"])["epa_per_play"].mean().reset_index()
            )
            team_defense.columns = ["opponent", "season", "opponent_epa_allowed"]

            # Merge opponent strength
            conditions = conditions.merge(team_defense, on=["opponent", "season"], how="left")

            # Fill missing values with league average (0)
            conditions["opponent_epa_allowed"] = conditions["opponent_epa_allowed"].fillna(0)
            # Negative because lower EPA allowed = stronger defense
            conditions["opponent_strength"] = -conditions["opponent_epa_allowed"]
        else:
            # Default opponent strength if no team stats available
            conditions["opponent_strength"] = 0.0

        return conditions

    def _add_game_type_features(self, conditions: pd.DataFrame) -> pd.DataFrame:
        """Add game type features (division, conference).

        Args:
            conditions: Conditional features

        Returns:
            Conditions with game type features
        """
        # Add division and conference features using utility functions
        conditions["team_division"] = conditions["team"].apply(get_team_division)
        conditions["opponent_division"] = conditions["opponent"].apply(get_team_division)

        conditions["division_game"] = conditions.apply(
            lambda row: is_division_game(row["team"], row["opponent"]), axis=1
        ).astype(int)

        conditions["team_conference"] = conditions["team"].apply(get_team_conference)
        conditions["opponent_conference"] = conditions["opponent"].apply(get_team_conference)

        conditions["conference_game"] = conditions.apply(
            lambda row: is_conference_game(row["team"], row["opponent"]), axis=1
        ).astype(int)

        return conditions

    def add_rest_days(self, conditions: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
        """Add rest days between games.

        Args:
            conditions: Conditional features
            schedule: Full schedule data

        Returns:
            Conditions with rest days added
        """
        # Sort schedule by team and date
        if "gameday" in schedule.columns:
            schedule["gameday"] = pd.to_datetime(schedule["gameday"])
            schedule = schedule.sort_values(["home_team", "gameday"])

            # Calculate rest days for each team
            for team_col in ["home_team", "away_team"]:
                team_schedule = schedule[["game_id", team_col, "gameday"]].copy()
                team_schedule.columns = ["game_id", "team", "gameday"]

                # Calculate days since last game
                team_schedule["prev_gameday"] = team_schedule.groupby("team")["gameday"].shift(1)
                team_schedule["rest_days"] = (
                    team_schedule["gameday"] - team_schedule["prev_gameday"]
                ).dt.days

                # Fill first game of season with 7 days (standard week)
                team_schedule["rest_days"] = team_schedule["rest_days"].fillna(7)

                # Merge back to conditions
                conditions = conditions.merge(
                    team_schedule[["game_id", "team", "rest_days"]],
                    on=["game_id", "team"],
                    how="left",
                    suffixes=("", "_calc"),
                )

                # Update rest_days where calculated
                conditions["rest_days"] = conditions["rest_days_calc"].fillna(
                    conditions["rest_days"]
                )
                conditions = conditions.drop("rest_days_calc", axis=1)

        return conditions

    def add_weather_features(
        self, conditions: pd.DataFrame, weather_data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Add weather features if available.

        Args:
            conditions: Conditional features
            weather_data: Weather data (optional)

        Returns:
            Conditions with weather features added
        """
        if weather_data is not None:
            # Merge weather data
            conditions = conditions.merge(weather_data, on="game_id", how="left")

            # Fill missing weather with defaults
            weather_cols = ["temperature", "wind_speed", "humidity"]
            for col in weather_cols:
                if col in conditions.columns:
                    conditions[col] = conditions[col].fillna(conditions[col].median())
        else:
            # Add default weather features
            conditions["temperature"] = 70.0  # Default temperature
            conditions["wind_speed"] = 5.0  # Default wind speed
            conditions["humidity"] = 50.0  # Default humidity

        return conditions

    def create_feature_objects(self, conditions_df: pd.DataFrame) -> List[ConditionalFeatures]:
        """Convert DataFrame to ConditionalFeatures objects.

        Args:
            conditions_df: DataFrame with conditional features

        Returns:
            List of ConditionalFeatures objects
        """
        features_list = []

        for _, row in conditions_df.iterrows():
            features = ConditionalFeatures(
                game_id=row["game_id"],
                season=int(row["season"]),
                week=int(row["week"]),
                team=row["team"],
                opponent=row["opponent"],
                is_home=bool(row["is_home"]),
                rest_days=int(row.get("rest_days", 7)),
                opponent_strength=float(row.get("opponent_strength", 0.0)),
                division_game=bool(row.get("division_game", False)),
                conference_game=bool(row.get("conference_game", False)),
            )
            features_list.append(features)

        return features_list


def create_conditional_feature_builder() -> ConditionalFeatureBuilder:
    """Factory function to create conditional feature builder.

    Returns:
        ConditionalFeatureBuilder instance
    """
    return ConditionalFeatureBuilder()
