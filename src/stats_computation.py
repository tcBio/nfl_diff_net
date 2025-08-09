"""Statistics computation utilities for NFL feature engineering."""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.data_loader import NFLDataset
from src.feature_types import TeamGameStats


class StatsComputer:
    """Computes team-level statistics from NFL data."""

    def __init__(self):
        """Initialize stats computer."""
        self.logger = logging.getLogger(__name__)

    def compute_team_stats(self, pbp_data: pd.DataFrame) -> pd.DataFrame:
        """Compute team-level statistics from play-by-play data.

        Args:
            pbp_data: Play-by-play data

        Returns:
            DataFrame with team statistics by game
        """
        team_stats_list = []

        for game_id in pbp_data["game_id"].unique():
            game_data = pbp_data[pbp_data["game_id"] == game_id]

            if game_data.empty:
                continue

            # Get basic game info
            season = game_data["season"].iloc[0]
            week = game_data["week"].iloc[0]
            home_team = game_data["home_team"].iloc[0]
            away_team = game_data["away_team"].iloc[0]

            # Compute stats for each team
            for team in [home_team, away_team]:
                stats = self._compute_single_team_stats(
                    game_data, team, home_team, game_id, season, week
                )
                if stats:
                    team_stats_list.append(stats.to_dict())

        return pd.DataFrame(team_stats_list)

    def _compute_single_team_stats(
        self,
        game_data: pd.DataFrame,
        team: str,
        home_team: str,
        game_id: str,
        season: int,
        week: int,
    ) -> Optional[TeamGameStats]:
        """Compute statistics for a single team in a game.

        Args:
            game_data: Play-by-play data for the game
            team: Team to compute stats for
            home_team: Home team for the game
            game_id: Game identifier
            season: Season year
            week: Week number

        Returns:
            TeamGameStats object or None if no data
        """
        team_plays = game_data[
            (game_data["posteam"] == team) & (~game_data["play_type"].isin(["no_play", "qb_kneel"]))
        ]

        if team_plays.empty:
            return None

        # Get final scores
        final_scores = game_data.iloc[-1]
        points = (
            final_scores["total_home_score"]
            if team == home_team
            else final_scores["total_away_score"]
        )

        # Compute EPA statistics
        epa_per_play = team_plays["epa"].mean() if "epa" in team_plays.columns else 0.0
        success_rate = team_plays["success"].mean() if "success" in team_plays.columns else 0.0

        # Compute passing/rushing EPA
        passing_plays = (
            team_plays[team_plays["pass"] == 1] if "pass" in team_plays.columns else pd.DataFrame()
        )
        rushing_plays = (
            team_plays[team_plays["rush"] == 1] if "rush" in team_plays.columns else pd.DataFrame()
        )

        passing_epa = (
            passing_plays["epa"].mean()
            if not passing_plays.empty and "epa" in passing_plays.columns
            else 0.0
        )
        rushing_epa = (
            rushing_plays["epa"].mean()
            if not rushing_plays.empty and "epa" in rushing_plays.columns
            else 0.0
        )

        return TeamGameStats(
            game_id=game_id,
            season=season,
            week=week,
            team=team,
            is_home=(team == home_team),
            points=float(points) if pd.notna(points) else 0.0,
            epa_per_play=float(epa_per_play) if pd.notna(epa_per_play) else 0.0,
            success_rate=float(success_rate) if pd.notna(success_rate) else 0.0,
            total_plays=len(team_plays),
            passing_epa=float(passing_epa) if pd.notna(passing_epa) else 0.0,
            rushing_epa=float(rushing_epa) if pd.notna(rushing_epa) else 0.0,
        )

    def add_rolling_features(self, weekly_stats: pd.DataFrame, window: int = 3) -> pd.DataFrame:
        """Add rolling average features.

        Args:
            weekly_stats: Weekly team statistics
            window: Rolling window size

        Returns:
            Stats with rolling features added
        """
        # Sort by team and week
        weekly_stats = weekly_stats.sort_values(["team", "season", "week"])

        # Add rolling averages
        rolling_features = ["epa_per_play", "success_rate", "points"]

        for feature in rolling_features:
            if feature in weekly_stats.columns:
                weekly_stats[f"{feature}_rolling_{window}"] = (
                    weekly_stats.groupby(["team", "season"])[feature]
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .reset_index(0, drop=True)
                )

        return weekly_stats

    def add_opponent_adjustments(
        self, weekly_stats: pd.DataFrame, dataset: NFLDataset
    ) -> pd.DataFrame:
        """Add opponent-adjusted statistics.

        Args:
            weekly_stats: Weekly team statistics
            dataset: Full NFL dataset

        Returns:
            Stats with opponent adjustments
        """
        # Compute league averages by week
        league_averages = (
            weekly_stats.groupby(["season", "week"])[["epa_per_play", "success_rate", "points"]]
            .mean()
            .reset_index()
        )

        # Merge league averages
        weekly_stats = weekly_stats.merge(
            league_averages, on=["season", "week"], suffixes=("", "_league_avg")
        )

        # Create opponent-adjusted metrics
        for feature in ["epa_per_play", "success_rate", "points"]:
            if feature in weekly_stats.columns:
                weekly_stats[f"{feature}_adj"] = (
                    weekly_stats[feature] - weekly_stats[f"{feature}_league_avg"]
                )

        return weekly_stats

    def compute_opponent_strength(
        self, conditions: pd.DataFrame, dataset: NFLDataset
    ) -> pd.DataFrame:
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

    def fill_missing_values(self, weekly_stats: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values in weekly statistics.

        Args:
            weekly_stats: Weekly statistics with potential missing values

        Returns:
            Stats with missing values filled
        """
        # Forward fill within team-season
        numeric_cols = weekly_stats.select_dtypes(include=[np.number]).columns

        # Use modern pandas fillna method
        for col in numeric_cols:
            weekly_stats[col] = weekly_stats.groupby(["team", "season"])[col].ffill().fillna(0)

        return weekly_stats


def create_stats_computer() -> StatsComputer:
    """Factory function to create stats computer.

    Returns:
        StatsComputer instance
    """
    return StatsComputer()
