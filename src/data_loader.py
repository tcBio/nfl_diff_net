"""NFL data loading utilities using nfl_data_py and other open sources."""

import logging
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

try:
    import nfl_data_py as nfl
except ImportError:
    nfl = None
    logging.warning("nfl_data_py not installed. Install with: pip install nfl-data-py")

from configs.base_config import DataConfig


@dataclass
class NFLDataset:
    """Container for NFL dataset components."""

    pbp_data: pd.DataFrame
    schedule_data: pd.DataFrame
    team_stats: pd.DataFrame
    roster_data: Optional[pd.DataFrame] = None
    injury_data: Optional[pd.DataFrame] = None

    def __len__(self) -> int:
        """Return number of games in dataset."""
        return len(self.schedule_data)


class NFLDataLoader:
    """Load and preprocess NFL data from open sources."""

    def __init__(self, config: DataConfig):
        """Initialize data loader with configuration.

        Args:
            config: Data configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Create directories
        self.config.data_dir.mkdir(exist_ok=True)
        self.config.cache_dir.mkdir(exist_ok=True)

        if nfl is None:
            raise ImportError("nfl_data_py is required. Install with: pip install nfl-data-py")

    def load_play_by_play(self, seasons: List[int]) -> pd.DataFrame:
        """Load play-by-play data for specified seasons.

        Args:
            seasons: List of seasons to load

        Returns:
            DataFrame with play-by-play data
        """
        cache_file = self.config.cache_dir / f"pbp_{min(seasons)}_{max(seasons)}.parquet"

        if cache_file.exists():
            self.logger.info(f"Loading cached PBP data from {cache_file}")
            return pd.read_parquet(cache_file)

        self.logger.info(f"Downloading PBP data for seasons {seasons}")
        try:
            pbp_data = nfl.import_pbp_data(seasons, cache=False)
            if pbp_data is None or pbp_data.empty:
                raise ValueError(f"No data returned for seasons {seasons}")
        except Exception as e:
            self.logger.error(f"Failed to download PBP data: {e}")
            raise

        # Basic cleaning
        pbp_data = self._clean_pbp_data(pbp_data)

        # Cache the data
        pbp_data.to_parquet(cache_file)
        self.logger.info(f"Cached PBP data to {cache_file}")

        return pbp_data

    def load_schedule(self, seasons: List[int]) -> pd.DataFrame:
        """Load schedule data for specified seasons.

        Args:
            seasons: List of seasons to load

        Returns:
            DataFrame with schedule data
        """
        cache_file = self.config.cache_dir / f"schedule_{min(seasons)}_{max(seasons)}.parquet"

        if cache_file.exists():
            self.logger.info(f"Loading cached schedule data from {cache_file}")
            return pd.read_parquet(cache_file)

        self.logger.info(f"Downloading schedule data for seasons {seasons}")
        try:
            schedule_data = nfl.import_schedules(seasons)
            if schedule_data is None or schedule_data.empty:
                raise ValueError(f"No schedule data returned for seasons {seasons}")
        except Exception as e:
            self.logger.error(f"Failed to download schedule data: {e}")
            raise

        # Basic cleaning
        schedule_data = self._clean_schedule_data(schedule_data)

        # Cache the data
        schedule_data.to_parquet(cache_file)
        self.logger.info(f"Cached schedule data to {cache_file}")

        return schedule_data

    def load_team_stats(self, seasons: List[int]) -> pd.DataFrame:
        """Load team statistics for specified seasons.

        Args:
            seasons: List of seasons to load

        Returns:
            DataFrame with team statistics
        """
        cache_file = self.config.cache_dir / f"team_stats_{min(seasons)}_{max(seasons)}.parquet"

        if cache_file.exists():
            self.logger.info(f"Loading cached team stats from {cache_file}")
            return pd.read_parquet(cache_file)

        self.logger.info(f"Computing team stats for seasons {seasons}")

        # Load PBP data to compute team stats
        pbp_data = self.load_play_by_play(seasons)
        team_stats = self._compute_team_stats(pbp_data)

        # Cache the data
        team_stats.to_parquet(cache_file)
        self.logger.info(f"Cached team stats to {cache_file}")

        return team_stats

    def load_roster_data(self, seasons: List[int]) -> pd.DataFrame:
        """Load roster data for specified seasons.

        Args:
            seasons: List of seasons to load

        Returns:
            DataFrame with roster data
        """
        cache_file = self.config.cache_dir / f"rosters_{min(seasons)}_{max(seasons)}.parquet"

        if cache_file.exists():
            self.logger.info(f"Loading cached roster data from {cache_file}")
            return pd.read_parquet(cache_file)

        self.logger.info(f"Downloading roster data for seasons {seasons}")
        roster_data = nfl.import_rosters(seasons)

        # Cache the data
        roster_data.to_parquet(cache_file)
        self.logger.info(f"Cached roster data to {cache_file}")

        return roster_data

    def load_complete_dataset(self, seasons: Optional[List[int]] = None) -> NFLDataset:
        """Load complete NFL dataset for specified seasons.

        Args:
            seasons: List of seasons to load. If None, uses config seasons.

        Returns:
            NFLDataset object with all components
        """
        if seasons is None:
            seasons = self.config.seasons

        self.logger.info(f"Loading complete NFL dataset for seasons {seasons}")

        # Load all data components
        pbp_data = self.load_play_by_play(seasons)
        schedule_data = self.load_schedule(seasons)
        team_stats = self.load_team_stats(seasons)
        roster_data = self.load_roster_data(seasons)

        return NFLDataset(
            pbp_data=pbp_data,
            schedule_data=schedule_data,
            team_stats=team_stats,
            roster_data=roster_data,
        )
    
    def load_season_data(self, season: int) -> Optional[pd.DataFrame]:
        """Load data for a single season.
        
        Args:
            season: Season year to load
            
        Returns:
            DataFrame with season data or None if failed
        """
        try:
            self.logger.info(f"Loading data for season {season}")
            dataset = self.load_complete_dataset([season])
            
            # Combine relevant data into a single DataFrame
            season_data = dataset.team_stats.copy()
            
            # Add schedule information
            schedule_info = dataset.schedule_data[[
                'game_id', 'gameday', 'home_team', 'away_team', 'location'
            ]]
            
            season_data = season_data.merge(
                schedule_info, 
                on='game_id', 
                how='left'
            )
            
            self.logger.info(f"Loaded {len(season_data)} team-game records for season {season}")
            return season_data
            
        except Exception as e:
            self.logger.error(f"Failed to load season {season}: {e}")
            return None

    def _clean_pbp_data(self, pbp_data: pd.DataFrame) -> pd.DataFrame:
        """Clean play-by-play data.

        Args:
            pbp_data: Raw PBP data

        Returns:
            Cleaned PBP data
        """
        # Remove rows with missing essential data
        pbp_data = pbp_data.dropna(subset=["game_id", "season", "week"])

        # Convert data types
        pbp_data["season"] = pbp_data["season"].astype(int)
        pbp_data["week"] = pbp_data["week"].astype(int)

        # Filter to regular season games only
        pbp_data = pbp_data[pbp_data["season_type"] == "REG"]

        return pbp_data

    def _clean_schedule_data(self, schedule_data: pd.DataFrame) -> pd.DataFrame:
        """Clean schedule data.

        Args:
            schedule_data: Raw schedule data

        Returns:
            Cleaned schedule data
        """
        # Remove rows with missing essential data
        schedule_data = schedule_data.dropna(subset=["game_id", "season", "week"])

        # Convert data types
        schedule_data["season"] = schedule_data["season"].astype(int)
        schedule_data["week"] = schedule_data["week"].astype(int)

        # Filter to regular season games only
        schedule_data = schedule_data[schedule_data["game_type"] == "REG"]

        return schedule_data

    def _compute_team_stats(self, pbp_data: pd.DataFrame) -> pd.DataFrame:
        """Compute team-level statistics from play-by-play data.

        Args:
            pbp_data: Play-by-play data

        Returns:
            DataFrame with team statistics by game
        """
        # Group by game and team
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
                team_plays = game_data[
                    (game_data["posteam"] == team)
                    & (~game_data["play_type"].isin(["no_play", "qb_kneel"]))
                ]

                if team_plays.empty:
                    continue

                stats = {
                    "game_id": game_id,
                    "season": season,
                    "week": week,
                    "team": team,
                    "is_home": team == home_team,
                    "points": (
                        team_plays["total_home_score"].iloc[-1]
                        if team == home_team
                        else team_plays["total_away_score"].iloc[-1]
                    ),
                    "epa_per_play": team_plays["epa"].mean(),
                    "success_rate": team_plays["success"].mean(),
                    "total_plays": len(team_plays),
                    "passing_epa": team_plays[team_plays["pass"] == 1]["epa"].mean(),
                    "rushing_epa": team_plays[team_plays["rush"] == 1]["epa"].mean(),
                }

                team_stats_list.append(stats)

        return pd.DataFrame(team_stats_list)


def get_data_loader(config: DataConfig) -> NFLDataLoader:
    """Factory function to create data loader.

    Args:
        config: Data configuration

    Returns:
        Configured NFLDataLoader instance
    """
    return NFLDataLoader(config)
