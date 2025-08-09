"""Tests for NFL data loader."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from configs.base_config import DataConfig
from src.data_loader import NFLDataLoader, NFLDataset, get_data_loader


class TestNFLDataLoader:
    """Test cases for NFLDataLoader."""

    def setup_method(self):
        """Set up test fixtures."""
        self.config = DataConfig()
        self.config.data_dir = Path("test_data")
        self.config.cache_dir = Path("test_data/cache")
        self.config.seasons = [2020, 2021]

    @patch("src.data_loader.nfl")
    def test_load_play_by_play(self, mock_nfl):
        """Test loading play-by-play data."""
        # Mock nfl_data_py
        mock_pbp_data = pd.DataFrame(
            {
                "game_id": ["2020_01_BUF_NYJ", "2020_01_BUF_NYJ"],
                "season": [2020, 2020],
                "week": [1, 1],
                "season_type": ["REG", "REG"],
                "home_team": ["NYJ", "NYJ"],
                "away_team": ["BUF", "BUF"],
                "posteam": ["BUF", "NYJ"],
                "play_type": ["pass", "rush"],
            }
        )
        mock_nfl.import_pbp_data.return_value = mock_pbp_data

        loader = NFLDataLoader(self.config)
        result = loader.load_play_by_play([2020])

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert "game_id" in result.columns
        mock_nfl.import_pbp_data.assert_called_once_with([2020], cache=True)

    @patch("src.data_loader.nfl")
    def test_load_schedule(self, mock_nfl):
        """Test loading schedule data."""
        mock_schedule_data = pd.DataFrame(
            {
                "game_id": ["2020_01_BUF_NYJ"],
                "season": [2020],
                "week": [1],
                "game_type": ["REG"],
                "home_team": ["NYJ"],
                "away_team": ["BUF"],
            }
        )
        mock_nfl.import_schedules.return_value = mock_schedule_data

        loader = NFLDataLoader(self.config)
        result = loader.load_schedule([2020])

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
        assert "game_id" in result.columns
        mock_nfl.import_schedules.assert_called_once_with([2020])

    def test_clean_pbp_data(self):
        """Test PBP data cleaning."""
        raw_data = pd.DataFrame(
            {
                "game_id": ["2020_01_BUF_NYJ", "2020_01_BUF_NYJ", None],
                "season": [2020, 2020, 2020],
                "week": [1, 1, 1],
                "season_type": ["REG", "POST", "REG"],
                "play_type": ["pass", "rush", "pass"],
            }
        )

        loader = NFLDataLoader(self.config)
        cleaned = loader._clean_pbp_data(raw_data)

        # Should remove rows with missing game_id and non-regular season
        assert len(cleaned) == 1
        assert cleaned["season_type"].iloc[0] == "REG"

    def test_clean_schedule_data(self):
        """Test schedule data cleaning."""
        raw_data = pd.DataFrame(
            {
                "game_id": ["2020_01_BUF_NYJ", "2020_01_BUF_NYJ", None],
                "season": [2020, 2020, 2020],
                "week": [1, 1, 1],
                "game_type": ["REG", "POST", "REG"],
            }
        )

        loader = NFLDataLoader(self.config)
        cleaned = loader._clean_schedule_data(raw_data)

        # Should remove rows with missing game_id and non-regular season
        assert len(cleaned) == 1
        assert cleaned["game_type"].iloc[0] == "REG"

    def test_compute_team_stats(self):
        """Test team statistics computation."""
        pbp_data = pd.DataFrame(
            {
                "game_id": ["2020_01_BUF_NYJ"] * 4,
                "season": [2020] * 4,
                "week": [1] * 4,
                "home_team": ["NYJ"] * 4,
                "away_team": ["BUF"] * 4,
                "posteam": ["BUF", "BUF", "NYJ", "NYJ"],
                "play_type": ["pass", "rush", "pass", "rush"],
                "epa": [0.5, 0.2, -0.3, 0.1],
                "success": [1, 0, 0, 1],
                "pass": [1, 0, 1, 0],
                "rush": [0, 1, 0, 1],
                "total_home_score": [14] * 4,
                "total_away_score": [21] * 4,
            }
        )

        loader = NFLDataLoader(self.config)
        team_stats = loader._compute_team_stats(pbp_data)

        assert isinstance(team_stats, pd.DataFrame)
        assert len(team_stats) == 2  # One row per team
        assert "epa_per_play" in team_stats.columns
        assert "success_rate" in team_stats.columns

        # Check BUF stats
        buf_stats = team_stats[team_stats["team"] == "BUF"].iloc[0]
        assert buf_stats["points"] == 21
        assert buf_stats["is_home"] == False
        assert buf_stats["epa_per_play"] == 0.35  # (0.5 + 0.2) / 2


class TestNFLDataset:
    """Test cases for NFLDataset."""

    def test_dataset_creation(self):
        """Test dataset creation."""
        pbp_data = pd.DataFrame({"col1": [1, 2, 3]})
        schedule_data = pd.DataFrame({"game_id": ["game1", "game2"]})
        team_stats = pd.DataFrame({"team": ["BUF", "NYJ"]})

        dataset = NFLDataset(pbp_data=pbp_data, schedule_data=schedule_data, team_stats=team_stats)

        assert len(dataset) == 2  # Based on schedule_data length
        assert dataset.pbp_data is not None
        assert dataset.schedule_data is not None
        assert dataset.team_stats is not None


def test_get_data_loader():
    """Test data loader factory function."""
    config = DataConfig()
    loader = get_data_loader(config)

    assert isinstance(loader, NFLDataLoader)
    assert loader.config == config
