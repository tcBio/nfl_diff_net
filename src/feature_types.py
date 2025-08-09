"""Data types and containers for NFL feature engineering."""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class FeatureSet:
    """Container for engineered features."""

    # Target variables (what we want to predict)
    targets: np.ndarray  # Shape: (n_team_seasons, n_weeks, n_target_features)

    # Conditional features (known future information)
    conditions: np.ndarray  # Shape: (n_team_seasons, n_weeks, n_condition_features)

    # Metadata
    team_seasons: List[Tuple[str, int]]  # List of (team, season) pairs
    feature_names: Dict[str, List[str]]  # Names of target and condition features
    scalers: Dict[str, Union[StandardScaler, MinMaxScaler]]  # Fitted scalers

    # Masks for missing data (bye weeks, etc.)
    target_mask: np.ndarray  # Shape: (n_team_seasons, n_weeks)
    condition_mask: np.ndarray  # Shape: (n_team_seasons, n_weeks)


@dataclass
class TeamGameStats:
    """Container for team game statistics."""

    game_id: str
    season: int
    week: int
    team: str
    is_home: bool
    points: float
    epa_per_play: float
    success_rate: float
    total_plays: int
    passing_epa: float
    rushing_epa: float

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "game_id": self.game_id,
            "season": self.season,
            "week": self.week,
            "team": self.team,
            "is_home": self.is_home,
            "points": self.points,
            "epa_per_play": self.epa_per_play,
            "success_rate": self.success_rate,
            "total_plays": self.total_plays,
            "passing_epa": self.passing_epa,
            "rushing_epa": self.rushing_epa,
        }


@dataclass
class ConditionalFeatures:
    """Container for conditional features."""

    game_id: str
    season: int
    week: int
    team: str
    opponent: str
    is_home: bool
    rest_days: int
    opponent_strength: float
    division_game: bool
    conference_game: bool

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "game_id": self.game_id,
            "season": self.season,
            "week": self.week,
            "team": self.team,
            "opponent": self.opponent,
            "is_home": self.is_home,
            "rest_days": self.rest_days,
            "opponent_strength": self.opponent_strength,
            "division_game": self.division_game,
            "conference_game": self.conference_game,
        }


# NFL Division and Conference mappings
NFL_DIVISIONS = {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"],
    "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"],
    "AFC West": ["DEN", "KC", "LV", "LAC"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"],
    "NFC North": ["CHI", "DET", "GB", "MIN"],
    "NFC South": ["ATL", "CAR", "NO", "TB"],
    "NFC West": ["ARI", "LAR", "SF", "SEA"],
}

# Create team to division mapping
TEAM_TO_DIVISION = {}
for division, teams in NFL_DIVISIONS.items():
    for team in teams:
        TEAM_TO_DIVISION[team] = division

# Create team to conference mapping
TEAM_TO_CONFERENCE = {team: division[:3] for team, division in TEAM_TO_DIVISION.items()}


def get_team_division(team: str) -> str:
    """Get division for a team.

    Args:
        team: Team abbreviation

    Returns:
        Division name
    """
    return TEAM_TO_DIVISION.get(team, "Unknown")


def get_team_conference(team: str) -> str:
    """Get conference for a team.

    Args:
        team: Team abbreviation

    Returns:
        Conference name (AFC or NFC)
    """
    return TEAM_TO_CONFERENCE.get(team, "Unknown")


def is_division_game(team1: str, team2: str) -> bool:
    """Check if two teams are in the same division.

    Args:
        team1: First team abbreviation
        team2: Second team abbreviation

    Returns:
        True if teams are in same division
    """
    return get_team_division(team1) == get_team_division(team2)


def is_conference_game(team1: str, team2: str) -> bool:
    """Check if two teams are in the same conference.

    Args:
        team1: First team abbreviation
        team2: Second team abbreviation

    Returns:
        True if teams are in same conference
    """
    return get_team_conference(team1) == get_team_conference(team2)
