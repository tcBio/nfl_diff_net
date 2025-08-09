"""Download and cache NFL data for training."""

import logging
import argparse
from pathlib import Path
from typing import List

from configs.base_config import Config
from src.data_loader import get_data_loader

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def download_seasons_data(seasons: List[int], data_dir: str = "data"):
    """Download and cache NFL data for specified seasons.
    
    Args:
        seasons: List of seasons to download
        data_dir: Directory to store data
    """
    logger.info(f"Starting download for seasons: {seasons}")
    
    # Create config
    config = Config()
    config.data.data_dir = Path(data_dir)
    config.data.cache_dir = Path(data_dir) / "cache"
    
    # Create directories
    config.data.data_dir.mkdir(exist_ok=True)
    config.data.cache_dir.mkdir(exist_ok=True)
    
    # Initialize data loader
    try:
        data_loader = get_data_loader(config.data)
        logger.info("Data loader initialized successfully")
    except ImportError as e:
        logger.error(f"Failed to initialize data loader: {e}")
        logger.info("Please install nfl-data-py: pip install nfl-data-py")
        return False
    
    success_count = 0
    
    for season in seasons:
        try:
            logger.info(f"Downloading data for season {season}...")
            
            # Download play-by-play data
            logger.info("  - Play-by-play data...")
            pbp_data = data_loader.load_play_by_play([season])
            logger.info(f"    Downloaded {len(pbp_data)} play-by-play records")
            
            # Download schedule data
            logger.info("  - Schedule data...")
            schedule_data = data_loader.load_schedule([season])
            logger.info(f"    Downloaded {len(schedule_data)} games")
            
            # Download team stats
            logger.info("  - Team statistics...")
            team_stats = data_loader.load_team_stats([season])
            logger.info(f"    Computed {len(team_stats)} team-game records")
            
            # Download roster data
            logger.info("  - Roster data...")
            roster_data = data_loader.load_roster_data([season])
            logger.info(f"    Downloaded {len(roster_data)} roster records")
            
            success_count += 1
            logger.info(f"✓ Successfully downloaded season {season}")
            
        except Exception as e:
            logger.error(f"✗ Failed to download season {season}: {e}")
            continue
    
    logger.info(f"Download completed: {success_count}/{len(seasons)} seasons successful")
    return success_count > 0


def verify_data_availability(seasons: List[int], data_dir: str = "data"):
    """Verify that data is available for specified seasons.
    
    Args:
        seasons: List of seasons to verify
        data_dir: Directory containing data
    """
    logger.info(f"Verifying data availability for seasons: {seasons}")
    
    cache_dir = Path(data_dir) / "cache"
    
    if not cache_dir.exists():
        logger.warning(f"Cache directory does not exist: {cache_dir}")
        return False
    
    available_seasons = []
    missing_seasons = []
    
    for season in seasons:
        # Check for key cache files
        pbp_file = cache_dir / f"pbp_{season}_{season}.parquet"
        schedule_file = cache_dir / f"schedule_{season}_{season}.parquet"
        team_stats_file = cache_dir / f"team_stats_{season}_{season}.parquet"
        
        if pbp_file.exists() and schedule_file.exists() and team_stats_file.exists():
            available_seasons.append(season)
            logger.info(f"✓ Season {season}: Data available")
        else:
            missing_seasons.append(season)
            logger.warning(f"✗ Season {season}: Data missing")
    
    logger.info(f"Data verification complete:")
    logger.info(f"  Available: {available_seasons}")
    logger.info(f"  Missing: {missing_seasons}")
    
    return len(missing_seasons) == 0


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Download NFL Data')
    parser.add_argument('--seasons', nargs='+', type=int, 
                       default=[2020, 2021, 2022, 2023], 
                       help='Seasons to download')
    parser.add_argument('--data-dir', type=str, default='data', 
                       help='Data directory')
    parser.add_argument('--verify-only', action='store_true',
                       help='Only verify data availability, do not download')
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_data_availability(args.seasons, args.data_dir)
    else:
        # First verify what's already available
        logger.info("Checking existing data...")
        verify_data_availability(args.seasons, args.data_dir)
        
        # Download missing data
        logger.info("Starting download process...")
        success = download_seasons_data(args.seasons, args.data_dir)
        
        if success:
            logger.info("Download completed successfully!")
            logger.info("You can now run training with real NFL data.")
        else:
            logger.error("Download failed. Please check your internet connection and try again.")


if __name__ == "__main__":
    main()
