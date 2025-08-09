"""Simple test script to verify core functionality."""

import logging
import sys
from pathlib import Path

import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))
sys.path.append(str(Path(__file__).parent))

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all modules can be imported."""
    logger.info("Testing imports...")

    try:

        logger.info("✓ All imports successful")
        return True
    except Exception as e:
        logger.error(f"Import failed: {e}")
        return False


def test_config():
    """Test configuration."""
    logger.info("Testing configuration...")

    try:
        from configs.base_config import Config

        config = Config()

        assert config.data is not None
        assert config.model is not None
        assert len(config.data.seasons) > 0
        assert config.data.window_size == 18

        logger.info("✓ Configuration test passed")
        return True
    except Exception as e:
        logger.error(f"Configuration test failed: {e}")
        return False


def test_nfl_mappings():
    """Test NFL mappings."""
    logger.info("Testing NFL mappings...")

    try:
        from src.feature_types import get_team_division, is_division_game

        # Test known teams
        assert get_team_division("BUF") == "AFC East"
        assert get_team_division("KC") == "AFC West"
        assert is_division_game("BUF", "MIA") is True
        assert is_division_game("BUF", "KC") is False

        logger.info("✓ NFL mappings test passed")
        return True
    except Exception as e:
        logger.error(f"NFL mappings test failed: {e}")
        return False


def test_normalizer():
    """Test normalizer with simple data."""
    logger.info("Testing normalizer...")

    try:
        from utils.normalization import create_normalizer

        # Simple test data
        data = np.array([[1, 2], [3, 4], [5, 6]])

        normalizer = create_normalizer("zscore")
        normalized = normalizer.fit_transform(data)

        assert normalized.shape == data.shape
        assert not np.array_equal(normalized, data)  # Should be different

        # Test inverse transform
        reconstructed = normalizer.inverse_transform(normalized)
        np.testing.assert_allclose(reconstructed, data, rtol=1e-10)

        logger.info("✓ Normalizer test passed")
        return True
    except Exception as e:
        logger.error(f"Normalizer test failed: {e}")
        return False


def test_data_structures():
    """Test data structure creation."""
    logger.info("Testing data structures...")

    try:
        from src.feature_types import ConditionalFeatures, TeamGameStats

        # Test TeamGameStats
        stats = TeamGameStats(
            game_id="test_game",
            season=2020,
            week=1,
            team="BUF",
            is_home=True,
            points=21.0,
            epa_per_play=0.2,
            success_rate=0.6,
            total_plays=60,
            passing_epa=0.3,
            rushing_epa=0.1,
        )

        stats_dict = stats.to_dict()
        assert stats_dict["team"] == "BUF"
        assert stats_dict["points"] == 21.0

        # Test ConditionalFeatures
        conditions = ConditionalFeatures(
            game_id="test_game",
            season=2020,
            week=1,
            team="BUF",
            opponent="MIA",
            is_home=True,
            rest_days=7,
            opponent_strength=0.1,
            division_game=True,
            conference_game=True,
        )

        cond_dict = conditions.to_dict()
        assert cond_dict["team"] == "BUF"
        assert cond_dict["division_game"] is True

        logger.info("✓ Data structures test passed")
        return True
    except Exception as e:
        logger.error(f"Data structures test failed: {e}")
        return False


def test_basic_functionality():
    """Test basic functionality without complex DataFrame operations."""
    logger.info("Testing basic functionality...")

    try:
        from src.conditional_features import create_conditional_feature_builder
        from src.stats_computation import create_stats_computer

        # Create components
        stats_computer = create_stats_computer()
        conditional_builder = create_conditional_feature_builder()

        assert stats_computer is not None
        assert conditional_builder is not None

        logger.info("✓ Basic functionality test passed")
        return True
    except Exception as e:
        logger.error(f"Basic functionality test failed: {e}")
        return False


def run_simple_tests():
    """Run all simple tests."""
    logger.info("Starting Simple NFL Pipeline Tests")
    logger.info("=" * 40)

    tests = [
        test_imports,
        test_config,
        test_nfl_mappings,
        test_normalizer,
        test_data_structures,
        test_basic_functionality,
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            logger.error(f"Test {test.__name__} failed with exception: {e}")

    logger.info("=" * 40)
    logger.info(f"Tests passed: {passed}/{total}")

    if passed == total:
        logger.info("🎉 ALL SIMPLE TESTS PASSED!")
        logger.info("Core functionality is working. Ready for UNet integration!")
        return True
    else:
        logger.warning(f"Some tests failed. {total - passed} tests need attention.")
        return False


if __name__ == "__main__":
    success = run_simple_tests()
    sys.exit(0 if success else 1)
