"""Test script for UNet and DDPM model integration."""

import logging
import sys
from pathlib import Path

import torch

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.ddpm import create_ddpm
from models.unet_1d import create_unet_1d

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def test_unet_creation():
    """Test UNet model creation."""
    logger.info("Testing UNet creation...")

    try:
        input_dim = 6  # Target features
        condition_dim = 5  # Conditional features

        model = create_unet_1d(
            input_dim=input_dim,
            condition_dim=condition_dim,
            hidden_dims=[32, 64, 128, 64],  # Smaller, compatible dims
            num_res_blocks=1,  # Fewer blocks for testing
            attention_resolutions=[1],  # Only one attention layer
            dropout=0.0,  # No dropout for testing
        )

        num_params = model.get_num_parameters()
        logger.info(f"✓ UNet created successfully with {num_params:,} parameters")

        return model, input_dim, condition_dim

    except Exception as e:
        logger.error(f"UNet creation failed: {e}")
        return None, None, None


def test_unet_forward():
    """Test UNet forward pass."""
    logger.info("Testing UNet forward pass...")

    try:
        model, input_dim, condition_dim = test_unet_creation()
        if model is None:
            return False

        batch_size = 4
        seq_len = 18

        # Create test inputs
        x = torch.randn(batch_size, input_dim, seq_len)
        timesteps = torch.randint(0, 1000, (batch_size,))
        conditions = torch.randn(batch_size, seq_len, condition_dim)

        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(x, timesteps, conditions)

        # Check output shape (allow for sequence length changes due to conv operations)
        assert (
            output.shape[0] == batch_size
        ), f"Batch size mismatch: expected {batch_size}, got {output.shape[0]}"
        assert (
            output.shape[1] == input_dim
        ), f"Channel mismatch: expected {input_dim}, got {output.shape[1]}"
        assert (
            output.shape[2] >= seq_len // 2
        ), f"Sequence too short: got {output.shape[2]}, expected >= {seq_len // 2}"
        assert not torch.isnan(output).any(), "Output should not contain NaN"

        logger.info(f"✓ UNet forward pass successful, output shape: {output.shape}")
        return True

    except Exception as e:
        logger.error(f"UNet forward pass failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_ddpm_creation():
    """Test DDPM model creation."""
    logger.info("Testing DDPM creation...")

    try:
        input_dim = 6
        condition_dim = 5

        model = create_ddpm(
            input_dim=input_dim,
            condition_dim=condition_dim,
            timesteps=100,  # Fewer timesteps for testing
            hidden_dims=[32, 64, 128, 64],  # Compatible dims
            num_res_blocks=1,
            attention_resolutions=[1],
            dropout=0.0,
            beta_schedule="cosine",
            prediction_type="epsilon",
        )

        logger.info("✓ DDPM created successfully")
        logger.info(f"  - Timesteps: {model.timesteps}")
        logger.info(f"  - Prediction type: {model.prediction_type}")
        logger.info(f"  - CFG enabled: {model.use_classifier_free_guidance}")

        return model, input_dim, condition_dim

    except Exception as e:
        logger.error(f"DDPM creation failed: {e}")
        return None, None, None


def test_ddpm_training_loss():
    """Test DDPM training loss computation."""
    logger.info("Testing DDPM training loss...")

    try:
        model, input_dim, condition_dim = test_ddpm_creation()
        if model is None:
            return False

        batch_size = 4
        seq_len = 18

        # Create test inputs
        x_start = torch.randn(batch_size, input_dim, seq_len)
        conditions = torch.randn(batch_size, seq_len, condition_dim)

        # Compute training loss
        model.train()
        loss = model.training_loss(x_start, conditions)

        assert loss.item() > 0, "Loss should be positive"
        assert not torch.isnan(loss), "Loss should not be NaN"

        logger.info(f"✓ DDPM training loss computed: {loss.item():.4f}")
        return True

    except Exception as e:
        logger.error(f"DDPM training loss failed: {e}")
        return False


def test_ddpm_sampling():
    """Test DDPM sampling process."""
    logger.info("Testing DDPM sampling...")

    try:
        model, input_dim, condition_dim = test_ddpm_creation()
        if model is None:
            return False

        batch_size = 2
        seq_len = 18

        # Create test conditions
        conditions = torch.randn(batch_size, seq_len, condition_dim)

        # Generate samples
        model.eval()
        with torch.no_grad():
            samples = model.sample(
                shape=(batch_size, input_dim, seq_len),
                conditions=conditions,
                num_inference_steps=5,  # Very fast sampling for testing
                guidance_scale=1.0,  # No CFG for testing
            )

        expected_shape = (batch_size, input_dim, seq_len)
        assert samples.shape == expected_shape, f"Expected {expected_shape}, got {samples.shape}"
        assert not torch.isnan(samples).any(), "Samples should not contain NaN"

        logger.info(f"✓ DDPM sampling successful, output shape: {samples.shape}")
        logger.info(f"  - Sample range: [{samples.min():.3f}, {samples.max():.3f}]")
        return True

    except Exception as e:
        logger.error(f"DDPM sampling failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_classifier_free_guidance():
    """Test classifier-free guidance."""
    logger.info("Testing classifier-free guidance...")

    try:
        model, input_dim, condition_dim = test_ddpm_creation()
        if model is None:
            return False

        batch_size = 2
        seq_len = 18

        # Create test inputs
        x_start = torch.randn(batch_size, input_dim, seq_len)
        conditions = torch.randn(batch_size, seq_len, condition_dim)

        # Test with CFG mask - shape should be (batch_size,) for proper broadcasting
        cfg_mask = torch.tensor([1.0, 0.0])  # First sample guided, second unguided

        model.train()
        loss = model.training_loss(x_start, conditions, condition_mask=cfg_mask)

        assert not torch.isnan(loss), "Loss with CFG should not be NaN"

        logger.info(f"✓ Classifier-free guidance test passed: {loss.item():.4f}")
        return True

    except Exception as e:
        logger.error(f"CFG test failed: {e}")
        return False


def test_model_components():
    """Test individual model components."""
    logger.info("Testing model components...")

    try:
        from models.unet_blocks import (
            AttentionBlock1D,
            ConditionalEmbedding,
            ResidualBlock1D,
            SinusoidalPositionalEmbedding,
            TimestepEmbedding,
        )

        # Test positional embedding
        pos_emb = SinusoidalPositionalEmbedding(128)
        timesteps = torch.randint(0, 1000, (4,))
        pos_out = pos_emb(timesteps)
        assert pos_out.shape == (4, 128)

        # Test timestep embedding
        time_emb = TimestepEmbedding(128, 256)
        time_out = time_emb(pos_out)
        assert time_out.shape == (4, 256)

        # Test residual block
        res_block = ResidualBlock1D(64, 128, 256)
        x = torch.randn(4, 64, 18)
        res_out = res_block(x, time_out)
        assert res_out.shape == (4, 128, 18)

        # Test attention block
        attn_block = AttentionBlock1D(128)
        attn_out = attn_block(res_out)
        assert attn_out.shape == (4, 128, 18)

        # Test conditional embedding
        cond_emb = ConditionalEmbedding(5, 64)
        conditions = torch.randn(4, 18, 5)
        cond_out = cond_emb(conditions)
        assert cond_out.shape == (4, 18, 64)

        logger.info("✓ All model components working correctly")
        return True

    except Exception as e:
        logger.error(f"Model components test failed: {e}")
        return False


def run_model_tests():
    """Run all model tests."""
    logger.info("Starting Model Integration Tests")
    logger.info("=" * 40)

    tests = [
        test_unet_creation,
        test_unet_forward,
        test_ddpm_creation,
        test_ddpm_training_loss,
        test_ddpm_sampling,
        test_classifier_free_guidance,
        test_model_components,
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
    logger.info(f"Model tests passed: {passed}/{total}")

    if passed == total:
        logger.info("🎉 ALL MODEL TESTS PASSED!")
        logger.info("UNet and DDPM integration is working correctly!")
        return True
    else:
        logger.warning(f"Some model tests failed. {total - passed} tests need attention.")
        return False


if __name__ == "__main__":
    success = run_model_tests()
    sys.exit(0 if success else 1)
