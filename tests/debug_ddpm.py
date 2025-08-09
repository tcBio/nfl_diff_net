"""Debug DDPM tensor dimension issues."""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent))

from models.ddpm import create_ddpm


def debug_ddpm_tensors():
    """Debug DDPM tensor operations step by step."""
    print("Debugging DDPM tensor operations...")

    # Create DDPM model with same config as test
    input_dim = 6
    condition_dim = 5

    model = create_ddpm(
        input_dim=input_dim,
        condition_dim=condition_dim,
        timesteps=100,
        hidden_dims=[32, 64, 128, 64],
        num_res_blocks=1,
        attention_resolutions=[1],
        dropout=0.0,
        beta_schedule="cosine",
        prediction_type="epsilon",
    )

    batch_size = 2
    seq_len = 18

    # Test basic tensor operations
    print(f"Model timesteps: {model.timesteps}")
    print(f"Beta schedule shape: {model.betas.shape}")
    print(f"Alphas cumprod shape: {model.alphas_cumprod.shape}")

    # Test q_sample (forward process)
    print("\nTesting q_sample (forward process)...")
    x_start = torch.randn(batch_size, input_dim, seq_len)
    t = torch.randint(0, model.timesteps, (batch_size,))

    print(f"x_start shape: {x_start.shape}")
    print(f"t shape: {t.shape}")
    print(f"t values: {t}")

    try:
        x_noisy = model.q_sample(x_start, t)
        print(f"✓ q_sample successful: {x_noisy.shape}")
    except Exception as e:
        print(f"❌ q_sample failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    # Test model prediction
    print("\nTesting model prediction...")
    conditions = torch.randn(batch_size, seq_len, condition_dim)

    try:
        model.eval()
        with torch.no_grad():
            pred = model.model(x_noisy, t, conditions)
        print(f"✓ Model prediction successful: {pred.shape}")
    except Exception as e:
        print(f"❌ Model prediction failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    # Test predict_start_from_noise
    print("\nTesting predict_start_from_noise...")
    try:
        x_start_pred = model.predict_start_from_noise(x_noisy, t, pred)
        print(f"✓ predict_start_from_noise successful: {x_start_pred.shape}")
    except Exception as e:
        print(f"❌ predict_start_from_noise failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    # Test q_posterior_mean_variance
    print("\nTesting q_posterior_mean_variance...")
    try:
        mean, variance = model.q_posterior_mean_variance(x_start_pred, x_noisy, t)
        print(f"✓ q_posterior_mean_variance successful: mean={mean.shape}, var={variance.shape}")
    except Exception as e:
        print(f"❌ q_posterior_mean_variance failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    # Test simple sampling step
    print("\nTesting simple sampling step...")
    try:
        x_prev = model.p_sample(x_noisy, t, conditions)
        print(f"✓ p_sample successful: {x_prev.shape}")
    except Exception as e:
        print(f"❌ p_sample failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    return True


def debug_simple_sampling():
    """Test very simple sampling."""
    print("\nTesting simple DDPM sampling...")

    input_dim = 6
    condition_dim = 5

    model = create_ddpm(
        input_dim=input_dim,
        condition_dim=condition_dim,
        timesteps=10,  # Very few timesteps
        hidden_dims=[32, 64],  # Simple model
        num_res_blocks=1,
        attention_resolutions=[],  # No attention
        dropout=0.0,
        beta_schedule="linear",
        prediction_type="epsilon",
    )

    batch_size = 1  # Single sample
    seq_len = 18

    conditions = torch.randn(batch_size, seq_len, condition_dim)

    try:
        model.eval()
        with torch.no_grad():
            samples = model.sample(
                shape=(batch_size, input_dim, seq_len),
                conditions=conditions,
                num_inference_steps=3,  # Very few steps
                guidance_scale=1.0,
            )
        print(f"✓ Simple sampling successful: {samples.shape}")
        return True
    except Exception as e:
        print(f"❌ Simple sampling failed: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success1 = debug_ddpm_tensors()
    success2 = debug_simple_sampling()

    if success1 and success2:
        print("\n🎉 All DDPM operations working!")
    else:
        print("\n❌ DDPM tensor issues found.")
