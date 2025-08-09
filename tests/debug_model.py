"""Debug script to isolate UNet tensor issues."""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent))

from models.unet_1d import create_unet_1d


def debug_unet_shapes():
    """Debug UNet tensor shapes step by step."""
    print("Debugging UNet tensor shapes...")

    # Create model
    input_dim = 6
    condition_dim = 5
    model = create_unet_1d(
        input_dim=input_dim, condition_dim=condition_dim, hidden_dims=[64, 128, 256, 128]
    )

    batch_size = 4
    seq_len = 18

    # Create inputs
    x = torch.randn(batch_size, input_dim, seq_len)
    timesteps = torch.randint(0, 1000, (batch_size,))
    conditions = torch.randn(batch_size, seq_len, condition_dim)

    print("Input shapes:")
    print(f"  x: {x.shape}")
    print(f"  timesteps: {timesteps.shape}")
    print(f"  conditions: {conditions.shape}")

    # Test timestep embedding
    timestep_emb = model.timestep_embedding(timesteps)
    timestep_emb = model.timestep_mlp(timestep_emb)
    print(f"  timestep_emb: {timestep_emb.shape}")

    # Test condition embedding
    cond_emb = model.condition_embedding(conditions)
    print(f"  cond_emb: {cond_emb.shape}")

    # Test condition projection
    cond_emb_transposed = cond_emb.transpose(1, 2)
    print(f"  cond_emb_transposed: {cond_emb_transposed.shape}")

    try:
        cond_emb_proj = model.condition_proj(cond_emb_transposed)
        print(f"  cond_emb_proj: {cond_emb_proj.shape}")
    except Exception as e:
        print(f"  ERROR in condition projection: {e}")
        return False

    # Test input projection
    h = model.input_proj(x)
    print(f"  h after input_proj: {h.shape}")

    # Test adding conditions
    try:
        h = h + cond_emb_proj
        print(f"  h after adding conditions: {h.shape}")
    except Exception as e:
        print(f"  ERROR adding conditions: {e}")
        return False

    print("✓ Basic tensor operations working")
    return True


def debug_simple_forward():
    """Test a simplified forward pass."""
    print("\nTesting simplified forward pass...")

    # Create smaller model for debugging
    input_dim = 6
    condition_dim = 5

    model = create_unet_1d(
        input_dim=input_dim,
        condition_dim=condition_dim,
        hidden_dims=[32, 64],  # Smaller model
        num_res_blocks=1,
        attention_resolutions=[],  # No attention for debugging
    )

    batch_size = 2
    seq_len = 18

    x = torch.randn(batch_size, input_dim, seq_len)
    timesteps = torch.randint(0, 1000, (batch_size,))
    conditions = torch.randn(batch_size, seq_len, condition_dim)

    try:
        model.eval()
        with torch.no_grad():
            output = model(x, timesteps, conditions)
        print(f"✓ Simplified forward pass successful: {output.shape}")
        return True
    except Exception as e:
        print(f"ERROR in simplified forward pass: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success1 = debug_unet_shapes()
    success2 = debug_simple_forward()

    if success1 and success2:
        print("\n🎉 Debug tests passed! UNet basic operations working.")
    else:
        print("\n❌ Debug tests failed. Need to fix tensor issues.")
