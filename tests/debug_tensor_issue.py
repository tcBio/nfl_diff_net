"""Debug specific tensor dimension issues in UNet."""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent))

from models.unet_1d import create_unet_1d


def debug_tensor_dimensions():
    """Debug the exact tensor dimension issue."""
    print("Debugging tensor dimensions...")

    # Use exact same config as test
    input_dim = 6
    condition_dim = 5

    model = create_unet_1d(
        input_dim=input_dim,
        condition_dim=condition_dim,
        hidden_dims=[32, 64, 128, 64],
        num_res_blocks=1,
        attention_resolutions=[1],
        dropout=0.0,
    )

    batch_size = 4  # Same as failing test
    seq_len = 18

    x = torch.randn(batch_size, input_dim, seq_len)
    timesteps = torch.randint(0, 1000, (batch_size,))
    conditions = torch.randn(batch_size, seq_len, condition_dim)

    print("Input tensor shapes:")
    print(f"  x: {x.shape}")
    print(f"  timesteps: {timesteps.shape}")
    print(f"  conditions: {conditions.shape}")

    try:
        # Test step by step
        print("\nTesting timestep embedding...")
        timestep_emb = model.timestep_embedding(timesteps)
        timestep_emb = model.timestep_mlp(timestep_emb)
        print(f"  timestep_emb: {timestep_emb.shape}")

        print("\nTesting condition embedding...")
        cond_emb = model.condition_embedding(conditions)
        print(f"  cond_emb: {cond_emb.shape}")

        print("\nTesting condition projection...")
        cond_emb_t = cond_emb.transpose(1, 2)
        print(f"  cond_emb transposed: {cond_emb_t.shape}")

        cond_emb_proj = model.condition_proj(cond_emb_t)
        print(f"  cond_emb projected: {cond_emb_proj.shape}")

        print("\nTesting input projection...")
        h = model.input_proj(x)
        print(f"  h after input_proj: {h.shape}")

        print("\nTesting condition addition...")
        h_combined = h + cond_emb_proj
        print(f"  h after adding conditions: {h_combined.shape}")

        print("\n✓ All tensor operations successful!")

        # Now test full forward pass
        print("\nTesting full forward pass...")
        model.eval()
        with torch.no_grad():
            output = model(x, timesteps, conditions)
        print(f"✓ Full forward pass successful: {output.shape}")

        return True

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = debug_tensor_dimensions()
    if success:
        print("\n🎉 All tensor operations working correctly!")
    else:
        print("\n❌ Tensor dimension issues found.")
