"""Inference script for NFL diffusion model with visualization."""

import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import json
from datetime import datetime

from configs.base_config import Config
from models.ddpm import create_ddpm
from utils.normalization import create_normalizer
from visualization.model_outputs import create_model_output_visualizer
from visualization.training_plots import create_training_visualizer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NFLDiffusionInference:
    """Handles inference and visualization for NFL diffusion model."""
    
    def __init__(self, checkpoint_path: str, config: Optional[Config] = None):
        """Initialize inference engine.
        
        Args:
            checkpoint_path: Path to model checkpoint
            config: Configuration (will load from checkpoint if not provided)
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load checkpoint
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.config = config or self.checkpoint.get('config', Config())
        
        # Initialize model
        self.model = None
        self.normalizer = None
        
        # Create output directories
        self.output_dir = Path("artifacts/inference")
        self.samples_dir = self.output_dir / "samples"
        self.plots_dir = self.output_dir / "plots"
        
        for dir_path in [self.output_dir, self.samples_dir, self.plots_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize visualizers
        self.model_viz = create_model_output_visualizer(self.plots_dir)
        self.training_viz = create_training_visualizer(self.plots_dir)
    
    def load_model(self):
        """Load the trained model from checkpoint."""
        logger.info("Loading trained model...")
        
        # Get model dimensions from checkpoint
        model_state = self.checkpoint['model_state_dict']
        
        # Infer dimensions from model state
        # This is a simplified approach - in practice you'd store these in config
        target_dim = 8  # Default from our training
        condition_dim = 6  # Default from our training
        
        # Create model
        self.model = create_ddpm(
            input_dim=target_dim,
            condition_dim=condition_dim,
            **self.config.model.__dict__
        ).to(self.device)
        
        # Load state dict
        self.model.load_state_dict(model_state)
        self.model.eval()
        
        # Load normalizer if available
        if 'normalizer_stats' in self.checkpoint:
            self.normalizer = create_normalizer(self.config.data.normalization_method)
            self.normalizer.stats = self.checkpoint['normalizer_stats']
            logger.info("Loaded normalizer from checkpoint")
        
        logger.info("Model loaded successfully")
    
    def generate_samples(
        self,
        conditions: torch.Tensor,
        num_samples: int = 10,
        guidance_scale: float = 1.5
    ) -> torch.Tensor:
        """Generate samples from the diffusion model.
        
        Args:
            conditions: Conditional features, shape (batch_size, seq_len, condition_dim)
            num_samples: Number of samples to generate per condition
            guidance_scale: Classifier-free guidance scale
            
        Returns:
            Generated samples, shape (batch_size * num_samples, target_dim, seq_len)
        """
        logger.info(f"Generating {num_samples} samples...")
        
        batch_size, seq_len, condition_dim = conditions.shape
        target_dim = 8  # From our model configuration
        
        # Repeat conditions for multiple samples
        conditions_expanded = conditions.repeat_interleave(num_samples, dim=0)
        
        with torch.no_grad():
            # Generate samples using DDPM sampling
            samples = self.model.sample(
                shape=(batch_size * num_samples, target_dim, seq_len),
                conditions=conditions_expanded,
                num_inference_steps=self.config.inference.num_inference_steps,
                guidance_scale=guidance_scale
            )
        
        logger.info("Sample generation completed")
        return samples
    
    def create_mock_conditions(self, batch_size: int = 4) -> torch.Tensor:
        """Create mock conditional features for demonstration.
        
        Args:
            batch_size: Number of condition sets to create
            
        Returns:
            Mock conditions tensor
        """
        seq_len = self.config.data.window_size
        condition_dim = 6
        
        # Create realistic-looking conditions
        conditions = torch.randn(batch_size, seq_len, condition_dim)
        
        # Add some structure (e.g., home field advantage, opponent strength trends)
        conditions[:, :, 0] = torch.randint(0, 2, (batch_size, seq_len)).float()  # Home/away
        conditions[:, :, 1] = torch.randn(batch_size, seq_len) * 0.5  # Opponent strength
        conditions[:, :, 2] = torch.randint(4, 10, (batch_size, seq_len)).float()  # Rest days
        
        return conditions.to(self.device)
    
    def visualize_training_progress(self):
        """Create visualizations of training progress."""
        logger.info("Creating training progress visualizations...")
        
        if 'training_history' in self.checkpoint:
            training_history = self.checkpoint['training_history']
            
            # Training curves
            self.training_viz.plot_training_curves(
                training_history,
                save_name="training_curves"
            )
            
            # Training dashboard
            self.training_viz.create_training_dashboard(
                training_history,
                model=self.model,
                save_name="training_dashboard"
            )
            
            logger.info("Training visualizations saved")
        else:
            logger.warning("No training history found in checkpoint")
    
    def demonstrate_forecasting(self):
        """Demonstrate the forecasting capabilities with visualizations."""
        logger.info("Demonstrating forecasting capabilities...")
        
        # Create mock conditions for different teams
        team_names = ['KC', 'BUF', 'SF', 'PHI']
        conditions = self.create_mock_conditions(len(team_names))
        
        # Generate samples
        samples = self.generate_samples(
            conditions,
            num_samples=self.config.inference.num_samples,
            guidance_scale=self.config.inference.guidance_scale
        )
        
        # Denormalize if normalizer is available
        if self.normalizer is not None:
            samples_np = samples.cpu().numpy()
            samples_denorm = self.normalizer.inverse_transform(samples_np, key="targets")
        else:
            samples_denorm = samples.cpu().numpy()
        
        # Feature names for visualization
        feature_names = [
            'Points Scored', 'Points Allowed', 'Total Yards', 
            'Passing Yards', 'Rushing Yards', 'Turnovers',
            'Third Down %', 'Red Zone %'
        ]
        
        # Create visualizations for each team
        for i, team in enumerate(team_names):
            # Get samples for this team
            team_samples = samples_denorm[i::len(team_names)]  # Every 4th sample
            
            # Create uncertainty plots for key features
            for j, feature in enumerate(feature_names[:3]):  # Top 3 features
                self.model_viz.plot_uncertainty_bands(
                    team_samples[:, j, :],
                    team_name=team,
                    feature_name=feature,
                    save_name=f"{team}_{feature.replace(' ', '_').lower()}_uncertainty"
                )
        
        # Create team comparison
        team_forecasts = {}
        for i, team in enumerate(team_names):
            team_samples = samples_denorm[i::len(team_names)]
            team_mean = np.mean(team_samples, axis=0)
            
            team_forecasts[team] = {
                feature: team_mean[j, :] for j, feature in enumerate(feature_names)
            }
        
        # Create forecast summary
        self.model_viz.create_forecast_summary(
            team_forecasts,
            save_name="forecast_summary_dashboard"
        )
        
        # Save sample data
        samples_data = {
            'teams': team_names,
            'features': feature_names,
            'samples': samples_denorm.tolist(),
            'config': self.config.__dict__,
            'timestamp': datetime.now().isoformat()
        }
        
        samples_file = self.samples_dir / "generated_samples.json"
        with open(samples_file, 'w') as f:
            json.dump(samples_data, f, indent=2)
        
        logger.info(f"Forecasting demonstration completed. Results saved to {self.output_dir}")
    
    def analyze_model_performance(self):
        """Analyze and visualize model performance metrics."""
        logger.info("Analyzing model performance...")
        
        # Model capacity analysis
        if self.model is not None:
            self.training_viz.plot_model_capacity(
                self.model,
                save_name="model_architecture"
            )
        
        # Feature importance (mock for demonstration)
        feature_importance = {
            'Opponent Strength': 0.25,
            'Home Field Advantage': 0.20,
            'Rest Days': 0.15,
            'Weather': 0.12,
            'Division Game': 0.10,
            'Season Trend': 0.08,
            'Injury Report': 0.06,
            'Coach Experience': 0.04
        }
        
        self.model_viz.plot_feature_importance(
            feature_importance,
            title="NFL Diffusion Model Feature Importance",
            save_name="feature_importance"
        )
        
        logger.info("Performance analysis completed")
    
    def run_full_inference(self):
        """Run complete inference pipeline with all visualizations."""
        logger.info("Starting full inference pipeline...")
        
        # Load model
        self.load_model()
        
        # Create training visualizations
        self.visualize_training_progress()
        
        # Demonstrate forecasting
        self.demonstrate_forecasting()
        
        # Analyze performance
        self.analyze_model_performance()
        
        logger.info(f"Full inference pipeline completed! Check {self.output_dir} for results.")


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='NFL Diffusion Model Inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to generate')
    parser.add_argument('--guidance-scale', type=float, default=1.5, help='Guidance scale')
    parser.add_argument('--output-dir', type=str, default='artifacts/inference', help='Output directory')
    
    args = parser.parse_args()
    
    # Check if checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return
    
    # Create config with inference parameters
    config = Config()
    config.inference.num_samples = args.num_samples
    config.inference.guidance_scale = args.guidance_scale
    config.inference.output_dir = Path(args.output_dir)
    
    # Run inference
    inference_engine = NFLDiffusionInference(args.checkpoint, config)
    inference_engine.run_full_inference()


if __name__ == "__main__":
    main()
