"""Demonstration script for NFL diffusion model visualizations."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import json
from datetime import datetime

from visualization.model_outputs import create_model_output_visualizer
from visualization.training_plots import create_training_visualizer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_mock_training_history():
    """Create mock training history for demonstration."""
    epochs = list(range(1, 21))  # 20 epochs
    
    # Simulate realistic training curves
    base_train_loss = 1.2
    base_val_loss = 1.3
    
    training_history = []
    for epoch in epochs:
        # Simulate decreasing loss with some noise
        train_loss = base_train_loss * np.exp(-epoch * 0.1) + np.random.normal(0, 0.02)
        val_loss = base_val_loss * np.exp(-epoch * 0.08) + np.random.normal(0, 0.03)
        
        # Add some overfitting in later epochs
        if epoch > 15:
            val_loss += (epoch - 15) * 0.01
        
        learning_rate = 1e-4 * (0.95 ** epoch)  # Decay
        
        training_history.append({
            'epoch': epoch,
            'train_loss': max(0.1, train_loss),  # Ensure positive
            'val_loss': max(0.1, val_loss),
            'learning_rate': learning_rate
        })
    
    return training_history


def create_mock_forecasts():
    """Create mock NFL team forecasts for demonstration."""
    teams = ['KC', 'BUF', 'SF', 'PHI', 'DAL', 'NE', 'GB', 'PIT']
    features = [
        'Points Scored', 'Points Allowed', 'Total Yards', 
        'Passing Yards', 'Rushing Yards', 'Turnovers',
        'Third Down %', 'Red Zone %'
    ]
    weeks = 18
    
    forecasts = {}
    actual_stats = {}
    
    for team in teams:
        team_forecasts = {}
        team_actuals = {}
        
        for feature in features:
            # Create realistic-looking forecasts
            base_value = np.random.uniform(20, 35) if 'Points' in feature else np.random.uniform(300, 400)
            if '%' in feature:
                base_value = np.random.uniform(0.3, 0.8)
            elif feature == 'Turnovers':
                base_value = np.random.uniform(1, 3)
            
            # Add seasonal trend
            trend = np.linspace(-0.1, 0.1, weeks) * base_value
            noise = np.random.normal(0, 0.1 * base_value, weeks)
            
            forecast = base_value + trend + noise
            actual = forecast + np.random.normal(0, 0.05 * base_value, weeks)
            
            team_forecasts[feature] = forecast
            team_actuals[feature] = actual
        
        forecasts[team] = team_forecasts
        actual_stats[team] = team_actuals
    
    return forecasts, actual_stats


def create_mock_uncertainty_samples(n_samples=100, n_weeks=18):
    """Create mock uncertainty samples for demonstration."""
    # Simulate points scored with uncertainty
    base_trend = np.linspace(24, 28, n_weeks)  # Seasonal improvement
    
    samples = []
    for _ in range(n_samples):
        # Add individual sample variation
        sample = base_trend + np.random.normal(0, 2, n_weeks)
        sample += np.cumsum(np.random.normal(0, 0.5, n_weeks))  # Random walk component
        samples.append(sample)
    
    return np.array(samples)


def demonstrate_training_visualizations():
    """Demonstrate training visualization capabilities."""
    logger.info("Creating training visualizations...")
    
    # Create visualizer
    training_viz = create_training_visualizer()
    
    # Create mock training history
    training_history = create_mock_training_history()
    
    # Plot training curves
    fig1 = training_viz.plot_training_curves(
        training_history,
        save_name="demo_training_curves"
    )
    plt.show()
    
    # Create training dashboard
    fig2 = training_viz.create_training_dashboard(
        training_history,
        save_name="demo_training_dashboard"
    )
    plt.show()
    
    # Plot loss distribution
    all_losses = [entry['train_loss'] for entry in training_history] + \
                 [entry['val_loss'] for entry in training_history]
    
    fig3 = training_viz.plot_loss_distribution(
        all_losses,
        title="Training Loss Distribution",
        save_name="demo_loss_distribution"
    )
    plt.show()
    
    logger.info("Training visualizations completed")


def demonstrate_forecast_visualizations():
    """Demonstrate forecast visualization capabilities."""
    logger.info("Creating forecast visualizations...")
    
    # Create visualizer
    model_viz = create_model_output_visualizer()
    
    # Create mock forecasts
    forecasts, actual_stats = create_mock_forecasts()
    
    # Demonstrate forecast comparison for a specific team
    team = 'KC'
    feature_names = list(forecasts[team].keys())
    
    # Convert to numpy arrays for visualization
    actual_array = np.array([actual_stats[team][f] for f in feature_names])
    predicted_array = np.array([forecasts[team][f] for f in feature_names])
    
    fig1 = model_viz.plot_forecast_comparison(
        actual_array,
        predicted_array,
        team_name=team,
        season=2024,
        feature_names=feature_names,
        save_name=f"demo_{team}_forecast_comparison"
    )
    plt.show()
    
    # Demonstrate uncertainty visualization
    uncertainty_samples = create_mock_uncertainty_samples()
    
    fig2 = model_viz.plot_uncertainty_bands(
        uncertainty_samples,
        team_name=team,
        feature_name="Points Scored",
        actual_values=actual_stats[team]["Points Scored"],
        save_name=f"demo_{team}_uncertainty"
    )
    plt.show()
    
    # Demonstrate feature importance
    feature_importance = {
        'Opponent Strength': 0.25,
        'Home Field Advantage': 0.20,
        'Rest Days': 0.15,
        'Weather Conditions': 0.12,
        'Division Rivalry': 0.10,
        'Season Momentum': 0.08,
        'Injury Impact': 0.06,
        'Coaching Strategy': 0.04
    }
    
    fig3 = model_viz.plot_feature_importance(
        feature_importance,
        title="NFL Diffusion Model Feature Importance",
        save_name="demo_feature_importance"
    )
    plt.show()
    
    # Demonstrate team rankings
    week = 10
    team_stats_week = {}
    for team in forecasts.keys():
        team_stats_week[team] = {
            'Points Scored': forecasts[team]['Points Scored'][week-1]
        }
    
    fig4 = model_viz.plot_team_rankings(
        team_stats_week,
        metric='Points Scored',
        week=week,
        save_name=f"demo_team_rankings_week_{week}"
    )
    plt.show()
    
    # Demonstrate forecast summary dashboard
    fig5 = model_viz.create_forecast_summary(
        forecasts,
        actual_stats=actual_stats,
        save_name="demo_forecast_summary"
    )
    plt.show()
    
    logger.info("Forecast visualizations completed")


def demonstrate_seasonal_trends():
    """Demonstrate seasonal trend visualizations."""
    logger.info("Creating seasonal trend visualizations...")
    
    model_viz = create_model_output_visualizer()
    
    # Create multi-season data for trend analysis
    seasons = [2020, 2021, 2022, 2023]
    teams = ['KC', 'BUF', 'SF', 'PHI']
    
    team_seasonal_data = {}
    for team in teams:
        # Simulate seasonal performance with realistic trends
        base_performance = np.random.uniform(25, 30)  # Points per game
        seasonal_trend = np.random.uniform(-0.5, 1.0)  # Year-over-year change
        
        team_data = []
        for i, season in enumerate(seasons):
            season_avg = base_performance + (seasonal_trend * i) + np.random.normal(0, 1)
            team_data.append(max(15, season_avg))  # Ensure realistic minimum
        
        team_seasonal_data[team] = np.array(team_data)
    
    fig = model_viz.plot_seasonal_trends(
        team_seasonal_data,
        feature_name="Points Per Game",
        seasons=seasons,
        save_name="demo_seasonal_trends"
    )
    plt.show()
    
    logger.info("Seasonal trend visualizations completed")


def save_demo_results():
    """Save demonstration results and metadata."""
    logger.info("Saving demonstration results...")
    
    # Create results summary
    results_summary = {
        'demonstration_date': datetime.now().isoformat(),
        'visualizations_created': [
            'Training curves and dashboard',
            'Loss distribution analysis',
            'Forecast vs actual comparisons',
            'Uncertainty quantification',
            'Feature importance analysis',
            'Team performance rankings',
            'Seasonal trend analysis',
            'Comprehensive forecast summary'
        ],
        'key_features': [
            'Real-time training monitoring',
            'Multi-team forecast comparison',
            'Uncertainty quantification with confidence intervals',
            'NFL-specific color schemes and styling',
            'Interactive dashboard layouts',
            'Statistical analysis integration'
        ],
        'technical_capabilities': [
            'Matplotlib/Seaborn integration',
            'NFL team color mapping',
            'Statistical confidence intervals',
            'Multi-panel dashboard layouts',
            'Automated plot saving and organization',
            'Configurable visualization parameters'
        ]
    }
    
    # Save to artifacts
    artifacts_dir = Path("artifacts/visualizations")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = artifacts_dir / "demo_results_summary.json"
    with open(results_file, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    logger.info(f"Demo results saved to {results_file}")


def main():
    """Run complete visualization demonstration."""
    logger.info("Starting NFL Diffusion Model Visualization Demonstration")
    
    print("=" * 60)
    print("NFL DIFFUSION MODEL VISUALIZATION DEMONSTRATION")
    print("=" * 60)
    
    # Demonstrate training visualizations
    print("\n1. Training Progress Visualizations")
    print("-" * 40)
    demonstrate_training_visualizations()
    
    # Demonstrate forecast visualizations
    print("\n2. Forecast Analysis Visualizations")
    print("-" * 40)
    demonstrate_forecast_visualizations()
    
    # Demonstrate seasonal trends
    print("\n3. Seasonal Trend Analysis")
    print("-" * 40)
    demonstrate_seasonal_trends()
    
    # Save results
    save_demo_results()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETED!")
    print("Check 'artifacts/visualizations/' for saved plots")
    print("=" * 60)
    
    logger.info("Visualization demonstration completed successfully!")


if __name__ == "__main__":
    main()
