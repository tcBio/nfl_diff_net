"""Visualization tools for NFL diffusion model outputs and forecasts."""

import logging
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from datetime import datetime, timedelta

from src.feature_types import TeamGameStats
from utils.normalization import Normalizer

logger = logging.getLogger(__name__)


class ModelOutputVisualizer:
    """Visualizes NFL diffusion model outputs and forecasts."""
    
    def __init__(self, save_dir: Optional[Path] = None):
        """Initialize visualizer.
        
        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = save_dir or Path("artifacts/visualizations")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # NFL team colors (subset)
        self.team_colors = {
            'BUF': '#00338D', 'MIA': '#008E97', 'NE': '#002244', 'NYJ': '#125740',
            'BAL': '#241773', 'CIN': '#FB4F14', 'CLE': '#311D00', 'PIT': '#FFB612',
            'HOU': '#03202F', 'IND': '#002C5F', 'JAX': '#006778', 'TEN': '#0C2340',
            'DEN': '#FB4F14', 'KC': '#E31837', 'LV': '#000000', 'LAC': '#0080C6',
            'DAL': '#003594', 'NYG': '#0B2265', 'PHI': '#004C54', 'WAS': '#5A1414',
            'CHI': '#0B162A', 'DET': '#0076B6', 'GB': '#203731', 'MIN': '#4F2683',
            'ATL': '#A71930', 'CAR': '#0085CA', 'NO': '#D3BC8D', 'TB': '#D50A0A',
            'ARI': '#97233F', 'LAR': '#003594', 'SF': '#AA0000', 'SEA': '#002244'
        }
    
    def plot_forecast_comparison(
        self,
        actual_stats: np.ndarray,
        predicted_stats: np.ndarray,
        team_name: str,
        season: int,
        feature_names: List[str],
        weeks: Optional[List[int]] = None,
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot comparison between actual and predicted team statistics.
        
        Args:
            actual_stats: Actual statistics, shape (n_features, n_weeks)
            predicted_stats: Predicted statistics, shape (n_features, n_weeks)
            team_name: Team name
            season: Season year
            feature_names: Names of features
            weeks: Week numbers (optional)
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        n_features, n_weeks = actual_stats.shape
        weeks = weeks or list(range(1, n_weeks + 1))
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'{team_name} {season} Season Forecast vs Actual', fontsize=16, fontweight='bold')
        
        axes = axes.flatten()
        
        for i, feature in enumerate(feature_names[:6]):  # Show top 6 features
            ax = axes[i]
            
            # Plot actual vs predicted
            ax.plot(weeks, actual_stats[i], 'o-', label='Actual', 
                   color=self.team_colors.get(team_name, '#1f77b4'), linewidth=2, markersize=6)
            ax.plot(weeks, predicted_stats[i], 's--', label='Predicted', 
                   color='red', linewidth=2, markersize=6, alpha=0.8)
            
            ax.set_title(f'{feature}', fontweight='bold')
            ax.set_xlabel('Week')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add correlation coefficient
            corr = np.corrcoef(actual_stats[i], predicted_stats[i])[0, 1]
            ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved forecast comparison plot to {save_path}")
        
        return fig
    
    def plot_uncertainty_bands(
        self,
        samples: np.ndarray,
        team_name: str,
        feature_name: str,
        weeks: Optional[List[int]] = None,
        actual_values: Optional[np.ndarray] = None,
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot uncertainty bands from multiple diffusion samples.
        
        Args:
            samples: Multiple samples, shape (n_samples, n_weeks)
            team_name: Team name
            feature_name: Feature being plotted
            weeks: Week numbers
            actual_values: Actual values for comparison
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        n_samples, n_weeks = samples.shape
        weeks = weeks or list(range(1, n_weeks + 1))
        
        # Calculate statistics
        mean_pred = np.mean(samples, axis=0)
        std_pred = np.std(samples, axis=0)
        q25 = np.percentile(samples, 25, axis=0)
        q75 = np.percentile(samples, 75, axis=0)
        q5 = np.percentile(samples, 5, axis=0)
        q95 = np.percentile(samples, 95, axis=0)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot uncertainty bands
        ax.fill_between(weeks, q5, q95, alpha=0.2, color='blue', label='90% CI')
        ax.fill_between(weeks, q25, q75, alpha=0.3, color='blue', label='50% CI')
        
        # Plot mean prediction
        ax.plot(weeks, mean_pred, 'b-', linewidth=3, label='Mean Prediction')
        
        # Plot actual values if provided
        if actual_values is not None:
            ax.plot(weeks, actual_values, 'ro-', linewidth=2, markersize=8, 
                   label='Actual', color=self.team_colors.get(team_name, 'red'))
        
        ax.set_title(f'{team_name} - {feature_name} Forecast with Uncertainty', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Week', fontsize=12)
        ax.set_ylabel(feature_name, fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Add sample count
        ax.text(0.02, 0.98, f'Based on {n_samples} samples', transform=ax.transAxes,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               verticalalignment='top')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved uncertainty plot to {save_path}")
        
        return fig
    
    def plot_feature_importance(
        self,
        feature_importance: Dict[str, float],
        title: str = "Feature Importance",
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot feature importance scores.
        
        Args:
            feature_importance: Dictionary of feature names and importance scores
            title: Plot title
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        bars = ax.barh(range(len(features)), importance, color='skyblue', alpha=0.8)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_xlabel('Importance Score')
        ax.set_title(title, fontweight='bold')
        
        # Add value labels on bars
        for i, (bar, imp) in enumerate(zip(bars, importance)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{imp:.3f}', va='center', ha='left')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved feature importance plot to {save_path}")
        
        return fig
    
    def plot_team_rankings(
        self,
        team_stats: Dict[str, Dict[str, float]],
        metric: str,
        week: int,
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot team rankings for a specific metric and week.
        
        Args:
            team_stats: Dictionary of team -> {metric: value}
            metric: Metric to rank by
            week: Week number
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        # Extract metric values
        teams = []
        values = []
        
        for team, stats in team_stats.items():
            if metric in stats:
                teams.append(team)
                values.append(stats[metric])
        
        # Sort by value
        sorted_data = sorted(zip(teams, values), key=lambda x: x[1], reverse=True)
        teams, values = zip(*sorted_data)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Use team colors where available
        colors = [self.team_colors.get(team, '#1f77b4') for team in teams]
        
        bars = ax.bar(range(len(teams)), values, color=colors, alpha=0.8)
        ax.set_xticks(range(len(teams)))
        ax.set_xticklabels(teams, rotation=45, ha='right')
        ax.set_ylabel(metric)
        ax.set_title(f'NFL Team Rankings - {metric} (Week {week})', fontweight='bold')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved team rankings plot to {save_path}")
        
        return fig
    
    def plot_seasonal_trends(
        self,
        team_data: Dict[str, np.ndarray],
        feature_name: str,
        seasons: List[int],
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot seasonal trends for multiple teams.
        
        Args:
            team_data: Dictionary of team -> seasonal data
            feature_name: Feature being plotted
            seasons: List of seasons
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for team, data in team_data.items():
            color = self.team_colors.get(team, None)
            ax.plot(seasons, data, 'o-', label=team, color=color, 
                   linewidth=2, markersize=6)
        
        ax.set_xlabel('Season')
        ax.set_ylabel(feature_name)
        ax.set_title(f'Seasonal Trends - {feature_name}', fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved seasonal trends plot to {save_path}")
        
        return fig
    
    def create_forecast_summary(
        self,
        forecasts: Dict[str, Dict[str, np.ndarray]],
        actual_stats: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Create a comprehensive forecast summary dashboard.
        
        Args:
            forecasts: Dictionary of team -> {feature: predictions}
            actual_stats: Dictionary of team -> {feature: actual_values}
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 12))
        
        # Create grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Plot 1: Overall accuracy by team
        ax1 = fig.add_subplot(gs[0, :2])
        if actual_stats:
            team_accuracies = {}
            for team in forecasts.keys():
                if team in actual_stats:
                    # Calculate mean absolute error
                    mae_scores = []
                    for feature in forecasts[team].keys():
                        if feature in actual_stats[team]:
                            mae = np.mean(np.abs(forecasts[team][feature] - actual_stats[team][feature]))
                            mae_scores.append(mae)
                    team_accuracies[team] = np.mean(mae_scores) if mae_scores else float('inf')
            
            teams = list(team_accuracies.keys())
            accuracies = list(team_accuracies.values())
            colors = [self.team_colors.get(team, '#1f77b4') for team in teams]
            
            ax1.bar(teams, accuracies, color=colors, alpha=0.7)
            ax1.set_title('Forecast Accuracy by Team (Lower is Better)', fontweight='bold')
            ax1.set_ylabel('Mean Absolute Error')
            ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Feature distribution
        ax2 = fig.add_subplot(gs[0, 2:])
        all_features = set()
        for team_forecasts in forecasts.values():
            all_features.update(team_forecasts.keys())
        
        feature_counts = {feature: sum(1 for team_forecasts in forecasts.values() 
                                     if feature in team_forecasts) 
                         for feature in all_features}
        
        features = list(feature_counts.keys())
        counts = list(feature_counts.values())
        
        ax2.pie(counts, labels=features, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Feature Coverage', fontweight='bold')
        
        # Plot 3-6: Sample team forecasts
        sample_teams = list(forecasts.keys())[:4]
        for i, team in enumerate(sample_teams):
            ax = fig.add_subplot(gs[1 + i//2, i%2])
            
            team_forecasts = forecasts[team]
            if team_forecasts:
                feature = list(team_forecasts.keys())[0]  # First available feature
                weeks = range(1, len(team_forecasts[feature]) + 1)
                
                ax.plot(weeks, team_forecasts[feature], 'b-', linewidth=2, label='Forecast')
                
                if actual_stats and team in actual_stats and feature in actual_stats[team]:
                    ax.plot(weeks, actual_stats[team][feature], 'ro-', 
                           linewidth=2, label='Actual')
                
                ax.set_title(f'{team} - {feature}', fontweight='bold')
                ax.set_xlabel('Week')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.suptitle('NFL Diffusion Model Forecast Summary', fontsize=16, fontweight='bold')
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved forecast summary to {save_path}")
        
        return fig


def create_model_output_visualizer(save_dir: Optional[Path] = None) -> ModelOutputVisualizer:
    """Factory function to create model output visualizer.
    
    Args:
        save_dir: Directory to save plots
        
    Returns:
        ModelOutputVisualizer instance
    """
    return ModelOutputVisualizer(save_dir)
