"""Training visualization tools for NFL diffusion model."""

import logging
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import torch

logger = logging.getLogger(__name__)


class TrainingVisualizer:
    """Visualizes training progress and metrics for NFL diffusion model."""
    
    def __init__(self, save_dir: Optional[Path] = None):
        """Initialize training visualizer.
        
        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = save_dir or Path("artifacts/visualizations/training")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_training_curves(
        self,
        training_history: List[Dict[str, Any]],
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot training and validation loss curves.
        
        Args:
            training_history: List of training metrics per epoch
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        if not training_history:
            logger.warning("No training history provided")
            return plt.figure()
        
        # Extract data
        epochs = [entry['epoch'] for entry in training_history]
        train_losses = [entry['train_loss'] for entry in training_history]
        val_losses = [entry['val_loss'] for entry in training_history]
        learning_rates = [entry.get('learning_rate', 0) for entry in training_history]
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot losses
        ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
        ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Find best validation loss
        best_epoch = epochs[np.argmin(val_losses)]
        best_val_loss = min(val_losses)
        ax1.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7)
        ax1.text(best_epoch, best_val_loss, f'Best: {best_val_loss:.4f}', 
                ha='left', va='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Plot learning rate
        ax2.plot(epochs, learning_rates, 'g-', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved training curves to {save_path}")
        
        return fig
    
    def plot_gradient_norms(
        self,
        gradient_norms: List[float],
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot gradient norm evolution during training.
        
        Args:
            gradient_norms: List of gradient norms per step
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        steps = range(len(gradient_norms))
        ax.plot(steps, gradient_norms, 'b-', alpha=0.7)
        
        # Add moving average
        if len(gradient_norms) > 10:
            window = min(50, len(gradient_norms) // 10)
            moving_avg = pd.Series(gradient_norms).rolling(window=window).mean()
            ax.plot(steps, moving_avg, 'r-', linewidth=2, label=f'Moving Avg (window={window})')
            ax.legend()
        
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Gradient Norm')
        ax.set_title('Gradient Norm Evolution', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved gradient norms plot to {save_path}")
        
        return fig
    
    def plot_loss_distribution(
        self,
        losses: List[float],
        title: str = "Loss Distribution",
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot distribution of loss values.
        
        Args:
            losses: List of loss values
            title: Plot title
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram
        ax1.hist(losses, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(np.mean(losses), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(losses):.4f}')
        ax1.axvline(np.median(losses), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(losses):.4f}')
        ax1.set_xlabel('Loss Value')
        ax1.set_ylabel('Frequency')
        ax1.set_title(f'{title} - Histogram')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot(losses, vert=True)
        ax2.set_ylabel('Loss Value')
        ax2.set_title(f'{title} - Box Plot')
        ax2.grid(True, alpha=0.3)
        
        # Add statistics
        stats_text = f"""
        Mean: {np.mean(losses):.4f}
        Std: {np.std(losses):.4f}
        Min: {np.min(losses):.4f}
        Max: {np.max(losses):.4f}
        Q25: {np.percentile(losses, 25):.4f}
        Q75: {np.percentile(losses, 75):.4f}
        """
        ax2.text(1.1, 0.5, stats_text, transform=ax2.transAxes, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                verticalalignment='center')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved loss distribution plot to {save_path}")
        
        return fig
    
    def plot_model_capacity(
        self,
        model: torch.nn.Module,
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Visualize model architecture and parameter distribution.
        
        Args:
            model: PyTorch model
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        # Collect parameter information
        layer_names = []
        param_counts = []
        param_types = []
        
        for name, param in model.named_parameters():
            layer_names.append(name)
            param_counts.append(param.numel())
            if 'weight' in name:
                param_types.append('Weight')
            elif 'bias' in name:
                param_types.append('Bias')
            else:
                param_types.append('Other')
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Parameter count by layer
        colors = ['blue' if t == 'Weight' else 'red' if t == 'Bias' else 'green' 
                 for t in param_types]
        
        bars = ax1.barh(range(len(layer_names)), param_counts, color=colors, alpha=0.7)
        ax1.set_yticks(range(len(layer_names)))
        ax1.set_yticklabels([name.split('.')[-1] for name in layer_names])  # Simplified names
        ax1.set_xlabel('Parameter Count')
        ax1.set_title('Parameters by Layer', fontweight='bold')
        ax1.set_xscale('log')
        
        # Add total parameter count
        total_params = sum(param_counts)
        ax1.text(0.02, 0.98, f'Total Parameters: {total_params:,}', 
                transform=ax1.transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        # Parameter type distribution
        type_counts = {}
        for ptype, count in zip(param_types, param_counts):
            type_counts[ptype] = type_counts.get(ptype, 0) + count
        
        ax2.pie(type_counts.values(), labels=type_counts.keys(), autopct='%1.1f%%', startangle=90)
        ax2.set_title('Parameter Distribution by Type', fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved model capacity plot to {save_path}")
        
        return fig
    
    def plot_training_efficiency(
        self,
        training_times: List[float],
        epoch_losses: List[float],
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Plot training efficiency metrics.
        
        Args:
            training_times: Time per epoch
            epoch_losses: Loss per epoch
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        epochs = range(1, len(training_times) + 1)
        
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))
        
        # Training time per epoch
        ax1.plot(epochs, training_times, 'b-', linewidth=2, marker='o')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Time (seconds)')
        ax1.set_title('Training Time per Epoch', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add average time
        avg_time = np.mean(training_times)
        ax1.axhline(y=avg_time, color='red', linestyle='--', 
                   label=f'Average: {avg_time:.2f}s')
        ax1.legend()
        
        # Loss improvement rate
        if len(epoch_losses) > 1:
            loss_improvements = [-np.diff(epoch_losses)[i] for i in range(len(epoch_losses)-1)]
            ax2.plot(epochs[1:], loss_improvements, 'g-', linewidth=2, marker='s')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss Improvement')
            ax2.set_title('Loss Improvement per Epoch', fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        # Efficiency: Loss improvement per time
        if len(epoch_losses) > 1 and len(training_times) > 1:
            efficiency = [abs(loss_improvements[i]) / training_times[i+1] 
                         for i in range(min(len(loss_improvements), len(training_times)-1))]
            ax3.plot(epochs[1:len(efficiency)+1], efficiency, 'purple', linewidth=2, marker='^')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Loss Improvement / Time')
            ax3.set_title('Training Efficiency (Loss Improvement per Second)', fontweight='bold')
            ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved training efficiency plot to {save_path}")
        
        return fig
    
    def create_training_dashboard(
        self,
        training_history: List[Dict[str, Any]],
        model: Optional[torch.nn.Module] = None,
        save_name: Optional[str] = None
    ) -> plt.Figure:
        """Create comprehensive training dashboard.
        
        Args:
            training_history: Training metrics history
            model: PyTorch model (optional)
            save_name: Name to save plot
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        if not training_history:
            ax = fig.add_subplot(gs[:, :])
            ax.text(0.5, 0.5, 'No training history available', 
                   ha='center', va='center', fontsize=16)
            return fig
        
        # Extract data
        epochs = [entry['epoch'] for entry in training_history]
        train_losses = [entry['train_loss'] for entry in training_history]
        val_losses = [entry['val_loss'] for entry in training_history]
        learning_rates = [entry.get('learning_rate', 0) for entry in training_history]
        
        # Plot 1: Loss curves
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Training')
        ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation')
        best_epoch = epochs[np.argmin(val_losses)]
        ax1.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7)
        ax1.set_title('Training Progress', fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Learning rate
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.plot(epochs, learning_rates, 'g-', linewidth=2)
        ax2.set_title('Learning Rate', fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('LR')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Loss distribution
        ax3 = fig.add_subplot(gs[1, 0])
        all_losses = train_losses + val_losses
        ax3.hist(all_losses, bins=20, alpha=0.7, color='skyblue')
        ax3.set_title('Loss Distribution', fontweight='bold')
        ax3.set_xlabel('Loss')
        ax3.set_ylabel('Count')
        
        # Plot 4: Training metrics
        ax4 = fig.add_subplot(gs[1, 1])
        final_train_loss = train_losses[-1]
        final_val_loss = val_losses[-1]
        best_val_loss = min(val_losses)
        overfitting = final_val_loss - final_train_loss
        
        metrics = ['Final Train', 'Final Val', 'Best Val', 'Overfitting']
        values = [final_train_loss, final_val_loss, best_val_loss, overfitting]
        colors = ['blue', 'red', 'green', 'orange']
        
        bars = ax4.bar(metrics, values, color=colors, alpha=0.7)
        ax4.set_title('Key Metrics', fontweight='bold')
        ax4.set_ylabel('Loss')
        
        # Add value labels
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.4f}', ha='center', va='bottom')
        
        # Plot 5: Model info (if available)
        ax5 = fig.add_subplot(gs[1, 2])
        if model is not None:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            info_text = f"""
            Total Parameters: {total_params:,}
            Trainable: {trainable_params:,}
            
            Final Epoch: {epochs[-1]}
            Best Epoch: {best_epoch}
            
            Best Val Loss: {best_val_loss:.4f}
            Final LR: {learning_rates[-1]:.2e}
            """
            ax5.text(0.1, 0.9, info_text, transform=ax5.transAxes,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                    verticalalignment='top', fontsize=10)
            ax5.set_title('Model Info', fontweight='bold')
            ax5.axis('off')
        
        # Plot 6: Convergence analysis
        ax6 = fig.add_subplot(gs[2, :])
        if len(val_losses) > 5:
            # Calculate moving average of validation loss
            window = min(5, len(val_losses) // 3)
            val_loss_smooth = pd.Series(val_losses).rolling(window=window).mean()
            
            ax6.plot(epochs, val_losses, 'r-', alpha=0.5, label='Validation Loss')
            ax6.plot(epochs, val_loss_smooth, 'r-', linewidth=3, label=f'Smoothed (window={window})')
            
            # Add convergence indicators
            recent_improvement = val_losses[-1] - val_losses[-min(5, len(val_losses))]
            convergence_text = "Converging" if recent_improvement < 0.001 else "Still Improving"
            
            ax6.text(0.02, 0.98, f'Status: {convergence_text}', transform=ax6.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                    verticalalignment='top')
            
            ax6.set_title('Convergence Analysis', fontweight='bold')
            ax6.set_xlabel('Epoch')
            ax6.set_ylabel('Validation Loss')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        
        plt.suptitle('NFL Diffusion Model Training Dashboard', fontsize=16, fontweight='bold')
        
        if save_name:
            save_path = self.save_dir / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved training dashboard to {save_path}")
        
        return fig


def create_training_visualizer(save_dir: Optional[Path] = None) -> TrainingVisualizer:
    """Factory function to create training visualizer.
    
    Args:
        save_dir: Directory to save plots
        
    Returns:
        TrainingVisualizer instance
    """
    return TrainingVisualizer(save_dir)
