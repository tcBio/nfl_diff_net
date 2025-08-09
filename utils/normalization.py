"""Normalization utilities for NFL diffusion model."""

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


@dataclass
class NormalizationStats:
    """Container for normalization statistics."""

    method: str
    feature_names: list
    scaler: Union[StandardScaler, MinMaxScaler, RobustScaler]
    original_shape: Tuple[int, ...]

    def save(self, filepath: Path) -> None:
        """Save normalization stats to file.

        Args:
            filepath: Path to save stats
        """
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: Path) -> "NormalizationStats":
        """Load normalization stats from file.

        Args:
            filepath: Path to load stats from

        Returns:
            Loaded normalization stats
        """
        with open(filepath, "rb") as f:
            return pickle.load(f)


class Normalizer:
    """Handles normalization and denormalization of NFL data."""

    def __init__(self, method: str = "zscore"):
        """Initialize normalizer.

        Args:
            method: Normalization method ("zscore", "minmax", "robust")
        """
        self.method = method
        self.logger = logging.getLogger(__name__)
        self.stats: Dict[str, NormalizationStats] = {}

        # Validate method
        valid_methods = ["zscore", "minmax", "robust"]
        if method not in valid_methods:
            raise ValueError(f"Method must be one of {valid_methods}, got {method}")

    def fit_transform(
        self,
        data: np.ndarray,
        feature_names: Optional[list] = None,
        mask: Optional[np.ndarray] = None,
        key: str = "default",
    ) -> np.ndarray:
        """Fit normalizer and transform data.

        Args:
            data: Data to normalize, shape (n_samples, n_features) or (n_samples, n_timesteps, n_features)
            feature_names: Names of features
            mask: Boolean mask for valid data points
            key: Key to store normalization stats under

        Returns:
            Normalized data
        """
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(data.shape[-1])]

        # Create scaler based on method
        if self.method == "zscore":
            scaler = StandardScaler()
        elif self.method == "minmax":
            scaler = MinMaxScaler()
        elif self.method == "robust":
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        # Handle different data shapes
        original_shape = data.shape
        if len(data.shape) == 3:  # (n_samples, n_timesteps, n_features)
            data_flat = data.reshape(-1, data.shape[-1])
            if mask is not None:
                mask_flat = mask.flatten()
            else:
                mask_flat = None
        else:  # (n_samples, n_features)
            data_flat = data
            mask_flat = mask

        # Fit scaler on valid data only
        if mask_flat is not None:
            valid_data = data_flat[mask_flat]
            if len(valid_data) == 0:
                self.logger.warning(f"No valid data found for key {key}, returning original data")
                return data
        else:
            valid_data = data_flat

        # Fit and transform
        scaler.fit(valid_data)

        # Transform all data (including invalid points)
        data_normalized = data_flat.copy()
        if mask_flat is not None:
            data_normalized[mask_flat] = scaler.transform(valid_data)
        else:
            data_normalized = scaler.transform(data_flat)

        # Reshape back to original shape
        data_normalized = data_normalized.reshape(original_shape)

        # Store normalization stats
        self.stats[key] = NormalizationStats(
            method=self.method,
            feature_names=feature_names,
            scaler=scaler,
            original_shape=original_shape,
        )

        self.logger.info(
            f"Fitted {self.method} normalizer for key '{key}' with {len(feature_names)} features"
        )

        return data_normalized

    def transform(
        self, data: np.ndarray, mask: Optional[np.ndarray] = None, key: str = "default"
    ) -> np.ndarray:
        """Transform data using fitted normalizer.

        Args:
            data: Data to normalize
            mask: Boolean mask for valid data points
            key: Key for normalization stats

        Returns:
            Normalized data
        """
        if key not in self.stats:
            raise ValueError(f"Normalizer not fitted for key '{key}'. Call fit_transform first.")

        stats = self.stats[key]

        # Handle different data shapes
        original_shape = data.shape
        if len(data.shape) == 3:  # (n_samples, n_timesteps, n_features)
            data_flat = data.reshape(-1, data.shape[-1])
            if mask is not None:
                mask_flat = mask.flatten()
            else:
                mask_flat = None
        else:  # (n_samples, n_features)
            data_flat = data
            mask_flat = mask

        # Transform data
        data_normalized = data_flat.copy()
        if mask_flat is not None:
            valid_data = data_flat[mask_flat]
            if len(valid_data) > 0:
                data_normalized[mask_flat] = stats.scaler.transform(valid_data)
        else:
            data_normalized = stats.scaler.transform(data_flat)

        # Reshape back to original shape
        data_normalized = data_normalized.reshape(original_shape)

        return data_normalized

    def inverse_transform(
        self, data: np.ndarray, mask: Optional[np.ndarray] = None, key: str = "default"
    ) -> np.ndarray:
        """Inverse transform normalized data back to original scale.

        Args:
            data: Normalized data to inverse transform
            mask: Boolean mask for valid data points
            key: Key for normalization stats

        Returns:
            Data in original scale
        """
        if key not in self.stats:
            raise ValueError(f"Normalizer not fitted for key '{key}'. Call fit_transform first.")

        stats = self.stats[key]

        # Handle different data shapes
        original_shape = data.shape
        if len(data.shape) == 3:  # (n_samples, n_timesteps, n_features)
            data_flat = data.reshape(-1, data.shape[-1])
            if mask is not None:
                mask_flat = mask.flatten()
            else:
                mask_flat = None
        else:  # (n_samples, n_features)
            data_flat = data
            mask_flat = mask

        # Inverse transform data
        data_denormalized = data_flat.copy()
        if mask_flat is not None:
            valid_data = data_flat[mask_flat]
            if len(valid_data) > 0:
                data_denormalized[mask_flat] = stats.scaler.inverse_transform(valid_data)
        else:
            data_denormalized = stats.scaler.inverse_transform(data_flat)

        # Reshape back to original shape
        data_denormalized = data_denormalized.reshape(original_shape)

        return data_denormalized

    def get_stats(self, key: str = "default") -> Optional[NormalizationStats]:
        """Get normalization stats for a key.

        Args:
            key: Key for normalization stats

        Returns:
            Normalization stats or None if not found
        """
        return self.stats.get(key)

    def save_stats(self, filepath: Path, key: str = "default") -> None:
        """Save normalization stats to file.

        Args:
            filepath: Path to save stats
            key: Key for normalization stats
        """
        if key not in self.stats:
            raise ValueError(f"No stats found for key '{key}'")

        self.stats[key].save(filepath)
        self.logger.info(f"Saved normalization stats for key '{key}' to {filepath}")

    def load_stats(self, filepath: Path, key: str = "default") -> None:
        """Load normalization stats from file.

        Args:
            filepath: Path to load stats from
            key: Key to store stats under
        """
        stats = NormalizationStats.load(filepath)
        self.stats[key] = stats
        self.method = stats.method
        self.logger.info(f"Loaded normalization stats for key '{key}' from {filepath}")


def create_normalizer(method: str = "zscore") -> Normalizer:
    """Factory function to create normalizer.

    Args:
        method: Normalization method

    Returns:
        Configured normalizer
    """
    return Normalizer(method=method)


def normalize_time_series(
    data: np.ndarray,
    method: str = "zscore",
    mask: Optional[np.ndarray] = None,
    feature_names: Optional[list] = None,
) -> Tuple[np.ndarray, Normalizer]:
    """Convenience function to normalize time series data.

    Args:
        data: Time series data, shape (n_samples, n_timesteps, n_features)
        method: Normalization method
        mask: Boolean mask for valid data points
        feature_names: Names of features

    Returns:
        Tuple of (normalized_data, fitted_normalizer)
    """
    normalizer = create_normalizer(method)
    normalized_data = normalizer.fit_transform(data, feature_names, mask)

    return normalized_data, normalizer


def compute_normalization_stats(
    data: np.ndarray, mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Compute basic normalization statistics.

    Args:
        data: Data to compute stats for
        mask: Boolean mask for valid data points

    Returns:
        Dictionary with mean, std, min, max for each feature
    """
    if mask is not None:
        valid_data = data[mask]
    else:
        valid_data = data.reshape(-1, data.shape[-1])

    if len(valid_data) == 0:
        return {}

    stats = {
        "mean": np.mean(valid_data, axis=0),
        "std": np.std(valid_data, axis=0),
        "min": np.min(valid_data, axis=0),
        "max": np.max(valid_data, axis=0),
        "median": np.median(valid_data, axis=0),
        "q25": np.percentile(valid_data, 25, axis=0),
        "q75": np.percentile(valid_data, 75, axis=0),
    }

    return stats
