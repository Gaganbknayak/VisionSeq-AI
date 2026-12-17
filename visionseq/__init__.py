"""
VisionSeq AI Package - Dual-Domain CNN & RNN Studio
"""

from .datasets import (
    generate_chest_xray_image,
    get_sample_chest_cases,
    generate_cnn_training_dataset,
    generate_market_time_series,
    create_time_series_windows
)

from .cnn_model import (
    MedicalVisionCNN,
    PRESET_KERNELS,
    apply_convolution_2d,
    array_to_base64_png,
    feature_grid_to_base64_png
)

from .rnn_model import (
    MarketForecasterRNN,
    compute_forecasting_metrics,
    explain_cell_mechanics
)

__all__ = [
    "generate_chest_xray_image",
    "get_sample_chest_cases",
    "generate_cnn_training_dataset",
    "generate_market_time_series",
    "create_time_series_windows",
    "MedicalVisionCNN",
    "PRESET_KERNELS",
    "apply_convolution_2d",
    "array_to_base64_png",
    "feature_grid_to_base64_png",
    "MarketForecasterRNN",
    "compute_forecasting_metrics",
    "explain_cell_mechanics"
]
