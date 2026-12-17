"""
VisionSeq AI - Synthetic Medical Vision & Sequential Time-Series Datasets
Generates realistic data for both CNN image classification and RNN sequential forecasting.
"""

import numpy as np
import torch
from typing import Tuple, List, Dict, Any


def generate_chest_xray_image(is_pneumonia: bool = False, seed: int = None) -> np.ndarray:
    """
    Generates a realistic 64x64 synthetic chest radiograph simulation.
    Includes rib cage shadows, lung silhouettes, spine/mediastinum,
    and diffuse consolidation/opacity infiltrates if pneumonia=True.
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    size = 64
    img = np.zeros((size, size), dtype=np.float32)

    # 1. Base anatomical background (soft body tissue)
    y, x = np.ogrid[:size, :size]
    center_y, center_x = size / 2, size / 2

    # Thoracic outer boundary (elliptical chest cage)
    thoracic_mask = ((x - center_x) ** 2) / (28 ** 2) + ((y - center_y) ** 2) / (30 ** 2) <= 1.0
    img[thoracic_mask] = 0.25 + rng.normal(0, 0.02, size=img[thoracic_mask].shape)

    # 2. Lung fields (left and right dark air-filled cavities)
    # Left lung cavity (patient's right, left side of image)
    left_lung_mask = (((x - 20) ** 2) / (10 ** 2) + ((y - 32) ** 2) / (20 ** 2) <= 1.0) & (y > 14) & (y < 54)
    # Right lung cavity (patient's left, right side of image)
    right_lung_mask = (((x - 44) ** 2) / (10 ** 2) + ((y - 32) ** 2) / (20 ** 2) <= 1.0) & (y > 14) & (y < 54)

    # Air is radiolucent (appears darker in X-ray)
    img[left_lung_mask] = 0.08 + rng.normal(0, 0.015, size=img[left_lung_mask].shape)
    img[right_lung_mask] = 0.08 + rng.normal(0, 0.015, size=img[right_lung_mask].shape)

    # 3. Central Mediastinum & Spine (dense white radiopaque column)
    spine_mask = (np.abs(x - center_x) <= 3) & (y >= 8) & (y <= 58)
    img[spine_mask] = 0.65 + rng.normal(0, 0.03, size=img[spine_mask].shape)

    # Cardiac silhouette (heart shadow in lower left-center)
    heart_mask = (((x - 28) ** 2) / (8 ** 2) + ((y - 42) ** 2) / (10 ** 2) <= 1.0)
    img[heart_mask] = np.maximum(img[heart_mask], 0.50 + rng.normal(0, 0.02, size=img[heart_mask].shape))

    # Diaphragm domes at bottom
    diaphragm = (y >= 52 + 4 * np.sin(np.pi * (x - 10) / 44)) & thoracic_mask
    img[diaphragm] = 0.60 + rng.normal(0, 0.03, size=img[diaphragm].shape)

    # 4. Rib cage horizontal shadows
    for rib_y in range(18, 52, 7):
        rib_band = (np.abs(y - rib_y - 2 * np.cos((x - center_x) / 10)) <= 1.2) & thoracic_mask
        img[rib_band] += 0.12

    # 5. Clavicles (collar bones at top)
    left_clavicle = (np.abs(y - 14 + 0.25 * (x - 20)) <= 1.5) & (x >= 8) & (x <= 30)
    right_clavicle = (np.abs(y - 14 - 0.25 * (x - 44)) <= 1.5) & (x >= 34) & (x <= 56)
    img[left_clavicle] += 0.22
    img[right_clavicle] += 0.22

    # 6. Pathology: Pneumonia Consolidation / Infiltrates
    if is_pneumonia:
        # Infiltrates appear as cloudy, patchy white opacities in lung fields
        num_patches = rng.randint(2, 5)
        for _ in range(num_patches):
            # Choose either left or right lower/middle lung
            side_x = rng.choice([20, 44]) + rng.randint(-5, 6)
            patch_y = rng.randint(28, 48)
            rx = rng.randint(5, 9)
            ry = rng.randint(5, 10)

            # Gaussian opacity cloud
            patch_dist = ((x - side_x) ** 2) / (rx ** 2) + ((y - patch_y) ** 2) / (ry ** 2)
            opacity = 0.45 * np.exp(-patch_dist * 1.5)
            # Add to lungs where thoracic mask is active
            img += opacity * thoracic_mask

    # Add soft anatomical noise and clip to [0, 1]
    img += rng.normal(0, 0.02, size=img.shape)
    img = np.clip(img, 0.0, 1.0)
    return img


def get_sample_chest_cases() -> List[Dict[str, Any]]:
    """
    Returns a curated set of 8 realistic clinical test cases for the web UI.
    """
    cases = [
        {"id": "CASE-101", "name": "Patient A (Normal Lungs)", "type": "Normal", "is_pneumonia": False, "seed": 42,
         "description": "Clear lung fields bilaterally, sharp costophrenic angles, normal cardiothoracic ratio."},
        {"id": "CASE-102", "name": "Patient B (Normal Lungs)", "type": "Normal", "is_pneumonia": False, "seed": 109,
         "description": "Crisp vascular markings, no focal consolidation or pleural effusion observed."},
        {"id": "CASE-103", "name": "Patient C (Normal Lungs)", "type": "Normal", "is_pneumonia": False, "seed": 256,
         "description": "Healthy thoracic radiograph, well-expanded pulmonary fields with uniform density."},
        {"id": "CASE-104", "name": "Patient D (Normal Lungs)", "type": "Normal", "is_pneumonia": False, "seed": 888,
         "description": "Normal geriatric radiograph with standard spinal density and clear pulmonary lobes."},
        {"id": "CASE-201", "name": "Patient E (Right Lobar Pneumonia)", "type": "Pneumonia", "is_pneumonia": True, "seed": 77,
         "description": "Prominent dense consolidation in patient right mid-zone with classic air bronchogram signs."},
        {"id": "CASE-202", "name": "Patient F (Bilateral Pneumonia)", "type": "Pneumonia", "is_pneumonia": True, "seed": 314,
         "description": "Diffuse patchy interstitial and alveolar infiltrates across both lower pulmonary bases."},
        {"id": "CASE-203", "name": "Patient G (Left Basal Pneumonia)", "type": "Pneumonia", "is_pneumonia": True, "seed": 501,
         "description": "Focal opacity blunting the left base with elevated density indicative of bacterial infection."},
        {"id": "CASE-204", "name": "Patient H (Multifocal Pneumonia)", "type": "Pneumonia", "is_pneumonia": True, "seed": 923,
         "description": "Severe confluent opacities in perihilar and basilar segments with significant consolidation."}
    ]
    return cases


def generate_cnn_training_dataset(num_samples: int = 400, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates training dataset of synthetic X-Ray images and binary labels (0=Normal, 1=Pneumonia).
    Returns (images: [N, 1, 64, 64], labels: [N]).
    """
    rng = np.random.RandomState(seed)
    images = []
    labels = []

    for i in range(num_samples):
        is_p = (i % 2 == 1)
        sub_seed = rng.randint(0, 1000000)
        img = generate_chest_xray_image(is_pneumonia=is_p, seed=sub_seed)
        images.append(img[np.newaxis, ...]) # shape [1, 64, 64]
        labels.append(1 if is_p else 0)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    # Shuffle
    perm = rng.permutation(num_samples)
    return images[perm], labels[perm]


# -------------------------------------------------------------------------
# Sequential Market Time-Series Generator for RNN / LSTM / GRU
# -------------------------------------------------------------------------

def generate_market_time_series(num_days: int = 250, asset: str = "Energy_Index", seed: int = 42) -> Dict[str, Any]:
    """
    Generates realistic historical financial price series with:
    - Secular macro trend
    - Weekly/monthly cyclic fluctuations
    - Autoregressive volatility clustering (GARCH-like shocks)
    - Momentum regime shifts
    """
    rng = np.random.RandomState(seed)
    t = np.arange(num_days)

    if asset == "Energy_Index":
        # S&P Energy Sector: strong cyclical demand + supply shock spikes
        base_price = 85.0
        trend = 0.08 * t
        seasonal_cycle = 7.5 * np.sin(2 * np.pi * t / 45.0) + 3.0 * np.cos(2 * np.pi * t / 14.0)
        volatility = 0.8
    elif asset == "Crypto_Asset":
        # High volatility asset: exponential bursts & sudden drawdowns
        base_price = 120.0
        trend = 0.15 * t + 0.001 * (t ** 1.3)
        seasonal_cycle = 18.0 * np.sin(2 * np.pi * t / 30.0) + 10.0 * np.sin(2 * np.pi * t / 11.0)
        volatility = 2.2
    else:  # Tech_Index
        base_price = 150.0
        trend = 0.22 * t
        seasonal_cycle = 9.0 * np.sin(2 * np.pi * t / 60.0) + 4.5 * np.sin(2 * np.pi * t / 21.0)
        volatility = 1.1

    # Autoregressive noise (AR-1) for realistic financial memory
    shocks = np.zeros(num_days)
    current_shock = 0.0
    for i in range(1, num_days):
        # 0.75 autocorrelation
        current_shock = 0.75 * current_shock + rng.normal(0, volatility)
        # Occasional market jump (5% probability)
        if rng.rand() < 0.05:
            current_shock += rng.choice([-1, 1]) * rng.uniform(2.5, 5.0) * volatility
        shocks[i] = current_shock

    raw_prices = base_price + trend + seasonal_cycle + shocks
    raw_prices = np.maximum(raw_prices, 10.0)  # avoid negative

    # Compute moving averages and volume
    ma7 = np.convolve(raw_prices, np.ones(7)/7, mode='same')
    ma21 = np.convolve(raw_prices, np.ones(21)/21, mode='same')
    volume = np.abs(shocks) * 120000 + 400000 + rng.normal(0, 50000, num_days)
    volume = np.maximum(volume, 50000)

    dates = [f"Day {i+1}" for i in range(num_days)]

    return {
        "asset": asset,
        "num_days": num_days,
        "prices": raw_prices.round(2).tolist(),
        "ma7": ma7.round(2).tolist(),
        "ma21": ma21.round(2).tolist(),
        "volume": volume.astype(int).tolist(),
        "dates": dates
    }


def create_time_series_windows(prices: np.ndarray, window_size: int = 30, horizon: int = 10) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Converts 1D price series into supervised sliding windows (X, y) normalized to [0, 1].
    X shape: [N, window_size, 1]
    y shape: [N, horizon]
    """
    min_val = float(np.min(prices))
    max_val = float(np.max(prices))
    scaled = (prices - min_val) / (max_val - min_val + 1e-8)

    X, y = [], []
    total_len = len(scaled)
    for i in range(total_len - window_size - horizon + 1):
        x_window = scaled[i : i + window_size]
        y_window = scaled[i + window_size : i + window_size + horizon]
        X.append(x_window[:, np.newaxis])
        y.append(y_window)

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    return X_arr, y_arr, min_val, max_val
