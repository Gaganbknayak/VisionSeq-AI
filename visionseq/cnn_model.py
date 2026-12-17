"""
VisionSeq AI - Real-World Medical CNN & Convolution Filter Sandbox
Implements:
1. Classical 2D Convolution Kernel Filtering (Sobel, Edge, Sharpen, Blur, Custom)
2. Deep PyTorch Convolutional Neural Network (Conv2d, BatchNorm2d, MaxPool2d, Linear)
3. Layer-by-layer Feature Map Extractor for visual interpretability
"""

import io
import base64
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple


# -------------------------------------------------------------------------
# 1. Classical 2D Convolution Kernels
# -------------------------------------------------------------------------

PRESET_KERNELS = {
    "sobel_horizontal": {
        "name": "Sobel Horizontal (Vertical Edge Detector)",
        "kernel": np.array([[-1.0,  0.0,  1.0],
                            [-2.0,  0.0,  2.0],
                            [-1.0,  0.0,  1.0]], dtype=np.float32),
        "description": "Computes horizontal gradient dy/dx to isolate vertical anatomical boundaries."
    },
    "sobel_vertical": {
        "name": "Sobel Vertical (Horizontal Edge Detector)",
        "kernel": np.array([[-1.0, -2.0, -1.0],
                            [ 0.0,  0.0,  0.0],
                            [ 1.0,  2.0,  1.0]], dtype=np.float32),
        "description": "Computes vertical gradient to isolate horizontal rib margins and diaphragm domes."
    },
    "edge_laplacian": {
        "name": "Laplacian Ridge / Edge Detector",
        "kernel": np.array([[-1.0, -1.0, -1.0],
                            [-1.0,  8.0, -1.0],
                            [-1.0, -1.0, -1.0]], dtype=np.float32),
        "description": "Second-order isotropic derivative detecting abrupt intensity transitions in all directions."
    },
    "sharpen": {
        "name": "High-Pass Sharpening Filter",
        "kernel": np.array([[ 0.0, -1.0,  0.0],
                            [-1.0,  5.0, -1.0],
                            [ 0.0, -1.0,  0.0]], dtype=np.float32),
        "description": "Accentuates high-frequency pulmonary textures, vascular trees, and structural margins."
    },
    "gaussian_blur": {
        "name": "Gaussian Low-Pass Smoothing",
        "kernel": np.array([[1.0/16, 2.0/16, 1.0/16],
                            [2.0/16, 4.0/16, 2.0/16],
                            [1.0/16, 2.0/16, 1.0/16]], dtype=np.float32),
        "description": "Suppresses high-frequency sensor noise and speckle artifacts by spatial averaging."
    },
    "ridge_detection": {
        "name": "Diagonal Edge / Ridge Filter",
        "kernel": np.array([[-2.0, -1.0,  0.0],
                            [-1.0,  1.0,  1.0],
                            [ 0.0,  1.0,  2.0]], dtype=np.float32),
        "description": "Highlights 45-degree diagonal anatomical boundaries such as clavicles and mediastinum edges."
    }
}


def apply_convolution_2d(image: np.ndarray, kernel: np.ndarray, padding: int = 1, stride: int = 1) -> np.ndarray:
    """
    Performs standard 2D discrete spatial convolution:
    S(i, j) = sum_m sum_n I(i + m, j + n) * K(m, n)
    """
    img_h, img_w = image.shape
    kh, kw = kernel.shape

    # Apply zero padding
    if padding > 0:
        padded = np.pad(image, ((padding, padding), (padding, padding)), mode='constant', constant_values=0)
    else:
        padded = image

    out_h = (img_h + 2 * padding - kh) // stride + 1
    out_w = (img_w + 2 * padding - kw) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for i in range(out_h):
        for j in range(out_w):
            r_start = i * stride
            c_start = j * stride
            patch = padded[r_start : r_start + kh, c_start : c_start + kw]
            output[i, j] = np.sum(patch * kernel)

    return output


# -------------------------------------------------------------------------
# 2. PyTorch Deep Medical Vision CNN
# -------------------------------------------------------------------------

class MedicalVisionCNN(nn.Module):
    """
    Multi-stage 2D Convolutional Neural Network for pulmonary radiograph triage.
    Demonstrates:
    - Conv2d: Spatial feature extraction with sliding learnable filters
    - BatchNorm2d: Feature normalization for fast stable convergence
    - MaxPool2d: Spatial downsampling and translation invariance
    - AdaptiveAvgPool2d: Spatial reduction prior to dense classification
    - Dropout: Regularization against co-adaptation
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 2):
        super(MedicalVisionCNN, self).__init__()

        # Conv Block 1: 64x64 -> 32x32 (16 filters)
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Block 2: 32x32 -> 16x16 (32 filters)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Block 3: 16x16 -> 8x8 (64 filters)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Spatial Aggregator: 8x8 -> 4x4
        self.gap = nn.AdaptiveAvgPool2d((4, 4))

        # Fully Connected Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.gap(x)
        logits = self.classifier(x)
        return logits

    def extract_feature_maps(self, x: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Runs forward pass and extracts intermediate activation tensor feature maps.
        """
        self.eval()
        with torch.no_grad():
            f1 = self.relu1(self.bn1(self.conv1(x)))
            p1 = self.pool1(f1)

            f2 = self.relu2(self.bn2(self.conv2(p1)))
            p2 = self.pool2(f2)

            f3 = self.relu3(self.bn3(self.conv3(p2)))
            p3 = self.pool3(f3)

            logits = self.classifier(self.gap(p3))
            probs = F.softmax(logits, dim=1)

        return {
            "conv1_features": f1[0].cpu().numpy(),  # [16, 64, 64]
            "conv2_features": f2[0].cpu().numpy(),  # [32, 32, 32]
            "conv3_features": f3[0].cpu().numpy(),  # [64, 16, 16]
            "probabilities": probs[0].cpu().numpy()  # [2]
        }


# -------------------------------------------------------------------------
# 3. Visualization Helpers (Base64 encoding for web frontend)
# -------------------------------------------------------------------------

def array_to_base64_png(arr: np.ndarray, cmap: str = "bone", title: str = None) -> str:
    """
    Renders 2D numpy array to base64 PNG data string.
    """
    fig, ax = plt.subplots(figsize=(3.5, 3.5), dpi=100)
    im = ax.imshow(arr, cmap=cmap, aspect='auto')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=10, color="#ffffff", pad=6)
    fig.patch.set_facecolor('#1e293b')
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode('utf-8')


def feature_grid_to_base64_png(features: np.ndarray, max_channels: int = 8, cmap: str = "magma", title: str = "") -> str:
    """
    Renders multiple feature map channels in a clean grid.
    features shape: [C, H, W]
    """
    num_c = min(features.shape[0], max_channels)
    rows = 2
    cols = (num_c + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2), dpi=100)
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        if i < num_c:
            axes[i].imshow(features[i], cmap=cmap)
            axes[i].set_title(f"Ch {i+1}", fontsize=8, color="#94a3b8")
        axes[i].axis('off')

    fig.suptitle(title, fontsize=11, color="#f1f5f9", y=0.98)
    fig.patch.set_facecolor('#0f172a')
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode('utf-8')
