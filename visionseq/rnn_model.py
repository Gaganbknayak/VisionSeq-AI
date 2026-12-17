"""
VisionSeq AI - Real-World Sequential Time-Series Forecaster (RNN / LSTM / GRU)
Implements:
1. Vanilla RNN (Elman Network) - Demonstrates vanishing gradient dynamics
2. LSTM (Long Short-Term Memory) - Gated cell state with additive constant error carousel
3. GRU (Gated Recurrent Unit) - Streamlined 2-gate architecture (reset & update)
4. Multi-step forward forecasting, confidence bounds, and comparative performance metrics
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple


class MarketForecasterRNN(nn.Module):
    """
    Recurrent sequence predictor supporting Vanilla RNN, LSTM, and GRU engines.
    
    Args:
        cell_type: 'RNN', 'LSTM', or 'GRU'
        input_size: Number of features per time step (1 for raw price)
        hidden_size: Dimensionality of recurrent memory representation (e.g., 64)
        num_layers: Stacked recurrent depth (e.g., 2)
        horizon: Multi-step future forecast horizon (e.g., 10 days)
        dropout: Regularization dropout between stacked layers
    """
    def __init__(self, cell_type: str = "LSTM", input_size: int = 1, hidden_size: int = 64, 
                 num_layers: int = 2, horizon: int = 10, dropout: float = 0.2):
        super(MarketForecasterRNN, self).__init__()
        self.cell_type = cell_type.upper()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon

        drop_val = dropout if num_layers > 1 else 0.0

        if self.cell_type == "LSTM":
            self.rnn = nn.LSTM(input_size=input_size, hidden_size=hidden_size, 
                               num_layers=num_layers, batch_first=True, dropout=drop_val)
        elif self.cell_type == "GRU":
            self.rnn = nn.GRU(input_size=input_size, hidden_size=hidden_size, 
                              num_layers=num_layers, batch_first=True, dropout=drop_val)
        else:  # Vanilla RNN
            self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, 
                              num_layers=num_layers, batch_first=True, dropout=drop_val, nonlinearity='tanh')

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through sequence.
        x: [Batch, Sequence_Length, Input_Dim]
        Output: [Batch, Horizon]
        """
        if self.cell_type == "LSTM":
            out, (h_n, c_n) = self.rnn(x)
            # Use last step hidden state of top layer
            last_hidden = h_n[-1]
        else:
            out, h_n = self.rnn(x)
            last_hidden = h_n[-1]

        preds = self.head(last_hidden)
        return preds


def compute_forecasting_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes standard econometric & machine learning time-series metrics:
    - MSE (Mean Squared Error)
    - RMSE (Root Mean Squared Error)
    - MAE (Mean Absolute Error)
    - MAPE (Mean Absolute Percentage Error)
    - Directional Accuracy (% correct trend direction)
    """
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    
    # Avoid division by zero in MAPE
    denom = np.where(np.abs(y_true) < 1e-6, 1.0, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

    # Directional Accuracy (comparing step-to-step slopes)
    if len(y_true) > 1:
        true_diff = np.diff(y_true)
        pred_diff = np.diff(y_pred)
        direction_match = np.sign(true_diff) == np.sign(pred_diff)
        dir_acc = float(np.mean(direction_match) * 100.0)
    else:
        dir_acc = 100.0

    return {
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 2),
        "dir_acc": round(dir_acc, 1)
    }


def explain_cell_mechanics(cell_type: str) -> Dict[str, Any]:
    """
    Returns educational architecture breakdown and gradient properties for the selected cell.
    """
    c = cell_type.upper()
    if c == "RNN":
        return {
            "title": "Vanilla Elman RNN (1990)",
            "recurrence_formula": "h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)",
            "memory_type": "Single transient hidden state h_t",
            "gates": "None (unregulated recurrence)",
            "gradient_behavior": "Vulnerable to vanishing & exploding gradients over sequence lengths > 15-20 steps due to repeated matrix multiplication W_hh.",
            "pros": "Minimal parameter count, fastest computational speed per step.",
            "cons": "Catastrophic forgetting of distant temporal context; poor long-term dependency tracking."
        }
    elif c == "LSTM":
        return {
            "title": "Long Short-Term Memory (Hochreiter & Schmidhuber 1997)",
            "recurrence_formula": "C_t = f_t * C_{t-1} + i_t * C~_t,  h_t = o_t * tanh(C_t)",
            "memory_type": "Dual memory: Long-term Cell State (C_t) + Short-term Hidden State (h_t)",
            "gates": "3 Gates: Forget Gate (f_t), Input Gate (i_t), Output Gate (o_t)",
            "gradient_behavior": "Constant Error Carousel: Additive C_t update allows gradients to flow across hundreds of steps without decaying to zero.",
            "pros": "Superior long-range temporal retention, robust across long financial/sensor cycles.",
            "cons": "Higher parameter count (4x weights of vanilla RNN), slower training latency."
        }
    else:  # GRU
        return {
            "title": "Gated Recurrent Unit (Cho et al. 2014)",
            "recurrence_formula": "h_t = (1 - z_t) * h_{t-1} + z_t * h~_t",
            "memory_type": "Single gated hidden state h_t with internal modulation",
            "gates": "2 Gates: Reset Gate (r_t), Update Gate (z_t)",
            "gradient_behavior": "Additive blend via update gate z_t ensures long-term gradient flow without separate cell state.",
            "pros": "25% fewer parameters than LSTM, faster convergence, comparable empirical accuracy.",
            "cons": "Slightly less expressive than LSTM for extreme sequence lengths (> 500 steps)."
        }
