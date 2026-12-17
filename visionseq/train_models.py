"""
VisionSeq AI - Model Pre-training & Checkpoint Generator
Trains lightweight yet accurate CNN and RNN/LSTM/GRU models and saves checkpoints.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from visionseq.datasets import generate_cnn_training_dataset, generate_market_time_series, create_time_series_windows
from visionseq.cnn_model import MedicalVisionCNN
from visionseq.rnn_model import MarketForecasterRNN


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def train_cnn(save_path: str = "data/cnn_weights.pth", epochs: int = 15, batch_size: int = 32):
    print("--- Training MedicalVisionCNN ---")
    X, y = generate_cnn_training_dataset(num_samples=400, seed=42)
    
    # Split train/val
    X_train, y_train = torch.tensor(X[:320]), torch.tensor(y[:320])
    X_val, y_val = torch.tensor(X[320:]), torch.tensor(y[320:])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    model = MedicalVisionCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(by)
            preds = logits.argmax(dim=1)
            correct += (preds == by).sum().item()
            total += len(by)

        train_acc = correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                v_logits = model(vx)
                v_preds = v_logits.argmax(dim=1)
                val_correct += (v_preds == vy).sum().item()
                val_total += len(vy)

        val_acc = val_correct / val_total
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"CNN Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/total:.4f}, Train Acc: {train_acc*100:.1f}%, Val Acc: {val_acc*100:.1f}%")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"CNN model weights saved to {save_path}")
    return model


def train_rnn_variants(data_dir: str = "data", epochs: int = 40, batch_size: int = 16):
    print("--- Training Recurrent Models (RNN, LSTM, GRU) ---")
    market_data = generate_market_time_series(num_days=250, asset="Energy_Index", seed=42)
    prices = np.array(market_data["prices"])

    X, y, min_p, max_p = create_time_series_windows(prices, window_size=30, horizon=10)
    
    # Train/Val split
    split = int(len(X) * 0.8)
    X_train, y_train = torch.tensor(X[:split]), torch.tensor(y[:split])
    X_val, y_val = torch.tensor(X[split:]), torch.tensor(y[split:])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    models = {
        "RNN": MarketForecasterRNN(cell_type="RNN"),
        "LSTM": MarketForecasterRNN(cell_type="LSTM"),
        "GRU": MarketForecasterRNN(cell_type="GRU")
    }

    criterion = nn.MSELoss()

    for name, model in models.items():
        print(f"Training {name} Forecaster...")
        optimizer = optim.Adam(model.parameters(), lr=0.005)
        for epoch in range(epochs):
            model.train()
            for bx, by in train_loader:
                optimizer.zero_grad()
                preds = model(bx)
                loss = criterion(preds, by)
                loss.backward()
                # Gradient clipping to stabilize Vanilla RNN
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val)
            val_mse = criterion(val_preds, y_val).item()
        print(f"{name} Final Val MSE (normalized): {val_mse:.6f}")

        save_path = os.path.join(data_dir, f"{name.lower()}_weights.pth")
        torch.save(model.state_dict(), save_path)
        print(f"{name} weights saved to {save_path}")

    # Save scaler bounds
    np.save(os.path.join(data_dir, "scaler_bounds.npy"), np.array([min_p, max_p]))
    print("Market series scaler bounds saved.")


if __name__ == "__main__":
    train_cnn(os.path.join(DATA_DIR, "cnn_weights.pth"), epochs=15)
    train_rnn_variants(DATA_DIR, epochs=35)
    print("All models successfully trained and cached!")
