"""
VisionSeq AI - Real-World Dual-Domain CNN & RNN Live Studio
FastAPI Web Application running on Port 8090
"""

import os
import io
import zipfile
import base64
import socket
from contextlib import asynccontextmanager
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from visionseq.datasets import (
    generate_chest_xray_image,
    get_sample_chest_cases,
    generate_market_time_series,
    create_time_series_windows
)
from visionseq.cnn_model import (
    MedicalVisionCNN,
    PRESET_KERNELS,
    apply_convolution_2d,
    array_to_base64_png,
    feature_grid_to_base64_png
)
from visionseq.rnn_model import (
    MarketForecasterRNN,
    compute_forecasting_metrics,
    explain_cell_mechanics
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ZIP_BUNDLE_PATH = os.path.join(BASE_DIR, "VisionSeq_AI_Project_Bundle.zip")
HOST = os.getenv("VISIONSEQ_HOST", "127.0.0.1")
PORT = int(os.getenv("VISIONSEQ_PORT", "8090"))

# Global model cache
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_model: Optional[MedicalVisionCNN] = None
rnn_models: Dict[str, MarketForecasterRNN] = {}
scaler_bounds = (10.0, 200.0)


def find_available_port(host: str, preferred_port: int) -> int:
    for port in range(preferred_port, preferred_port + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise OSError(f"No available port found from {preferred_port} to {preferred_port + 99}")


def load_cached_models():
    global cnn_model, rnn_models, scaler_bounds
    # Load CNN
    cnn_path = os.path.join(DATA_DIR, "cnn_weights.pth")
    cnn_model = MedicalVisionCNN()
    if os.path.exists(cnn_path):
        cnn_model.load_state_dict(torch.load(cnn_path, map_location=DEVICE))
        print(f"Loaded CNN weights from {cnn_path}")
    cnn_model.to(DEVICE)
    cnn_model.eval()

    # Load RNN variants
    for ctype in ["RNN", "LSTM", "GRU"]:
        path = os.path.join(DATA_DIR, f"{ctype.lower()}_weights.pth")
        m = MarketForecasterRNN(cell_type=ctype)
        if os.path.exists(path):
            m.load_state_dict(torch.load(path, map_location=DEVICE))
            print(f"Loaded {ctype} weights from {path}")
        m.to(DEVICE)
        m.eval()
        rnn_models[ctype] = m

    # Scaler
    scaler_path = os.path.join(DATA_DIR, "scaler_bounds.npy")
    if os.path.exists(scaler_path):
        b = np.load(scaler_path)
        scaler_bounds = (float(b[0]), float(b[1]))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_cached_models()
    print(f"VisionSeq AI is available at http://{HOST}:{PORT}")
    yield


app = FastAPI(
    title="VisionSeq AI - Real-World CNN & RNN Dual Studio",
    description="Interactive Live Deep Learning Platform for Computer Vision & Temporal Sequence Forecasting",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static and templates
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


# -------------------------------------------------------------------------
# Web Page Route
# -------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    cases = get_sample_chest_cases()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "cases": cases,
            "kernels": PRESET_KERNELS,
            "device": str(DEVICE),
            "port": PORT
        }
    )


# -------------------------------------------------------------------------
# CNN Endpoints
# -------------------------------------------------------------------------

class CNNClassifyRequest(BaseModel):
    case_id: Optional[str] = "CASE-201"
    custom_seed: Optional[int] = None
    is_pneumonia: Optional[bool] = None


@app.get("/api/cnn/cases")
async def api_cnn_cases():
    return {"cases": get_sample_chest_cases()}


@app.post("/api/cnn/classify")
async def api_cnn_classify(req: CNNClassifyRequest):
    cases = {c["id"]: c for c in get_sample_chest_cases()}
    
    if req.case_id in cases:
        case = cases[req.case_id]
        img = generate_chest_xray_image(is_pneumonia=case["is_pneumonia"], seed=case["seed"])
        case_name = case["name"]
        clinical_note = case["description"]
        ground_truth = case["type"]
    else:
        # Custom generated
        is_p = req.is_pneumonia if req.is_pneumonia is not None else False
        s = req.custom_seed if req.custom_seed is not None else 42
        img = generate_chest_xray_image(is_pneumonia=is_p, seed=s)
        case_name = f"Custom Patient Radiograph (Seed {s})"
        clinical_note = "User-customized synthetic anatomical chest radiograph."
        ground_truth = "Pneumonia" if is_p else "Normal"

    # Input tensor
    inp_t = torch.tensor(img[np.newaxis, np.newaxis, ...], dtype=torch.float32).to(DEVICE)
    
    # Forward pass and feature maps
    feature_data = cnn_model.extract_feature_maps(inp_t)
    probs = feature_data["probabilities"]
    normal_prob = float(probs[0])
    pneumonia_prob = float(probs[1])
    pred_idx = int(np.argmax(probs))
    pred_class = "Pneumonia" if pred_idx == 1 else "Normal"
    confidence = float(probs[pred_idx] * 100.0)

    # Base64 images
    orig_b64 = array_to_base64_png(img, cmap="bone", title=f"Raw Radiograph: {case_name}")
    fmap1_b64 = feature_grid_to_base64_png(feature_data["conv1_features"], max_channels=8, cmap="viridis", title="Conv Block 1: Low-Level Edges & Boundaries (64x64)")
    fmap2_b64 = feature_grid_to_base64_png(feature_data["conv2_features"], max_channels=8, cmap="plasma", title="Conv Block 2: Mid-Level Texture & Opacities (32x32)")
    fmap3_b64 = feature_grid_to_base64_png(feature_data["conv3_features"], max_channels=8, cmap="magma", title="Conv Block 3: High-Level Pathology Patterns (16x16)")

    return {
        "case_id": req.case_id,
        "case_name": case_name,
        "clinical_note": clinical_note,
        "ground_truth": ground_truth,
        "prediction": pred_class,
        "confidence": round(confidence, 2),
        "is_correct": (pred_class == ground_truth),
        "probabilities": {
            "Normal": round(normal_prob * 100.0, 2),
            "Pneumonia": round(pneumonia_prob * 100.0, 2)
        },
        "images": {
            "original": orig_b64,
            "fmap_conv1": fmap1_b64,
            "fmap_conv2": fmap2_b64,
            "fmap_conv3": fmap3_b64
        }
    }


class FilterRequest(BaseModel):
    case_id: str = "CASE-101"
    kernel_type: str = "sobel_horizontal"
    custom_matrix: Optional[List[List[float]]] = None


@app.post("/api/cnn/filter")
async def api_cnn_filter(req: FilterRequest):
    cases = {c["id"]: c for c in get_sample_chest_cases()}
    case = cases.get(req.case_id, cases["CASE-101"])
    img = generate_chest_xray_image(is_pneumonia=case["is_pneumonia"], seed=case["seed"])

    if req.kernel_type == "custom" and req.custom_matrix:
        kernel = np.array(req.custom_matrix, dtype=np.float32)
        kernel_name = "Custom 3x3 Convolution Kernel"
        kernel_desc = "User-defined spatial convolution filter matrix."
    elif req.kernel_type in PRESET_KERNELS:
        kernel = PRESET_KERNELS[req.kernel_type]["kernel"]
        kernel_name = PRESET_KERNELS[req.kernel_type]["name"]
        kernel_desc = PRESET_KERNELS[req.kernel_type]["description"]
    else:
        kernel = PRESET_KERNELS["sobel_horizontal"]["kernel"]
        kernel_name = PRESET_KERNELS["sobel_horizontal"]["name"]
        kernel_desc = PRESET_KERNELS["sobel_horizontal"]["description"]

    # Apply discrete 2D spatial convolution
    filtered_img = apply_convolution_2d(img, kernel, padding=1, stride=1)
    
    # Clip / normalize for display
    f_min, f_max = filtered_img.min(), filtered_img.max()
    if f_max > f_min:
        norm_filtered = (filtered_img - f_min) / (f_max - f_min)
    else:
        norm_filtered = filtered_img

    input_b64 = array_to_base64_png(img, cmap="bone", title=f"Input: {case['name']}")
    filtered_b64 = array_to_base64_png(norm_filtered, cmap="inferno", title=f"Filtered: {kernel_name}")

    return {
        "kernel_name": kernel_name,
        "kernel_desc": kernel_desc,
        "kernel_matrix": kernel.round(3).tolist(),
        "input_image": input_b64,
        "filtered_image": filtered_b64,
        "stats": {
            "min_val": round(float(f_min), 4),
            "max_val": round(float(f_max), 4),
            "mean_val": round(float(np.mean(filtered_img)), 4)
        }
    }


# -------------------------------------------------------------------------
# RNN Endpoints
# -------------------------------------------------------------------------

class RNNForecastRequest(BaseModel):
    asset: str = "Energy_Index"
    cell_type: str = "LSTM"  # 'RNN', 'LSTM', 'GRU', or 'COMPARE_ALL'
    window_size: int = 30
    horizon: int = 10
    seed: int = 42


@app.get("/api/rnn/series")
async def api_rnn_series(asset: str = "Energy_Index", seed: int = 42):
    return generate_market_time_series(num_days=180, asset=asset, seed=seed)


@app.post("/api/rnn/forecast")
async def api_rnn_forecast(req: RNNForecastRequest):
    market_data = generate_market_time_series(num_days=180, asset=req.asset, seed=req.seed)
    prices = np.array(market_data["prices"])
    total_len = len(prices)

    # Test window: past window_size days leading up to last horizon days
    # We want to test on the final horizon days (ground truth vs predictions)
    test_idx = total_len - req.horizon
    input_window = prices[test_idx - req.window_size : test_idx]
    ground_truth = prices[test_idx : test_idx + req.horizon]

    min_p, max_p = scaler_bounds
    # Scale input window
    norm_window = (input_window - min_p) / (max_p - min_p + 1e-8)
    inp_t = torch.tensor(norm_window[np.newaxis, :, np.newaxis], dtype=torch.float32).to(DEVICE)

    def run_inference(ctype: str):
        model = rnn_models[ctype]
        with torch.no_grad():
            pred_norm = model(inp_t)[0].cpu().numpy()
        # Invert scale
        pred_prices = pred_norm * (max_p - min_p) + min_p
        metrics = compute_forecasting_metrics(ground_truth, pred_prices)
        explanation = explain_cell_mechanics(ctype)
        return {
            "cell_type": ctype,
            "forecast": pred_prices.round(2).tolist(),
            "metrics": metrics,
            "explanation": explanation
        }

    results = {}
    if req.cell_type == "COMPARE_ALL":
        for c in ["RNN", "LSTM", "GRU"]:
            results[c] = run_inference(c)
    else:
        results[req.cell_type] = run_inference(req.cell_type)

    # History labels
    history_dates = market_data["dates"][test_idx - req.window_size : test_idx]
    forecast_dates = market_data["dates"][test_idx : test_idx + req.horizon]

    return {
        "asset": req.asset,
        "window_size": req.window_size,
        "horizon": req.horizon,
        "history_prices": input_window.round(2).tolist(),
        "history_dates": history_dates,
        "ground_truth_prices": ground_truth.round(2).tolist(),
        "forecast_dates": forecast_dates,
        "results": results
    }


# -------------------------------------------------------------------------
# Download ZIP Bundle
# -------------------------------------------------------------------------

@app.get("/download/bundle.zip")
async def download_bundle():
    # If bundle does not exist, package on the fly
    if not os.path.exists(ZIP_BUNDLE_PATH):
        package_project_zip()
    return FileResponse(
        ZIP_BUNDLE_PATH,
        media_type="application/zip",
        filename="VisionSeq_AI_Project_Bundle.zip"
    )


def package_project_zip():
    with zipfile.ZipFile(ZIP_BUNDLE_PATH, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(BASE_DIR):
            # Skip caches and zip itself
            dirs[:] = [d for d in dirs if d not in {
                "__pycache__", ".git", ".venv", "venv", ".github"
            }]
            if "__pycache__" in root or ".git" in root or "venv" in root or ".github" in root:
                continue
            for file in files:
                if file.endswith(".zip") or file.endswith(".pyc") or file == ".env" or file.startswith(".env."):
                    continue
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, BASE_DIR)
                zipf.write(full_path, os.path.join("VisionSeq_AI_Live_Project", rel_path))
    print(f"Created ZIP bundle at {ZIP_BUNDLE_PATH}")


if __name__ == "__main__":
    import uvicorn
    selected_port = find_available_port(HOST, PORT)
    if selected_port != PORT:
        print(f"Port {PORT} is in use; using available port {selected_port}")
    uvicorn.run(app, host=HOST, port=selected_port)
