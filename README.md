# VisionSeq AI

An interactive educational project that demonstrates a 2D CNN for synthetic chest-radiograph classification and RNN, LSTM, and GRU models for synthetic financial time-series forecasting.

## Features

- Synthetic chest-radiograph generation and CNN triage demo
- CNN convolution, pooling, and feature-map visualization
- RNN, LSTM, and GRU forecast comparison
- FastAPI web interface and terminal CLI
- Pretrained checkpoint files and synthetic data-generation utilities

## Screenshots

### CNN medical image dashboard

![VisionSeq AI CNN dashboard](images/visionseq-dashboard.png)

### RNN, LSTM, and GRU market forecasting dashboard

![VisionSeq AI recurrent forecasting dashboard](images/visionseq-rnn.png)

## Technologies Used

| Area | Technologies |
| --- | --- |
| Programming language | Python 3.10+ |
| Deep learning | PyTorch, TorchVision-compatible tensor operations, NumPy |
| CNN | 2D convolution, batch normalization, ReLU, max pooling, adaptive average pooling |
| Recurrent models | Vanilla RNN, LSTM, GRU |
| Web backend | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML5, CSS3, JavaScript, Jinja2 templates, Tailwind-style utility CSS, Chart.js |
| Data visualization | Matplotlib, NumPy |
| Model checkpoints | PyTorch `.pth` state dictionaries, NumPy `.npy` scaler data |
| Development tools | Git, GitHub, PowerShell |

## Important

The radiographs and market data are synthetic. This project is not for clinical diagnosis, medical treatment decisions, or real financial trading.

## Requirements

- Python 3.10 or newer

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the web application

```powershell
python app.py
```

Open `http://127.0.0.1:8090`. Set `VISIONSEQ_HOST` or `VISIONSEQ_PORT` to override the default local address or port.

## Run the CLI demo

```powershell
python demo_cli.py
```

## Retrain the models

```powershell
python -m visionseq.train_models
```

## Project structure

- `app.py`: FastAPI web application
- `demo_cli.py`: Terminal demonstration
- `visionseq/`: Models, datasets, and training utilities
- `data/`: Pretrained PyTorch checkpoints and scaler bounds
- `templates/` and `static/`: Web interface
