---
title: TomatoGrade
emoji: 🍅
colorFrom: red
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🍅 TomatoGrade: tomato quality inspection with explainable AI

A full-stack AI application that grades tomato quality from photos with a fine-tuned CNN (PyTorch), explains each decision with **Grad-CAM**, flags uncertain cases for human review, and keeps a searchable inspection history with a quality dashboard.

Based on my research paper *"A Cost-Aware Comparative Study of Deep Learning Models for Industrial Tomato Quality Grading."*

**Live demo:** _add your Hugging Face Spaces link here_

_Add screenshots here: Grader, Dashboard, History._

## Features
| Page | What it does |
|---|---|
| **Grader** | Upload one photo (or use the phone camera): grade, confidence, all class probabilities and a Grad-CAM heatmap showing where the model looked |
| **Batch** | Grade up to 20 images at once, with a summary per grade; bad files are reported without stopping the batch |
| **History** | Every inspection saved in SQLite with a thumbnail; filter by grade or "needs review", paginate, export to CSV |
| **Dashboard** | Total inspected, average confidence, human-review rate, latency, grade distribution and inspections per day |
| **About** | Live model card (architecture, parameters, classes, validation accuracy) and how the system works |
| **API docs** | Interactive Swagger documentation at `/docs` |

**Human-in-the-loop:** predictions below a confidence threshold (default 60%, set with `REVIEW_THRESHOLD`) are flagged *Needs review* instead of being trusted blindly.

## Architecture
```
Browser (4 pages, vanilla JS) ──► FastAPI
                                    ├── /api/predict        CNN inference (+ Grad-CAM)
                                    ├── /api/predict/batch  up to 20 images
                                    ├── /api/history        filter · paginate · CSV export
                                    ├── /api/stats          dashboard aggregates
                                    └── /api/model, /health model card & status
                                 PyTorch model (loaded once) · SQLite history
Packaged with Docker · deployed on Hugging Face Spaces
```

## Tech stack
Python · PyTorch · torchvision · FastAPI · SQLite · Grad-CAM · HTML/CSS/JavaScript · Docker · pytest · Hugging Face Spaces

## API
| Method | Path | Description |
|---|---|---|
| POST | `/api/predict` | Grade one image (`file`); add `explain=true` for a Grad-CAM heatmap |
| POST | `/api/predict/batch` | Grade up to 20 images (`files`) |
| GET | `/api/history` | List inspections (`limit`, `offset`, `label`, `review_only`) |
| GET | `/api/history/export.csv` | Download the full history as CSV |
| DELETE | `/api/history` | Clear the history |
| GET | `/api/stats` | Dashboard numbers (`days` = 1–90) |
| GET | `/api/model` | Model card |
| GET | `/health` | Service and model status |

```bash
curl -F "file=@tomato.jpg" -F "explain=true" http://localhost:7860/api/predict
```

## Run locally
```bash
pip install -r requirements-dev.txt
python -m pytest                      # 14 automated tests
uvicorn app.main:app --port 7860      # open http://localhost:7860
```

## Train the model
One folder per grade:
```
data/train/ripe/  data/train/unripe/  data/train/damaged/ ...
data/val/ripe/    data/val/unripe/    data/val/damaged/   ...
```
Then, ideally in Google Colab with a free GPU:
```bash
python train.py --data data --epochs 10 --arch mobilenet_v3_small   # or resnet18
```
This saves `model/tomato_grader.pt` with the class names and validation accuracy, which the app shows on the About page.

## Run with Docker
```bash
docker build -t tomatograde .
docker run -p 7860:7860 tomatograde
```

## Configuration
| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `model/tomato_grader.pt` | Trained checkpoint |
| `DB_PATH` | `storage/history.db` | SQLite history file |
| `REVIEW_THRESHOLD` | `0.6` | Below this confidence, a prediction is flagged for review |

Note: on free Hugging Face Spaces the disk is temporary, so history resets when the Space restarts.

## Engineering details
- Model loaded once at startup; the server stays up and reports the problem on `/health` if loading fails
- Grad-CAM implemented with PyTorch hooks on the last convolutional block (MobileNetV3 and ResNet18)
- Input validation: file type, 5 MB limit, corrupt images, batch size
- Structured logging of every prediction (grade, confidence, review flag, latency)
- Accessible charts: colorblind-checked grade colors, direct labels, hover tooltips and a table view; light and dark mode
- 14 automated tests covering every endpoint and both architectures, using a temporary model and database

## Results
_Add your validation accuracy, a confusion matrix and example predictions with heatmaps here._
