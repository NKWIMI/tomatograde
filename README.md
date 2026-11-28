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

[![tests](https://github.com/NKWIMI/tomatograde/actions/workflows/tests.yml/badge.svg)](https://github.com/NKWIMI/tomatograde/actions/workflows/tests.yml)
![validation accuracy](https://img.shields.io/badge/validation%20accuracy-97.5%25-brightgreen)

A full-stack AI application that grades tomato quality from photos with a fine-tuned CNN (PyTorch), explains each decision with **Grad-CAM**, flags uncertain cases for human review, and keeps a searchable inspection history with a quality dashboard.

Based on my research paper *"A Cost-Aware Comparative Study of Deep Learning Models for Industrial Tomato Quality Grading."*

## Features
| Page | What it does |
|---|---|
| **Grader** | Upload one photo (or use the phone camera): grade, confidence, all class probabilities and a Grad-CAM heatmap showing where the model looked |
| **Batch** | Grade up to 20 images at once, with a summary per grade; bad files are reported without stopping the batch |
| **History** | Every inspection saved in SQLite with a thumbnail; filter by grade or "needs review", paginate, export to CSV |
| **Dashboard** | Total inspected, average confidence, human-review rate, latency, grade distribution and inspections per day |
| **About** | Live model card (architecture, parameters, classes, validation accuracy) and how the system works |
| **API docs** | Interactive Swagger documentation at `/docs` |

**Not-a-tomato check:** images that don't look like the training tomatoes (screenshots, other objects) are rejected with a clear message instead of being graded, and are not saved to the history. See [Rejecting images that are not tomatoes](#rejecting-images-that-are-not-tomatoes).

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
python -m pytest                      # 27 automated tests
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
This saves `model/tomato_grader.pt` with the class names and validation accuracy, which the app shows on the About page. It also calibrates the not-a-tomato check and stores it in the same file.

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
| `NOT_TOMATO_THRESHOLD` | from the checkpoint | Override the not-a-tomato threshold (higher = rejects fewer images) |

Note: on free Hugging Face Spaces the disk is temporary, so history resets when the Space restarts.

## Engineering details
- Model loaded once at startup; the server stays up and reports the problem on `/health` if loading fails
- Grad-CAM implemented with PyTorch hooks on the last convolutional block (MobileNetV3 and ResNet18)
- Input validation: file type, 5 MB limit, corrupt images, batch size
- Structured logging of every prediction (grade, confidence, review flag, latency)
- Accessible charts: colorblind-checked grade colors, direct labels, hover tooltips and a table view; light and dark mode
- 27 automated tests covering every endpoint and both architectures, using a temporary model and database

## Results
The model shipped in `model/tomato_grader.pt` was trained in Google Colab on the [Tomato Quality Classification](https://huggingface.co/datasets/Project-AgML/tomato_quality_classification) dataset (Khatun et al., 2023, CC-BY-4.0): **1,986 real tomato photos**, split 80/20 (stratified, seed 42) into **1,588 for training** and **398 for validation**. The validation photos were never used for training.

| | |
|---|---|
| Model | MobileNetV3-Small, pretrained on ImageNet, fine-tuned (transfer learning) |
| Classes | `fresh`, `rotten` |
| **Validation accuracy** | **97.5%** (388 of 398 photos graded correctly) |
| Uncertain predictions | Below 60% confidence → flagged *Needs review* for a human |

The accuracy is stored inside the model file and shown live on the app's **About** page. All tests run automatically on every push with GitHub Actions.

## Known limitations
While recording the demo video, I tested the app on photos that look different from the training data, and found two failure cases:

| Input | Expected | Model output | Why it happens |
|---|---|---|---|
| A tomato covered in white-grey mould, on a white background | Rotten | **Fresh, 76.5%**, not flagged for review | The training photos rarely show this kind of mould on a light background, so the model has not learned it |
| A screenshot of a mobile app (not a tomato) | Rejected | **Fresh, 76.4%** | The model only knows two classes, so it must answer *fresh* or *rotten* for any image |

Both results were above the 60% review threshold, so the *Needs review* flag did not catch them. The 97.5% accuracy above is measured on photos similar to the training set; it does not cover these cases.

**Planned improvements**
- Add more varied training photos: different moulds, backgrounds and lighting
- ~~Add a check that rejects images that are not tomatoes, before grading~~ (added, see below)
- Choose the review threshold from data (tool added, see below)

**Choosing the review threshold from data**

A higher threshold catches more mistakes but sends more photos to a human. To see this trade-off on labelled photos (one sub-folder per class, like `data/val`):

```bash
python -m app.threshold_report --data data/val --csv threshold_report.csv
```

For each threshold from 0.50 to 0.95, it prints how many photos would be flagged *Needs review*, how many wrong predictions would still pass, and the accuracy of the photos accepted automatically. Then set the chosen value with `REVIEW_THRESHOLD`.

## Rejecting images that are not tomatoes
The grader only knows `fresh` and `rotten`, so on its own it must choose one of them for any image. That's how the screenshot got *Fresh, 76.4%*. A check now runs before grading:

1. When it's calibrated, the app stores the average backbone feature vector of the training photos for each class (one centroid per class) in the checkpoint.
2. Each uploaded image gets a score: `1 - best cosine similarity to a centroid`.
3. If the score is above a threshold, `/api/predict` returns **422** *"this does not look like a tomato"*. The image is not graded and not saved to the history. In a batch it's reported in `errors`.

The threshold is chosen so that 99% of the real validation tomato photos pass. `train.py` does this automatically. For a model you already have, such as the shipped `model/tomato_grader.pt`, run:

```bash
python -m app.ood_calibration --train data/train --val data/val
# optional: measure how many non-tomato images are rejected, and keep 98% of tomatoes
python -m app.ood_calibration --train data/train --val data/val --negatives data/not_tomato --keep 98
```

The shipped model is calibrated with `--keep 98`. That rejects 8 of the 397 real validation tomatoes and all 18 test non-tomato images (synthetic phone screenshots, text pages, charts, noise and plain colours). A 99% setting still let charts and noise through.

Until a checkpoint is calibrated, the check is off and `/health` reports `"tomato_check": false`. This check catches images that look clearly different from the training data. It doesn't replace adding a `not_tomato` class, or more varied tomato photos, the next time the model is retrained.
