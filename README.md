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
[![live demo](https://img.shields.io/badge/live%20demo-tomatograde.onrender.com-c8321e)](https://tomatograde.onrender.com)

A full-stack AI application that grades tomato quality from photos with a fine-tuned CNN (PyTorch), explains each decision with **Grad-CAM**, flags uncertain cases for human review, and keeps a searchable inspection history with a quality dashboard.

**🚀 Live demo: [tomatograde.onrender.com](https://tomatograde.onrender.com)**. It's on a free server that sleeps when unused, so the first visit can take about a minute to wake up.

Based on my research paper *"A Cost-Aware Comparative Study of Deep Learning Models for Industrial Tomato Quality Grading."*

## Features
| Page | What it does |
|---|---|
| **Grader** | Upload one photo (or use the phone camera): grade, confidence, all class probabilities and a Grad-CAM heatmap showing where the model looked |
| **Batch** | Grade up to 20 images at once, with a summary per grade; bad files are reported without stopping the batch |
| **History** | Every inspection saved in SQLite with a thumbnail; filter by grade or review status, see what the reviewer said, paginate, export to CSV |
| **Review** | Queue of flagged photos: a person gives the true grade (or *Not a tomato*) with one click or key, can skip or undo, and exports the reviewed photos as a training dataset |
| **Dashboard** | Total inspected, average confidence, human-review rate, latency, grade distribution, inspections per day, and how often the model agrees with human reviewers |
| **About** | Live model card (architecture, parameters, classes, validation accuracy) and how the system works |
| **API docs** | Interactive Swagger documentation at `/docs` |

**Not-a-tomato check:** images that aren't tomatoes (screenshots, logos, documents) are rejected with a clear message instead of being graded, and are not saved to the history. Tomato photos that look unlike the training photos are graded but flagged *Needs review*. See [Rejecting images that are not tomatoes](#rejecting-images-that-are-not-tomatoes).

**Photo check:** when a grade may be unreliable, the grader says *why*, with advice the person taking the photo can act on: the photo is too dark, the tomato is overexposed, the photo is blurry, the tomato fills too little of the frame, or the model looked mostly at the background. See [Photo check](#photo-check-why-a-grade-may-be-unreliable).

**Human-in-the-loop:** predictions below a confidence threshold (default 85%, chosen with the [threshold report](#choosing-the-review-threshold-from-data), set with `REVIEW_THRESHOLD`) are flagged *Needs review* instead of being trusted blindly. A person then gives the true grade on the **Review** page. Those answers measure the model on real uploads and become new training data: see [Human review loop](#human-review-loop).

## Architecture
```
Browser (4 pages, vanilla JS) ──► FastAPI
                                    ├── /api/predict        CNN inference (+ Grad-CAM)
                                    ├── /api/predict/batch  up to 20 images
                                    ├── /api/history        filter · paginate · CSV export
                                    ├── /api/history/{id}/review   human answer · ZIP export
                                    ├── /api/stats          dashboard aggregates
                                    └── /api/model, /health model card & status
                                 PyTorch model (loaded once) · SQLite history
Packaged with Docker · deployed on Render
```

## Tech stack
Python · PyTorch · torchvision · FastAPI · SQLite · Grad-CAM · HTML/CSS/JavaScript · Docker · pytest · Render

## API
| Method | Path | Description |
|---|---|---|
| POST | `/api/predict` | Grade one image (`file`); add `explain=true` for a Grad-CAM heatmap |
| POST | `/api/predict/batch` | Grade up to 20 images (`files`) |
| GET | `/api/history` | List inspections (`limit`, `offset`, `label`, `review_only`, `status=pending\|reviewed`) |
| GET | `/api/history/export.csv` | Download the full history as CSV, including the reviewer's answers |
| POST | `/api/history/{id}/review` | Save the true grade a person gave: `{"label": "rotten"}`, `"not_tomato"`, or `null` to undo |
| GET | `/api/history/{id}/image` | The saved photo of an inspection |
| GET | `/api/review/export.zip` | Reviewed photos in one folder per true grade, plus `labels.csv` |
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
python -m pytest                      # 52 automated tests
uvicorn app.main:app --port 7860      # open http://localhost:7860
```

**On Windows**, double-click `run_tomatograde.bat`. The first time, it creates a Python environment and installs the packages (this takes a few minutes). After that, it starts the app and opens it in your browser. If the app is already running, it just opens the browser. Close its window to stop the app.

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
This saves `model/tomato_grader.pt` with the class names and validation accuracy, which the app shows on the About page. It also calibrates the unusual-photo check and stores it in the same file.

## Deploy on Render (free)
The repository includes a [`render.yaml`](render.yaml) Blueprint:
1. In the [Render dashboard](https://dashboard.render.com), click **New → Blueprint** and pick this GitHub repository.
2. Render builds the Docker image (about 10 minutes the first time) and redeploys on every push to `main`.

The app uses about 385 MB of memory, within the free plan's 512 MB. Free apps sleep after 15 minutes without visitors, so the first visit after that takes about a minute.

The YAML header at the top of this README is for Hugging Face Spaces, where Docker apps now need a PRO subscription.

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
| `SAVE_IMAGES` | `1` | Keep a copy of each uploaded photo (JPEG, 320 px short side) for review and export; `0` keeps only thumbnails |
| `IMAGE_DIR` | `storage/images` | Where those photos are kept |
| `REVIEW_THRESHOLD` | `0.85` | Below this confidence, a prediction is flagged for review |
| `TOMATO_GATE` | `1` | `0` turns off the not-a-tomato gate |
| `TOMATO_GATE_THRESHOLD` | `0.05` | Minimum ImageNet fruit-and-vegetable probability to accept an image (lower = rejects fewer images) |
| `UNUSUAL_THRESHOLD` | from the checkpoint | Override the unusual-photo threshold (higher = flags fewer photos for review) |

Note: on Render's free plan the disk is temporary, so history, reviews and saved photos reset when the app restarts or redeploys. Export them first.

## Engineering details
- Model loaded once at startup; the server stays up and reports the problem on `/health` if loading fails
- Grad-CAM implemented with PyTorch hooks on the last convolutional block (MobileNetV3 and ResNet18)
- Input validation: file type, 5 MB limit (read no further than that), 50-megapixel limit, corrupt or truncated images, batch size; uploaded file names cannot run as formulas in the CSV exports
- Structured logging of every prediction (grade, confidence, review flag, latency)
- Accessible charts: colorblind-checked grade colors, direct labels, hover tooltips and a table view; light and dark mode
- 52 automated tests covering every endpoint, both architectures and every photo-check rule, using a temporary model and database

## Results
The model shipped in `model/tomato_grader.pt` was trained in Google Colab on the [Tomato Quality Classification](https://huggingface.co/datasets/Project-AgML/tomato_quality_classification) dataset (Khatun et al., 2023, CC-BY-4.0): **1,986 real tomato photos**, split 80/20 (stratified, seed 42) into **1,588 for training** and **398 for validation**. The validation photos were never used for training.

| | |
|---|---|
| Model | MobileNetV3-Small, pretrained on ImageNet, fine-tuned (transfer learning) |
| Classes | `fresh`, `rotten` |
| **Validation accuracy** | **97.5%** (388 of 398 photos graded correctly) |
| Uncertain predictions | Below 85% confidence → flagged *Needs review* for a human |

The accuracy is stored inside the model file and shown live on the app's **About** page. All tests run automatically on every push with GitHub Actions.

## Human review loop
*Needs review* used to be a dead end: a photo was flagged, and nothing happened next. Now the loop is closed:

```
upload ─► grade ─► confident? ── yes ─► accepted
                       │ no
                       ▼
                 Review queue ─► person gives the true grade
                       │
          ┌────────────┴─────────────┐
          ▼                          ▼
  Dashboard: model vs people    Export ZIP: fresh/ rotten/ not_tomato/
  (agreement, confusion table)  ─► merge into data/train ─► train.py
```

- **Review page:** one flagged photo at a time, with the model's grade, its confidence and why it was flagged (*low confidence* or *unusual photo*). Answer with a button or a key (`1`, `2`… for each grade, `0` for *Not a tomato*, `S` to skip). Every answer can be undone. Any inspection can also be corrected later, through the API.
- **Measuring the model on real uploads:** the 97.5% accuracy is measured on photos like the training set. The dashboard shows how often the model agrees with people on real uploads, with confident and flagged grades kept apart. People mostly review the flagged photos, which are the hard ones, so one combined number would undersell the confident grades. The confusion table shows *which* mistakes happen, for example "model said fresh, person said rotten".
- **New training data:** *Export reviewed photos* downloads a ZIP with one folder per true grade, the layout `train.py` reads, plus `labels.csv` with the model's grade, its confidence and the reason it was flagged. The photos a person corrected are exactly the cases the model gets wrong, such as mould on a white background. To retrain:

```bash
unzip tomatograde_reviewed_*.zip -d reviewed
cp -r reviewed/fresh/* data/train/fresh/ && cp -r reviewed/rotten/* data/train/rotten/
python train.py --data data --epochs 10      # not_tomato/ can become a third class later
```

Uploaded photos are stored on the server for this. Set `SAVE_IMAGES=0` if photos must not be kept, and *Clear history* deletes them.

## Photo check: why a grade may be unreliable

Low confidence and the unusual-photo flag say *that* a grade is doubtful. The photo check says *why*, so the person can take a better photo instead of guessing. It runs on every graded photo (`photo_check` in the API answer) and is shown under the grade.

![Photo check on a dark photo](docs/photo-check.png)

| Problem | How it is measured | Advice shown |
|---|---|---|
| Too dark | Mean brightness below 55 (of 255) | Take it again in daylight or under a brighter lamp |
| Overexposed | More than 20% of the tomato burnt out to white (a white background alone is fine) | Avoid direct sunlight or flash on the tomato |
| Blurry | The 100 strongest edges are weak relative to the photo's contrast | Hold the camera still and tap the tomato to focus |
| Tomato too small | Tomato-coloured pixels (red, orange, yellow, green, brown) cover under 10% of the frame | Move closer so the tomato fills most of the frame |
| Model looked at the background | Under 35% of the Grad-CAM attention falls on the tomato | Use a plain background with no other objects |

**Grad-CAM as numbers, not just a picture.** A heatmap shows where the model looked, but someone has to interpret it. Following the idea of classifying detection errors from quantitative Grad-CAM features ([Kim et al., *Advanced Engineering Informatics* 71, 2026](https://doi.org/10.1016/j.aei.2025.104245)), the photo check turns the heatmap into measures: the share of attention on the tomato, and the number of separate hot spots (Grad-CAM ≥ 0.2) outside it. That paper compares attention with an annotated bounding box; a grader has no box, so the tomato's colour mask takes its place. These measures need the heatmap, so they appear only when *Explain the result* is ticked; the photo measures are always computed.

**Limits.** The thresholds are starting values from common photography limits, tested on generated photos (see `tests/test_diagnose.py`), not tuned on a labelled set of real failed photos. Every rule is one line in `app/diagnose.py`. The next step is to tune them on the photos people review: which problems most often come with a grade the reviewer corrected.

## Known limitations
While recording the demo video, I tested the app on photos that look different from the training data, and found two failure cases:

| Input | Expected | Model output | Why it happens |
|---|---|---|---|
| A tomato covered in white-grey mould, on a white background | Rotten | **Fresh, 76.5%**, not flagged for review | The training photos rarely show this kind of mould on a light background, so the model has not learned it |
| A screenshot of a mobile app (not a tomato) | Rejected | **Fresh, 76.4%** | The model only knows two classes, so it must answer *fresh* or *rotten* for any image |

Both results were above the 60% review threshold, so the *Needs review* flag did not catch them. The 97.5% accuracy above is measured on photos similar to the training set; it does not cover these cases.

**Status:** both are now handled. Screenshots are rejected by the [tomato gate](#rejecting-images-that-are-not-tomatoes). The white-mould photo is still graded *Fresh, 76.5%*, but it is now flagged *Needs review*: the review threshold was raised from 60% to 85% based on the threshold report. On the validation photos, that sends 1.5% of photos to a human instead of 1%, and leaves 1 wrong grade unflagged instead of 3. A wrong grade above 85% confidence would still not be caught.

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

Result on the 397 validation photos, which set the default to 0.85:

| Threshold | Flagged for review | Wrong grades not flagged |
|---|---|---|
| 0.60 (old default) | 4 (1.0%) | 3 |
| **0.85 (default)** | **6 (1.5%)** | **1** |
| 0.95 | 12 (3.0%) | 0 |

## Rejecting images that are not tomatoes
The grader only knows `fresh` and `rotten`, so on its own it must choose one of them for any image. That's how a screenshot got *Fresh, 76.4%*. Two checks now run alongside grading:

| Check | Question | Model | When it fires |
|---|---|---|---|
| **Tomato gate** | Is this a tomato at all? | General ImageNet MobileNetV3-Large (22 MB) | Rejects the upload: HTTP **422** *"this does not look like a tomato"*. Not graded, not saved, listed in `errors` for a batch |
| **Unusual photo** | Does it look like the training photos? | The grader's own features | Still graded, but flagged *Needs review* (`review_reasons: ["unusual_photo"]`) |

**Tomato gate.** ImageNet has no tomato class, but for a tomato photo a general classifier puts most of its probability on fruit and vegetables (bell pepper, rose hip, pomegranate…), and almost none for screenshots, logos or documents. The gate accepts an image when that probability is at least 0.05. Tested on:

| | Accepted |
|---|---|
| Real validation tomatoes | 396 of 397 |
| Tomato photos from the internet (studio shots, mould, other backgrounds) | 9 of 9 |
| Non-tomato images (phone screenshots, text pages, charts, noise, plain colours, a logo) | 0 of 20 |

On those images, tomatoes scored at least 0.10 (bottom 1%) and non-tomatoes at most 0.02. Other fruit and vegetables will pass the gate. Docker downloads the gate weights at build time; locally they are downloaded once on first start.

**Unusual photo.** For each class, `app/ood_calibration.py` stores the mean of the grader's backbone features and how much they vary (the covariance). Each image gets the **Mahalanobis distance** to the closest class mean ([Lee et al., 2018](https://arxiv.org/abs/1807.03888)). The threshold lets 99% of the real validation tomatoes through. `train.py` runs this automatically; for an existing model:

```bash
python -m app.ood_calibration --train data/train --val data/val
python -m app.ood_calibration --train data/train --val data/val --negatives data/not_tomato --keep 98
```

**Why two checks.** All ~2,000 training photos come from one setup. A studio photo of a tomato on white looks as foreign to the grader as a screenshot: the unusual-photo scores of real internet tomatoes and of non-tomato images overlapped. Rejecting on that score blocked 5 of 9 real tomatoes. So it only asks for a human check, and the general ImageNet model decides what is a tomato. 5 of the 9 internet photos are now flagged *Needs review*, including the white-mould photo from the known limitations. A similar mould photo (`tomato3`) is still graded *Fresh, 76.5%*. It's flagged only because of the 85% review threshold. More varied training photos remain the real fix.

## Contributing
Contributions are welcome, especially photos that the model grades wrongly. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report issues, set up the project and open a pull request.

## License
The code is released under the [MIT License](LICENSE). The model in `model/tomato_grader.pt` was trained on the [Tomato Quality Classification](https://huggingface.co/datasets/Project-AgML/tomato_quality_classification) dataset (Khatun et al., 2023), which is licensed under CC-BY-4.0. Credit the dataset if you reuse the model.
