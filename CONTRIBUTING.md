# Contributing to TomatoGrade

Thanks for your interest in TomatoGrade! Bug reports, photos that the model gets wrong, documentation fixes and code changes are all welcome.

## The most useful contribution: photos the model gets wrong

The model was trained on about 2,000 photos from one dataset, so it makes mistakes on photos taken in other conditions (see [Known limitations](README.md#known-limitations)). Reporting these cases helps the most.

Open an issue with:
- the photo, if you can share it, or a link to it
- what the app answered: grade, confidence, *Needs review* or *Confident*, or rejected as not a tomato
- what you expected
- if you know it: where the photo comes from (phone camera, market, web image, lighting, background)

Please only share photos you have the right to share.

If you run TomatoGrade yourself, the **Review** page's *Export reviewed photos* ZIP is the easiest way to share them: the photos are already sorted by their true grade, and `labels.csv` says what the model answered.

## Reporting a bug

Open an issue that explains:
- what you did (the page or API call, and the file type if it's an upload)
- what happened, with the error message or a screenshot
- what you expected
- your setup: operating system, Python version, and whether you ran it locally, with Docker or on Hugging Face Spaces

## Setting up the project

```bash
git clone https://github.com/NKWIMI/tomatograde.git
cd tomatograde
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest                       # all tests should pass
uvicorn app.main:app --port 7860       # open http://localhost:7860
```

The first start downloads the ImageNet weights of the "is this a tomato?" gate (about 22 MB), so you need internet once. To work without it, set `TOMATO_GATE=0`.

## Where things are

| Path | What it does |
|---|---|
| `app/main.py` | FastAPI routes, input validation, review rules |
| `app/model.py` | Grader, Grad-CAM, tomato gate, unusual-photo score |
| `app/ood_calibration.py` | Calibrates the unusual-photo check and stores it in the checkpoint |
| `app/threshold_report.py` | Helps choose `REVIEW_THRESHOLD` from labelled photos |
| `app/db.py` | SQLite history, human reviews, saved photos and dashboard statistics |
| `app/static/` | The web pages (plain HTML, CSS and JavaScript, no build step) |
| `train.py` | Fine-tunes the model, in Google Colab with a GPU |
| `tests/` | pytest tests, using a tiny untrained model and a temporary database |

## Making a change

1. Fork the repository and create a branch from `main`, for example `fix-batch-error-message`.
2. Keep each pull request to one topic. Small pull requests are reviewed faster.
3. Add or update tests for what you changed. The tests must not download anything or need the real model: follow `tests/test_tomato_check.py`, which uses a fake gate.
4. Run `python -m pytest` and make sure everything passes. GitHub Actions also runs the tests on every pull request.
5. Update `README.md` if you changed behaviour, an API response, or a setting.
6. Open the pull request: explain what changed and why, and include a screenshot for changes to the pages.

### Style

- Follow the style of the code around your change: type hints, short docstrings that explain *why*, and clear names.
- Keep dependencies small. Talk about a new package in an issue before you add it.
- The pages must keep working in light and dark mode and on a phone screen.

### Changes to the model or thresholds

If your change affects predictions, say so in the pull request with numbers measured on the validation photos. Examples: a new checkpoint, a different threshold, or a change to preprocessing or the gate.
- For the review threshold: run `python -m app.threshold_report --data data/val` and paste the table.
- For the unusual-photo check: run `python -m app.ood_calibration --train data/train --val data/val --negatives <folder>` and paste the output.
- For a new checkpoint: give the validation accuracy and the dataset you used, and confirm you may share the training data under its license.

## License

By contributing, you agree that your contributions are released under the project's [MIT License](LICENSE).

## Questions

If something is unclear, open an issue. Questions are welcome too.
