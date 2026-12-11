"""Photo check: explain *why* a grade may be unreliable, in words a grader can act on.

Low confidence and the "unusual photo" flag say *that* a grade is doubtful. This module
says *why*, from two kinds of evidence:

1. The photo itself: too dark, the tomato overexposed, blurry, or the tomato fills
   too little of the frame.
2. Where the model looked: the Grad-CAM heatmap is turned into numbers (how much of
   the attention falls on the tomato, how many separate hot spots lie outside it),
   so "the model looked at the background" becomes a measured fact, not an
   impression from the picture. This follows the idea of classifying detection
   errors from quantitative Grad-CAM features (Kim et al., Advanced Engineering
   Informatics 71, 2026, 104245), adapted to a single-object grader without boxes:
   the tomato's colour mask stands in for the ground-truth box.

The thresholds are starting values from common photography limits and from tests on
generated photos, not from a labelled set of failed real photos. Each rule is one
line below, so it can be retuned as reviewed photos accumulate.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

# Each issue: what is wrong, and what the person taking the photo can do about it.
ISSUES: dict[str, tuple[str, str]] = {
    "too_dark": ("The photo is too dark.", "Take it again in daylight or under a brighter lamp."),
    "too_bright": ("The photo is overexposed.", "Avoid direct sunlight or flash on the tomato."),
    "blurry": ("The photo is blurry.", "Hold the camera still and tap the tomato to focus."),
    "tomato_too_small": ("The tomato fills too little of the photo, or its colour is washed out.",
                         "Move closer so the tomato fills most of the frame."),
    "looked_at_background": ("The model looked mostly outside the tomato.",
                             "Use a plain background with no other objects."),
}

# Rule thresholds (grey levels 0-255; fractions 0-1).
DARK_MEAN = 55          # mean brightness below this: too dark
TOMATO_BLOWN = 0.20     # more than 20% of the tomato burnt out to white: overexposed
                        # (judged on the tomato: a white background alone is fine)
SHARP_EDGE = 40.0       # strongest edges weaker than this (relative to contrast): blurry
MIN_COVERAGE = 0.10     # tomato-coloured area below 10% of the frame: too small
MIN_ON_TOMATO = 0.35    # less than 35% of Grad-CAM attention on the tomato: looked elsewhere
CAM_HOT = 0.2           # Grad-CAM value that counts as a hot spot (as in the paper)


def tomato_mask(image: Image.Image) -> np.ndarray:
    """Pixels coloured like a tomato: red, orange, yellow or green, and not grey or black.

    Rotten brown tomatoes pass too (dark orange). Plain backgrounds (white, grey,
    black, blue) do not.
    """
    h, s, v = _hsv(image)
    tomato_hue = (h <= 92) | (h >= 235)        # 0-130 deg and 330-360 deg on PIL's 0-255 scale
    return tomato_hue & (s >= 90) & (v >= 40)


def _hsv(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = np.asarray(image.convert("HSV"), dtype=np.int16)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def _edge_strength(gray: np.ndarray) -> float:
    """How sharp the strongest edges are, relative to the photo's contrast (0-255).

    Uses the 100 strongest edge pixels, so a small tomato on a plain background still
    counts, and divides by the brightness range, so a dark but sharp photo is not
    called blurry.
    """
    gx = np.abs(np.diff(gray, axis=1))[:-1, :]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    grad = np.hypot(gx, gy).ravel()
    strongest = np.partition(grad, -100)[-100:].mean()
    lo, hi = np.percentile(gray, [1, 99])
    return float(strongest / max(hi - lo, 1.0) * 255)


def _grow(mask: np.ndarray, steps: int) -> np.ndarray:
    """Widen a mask by `steps` pixels in every direction."""
    out = mask.copy()
    for _ in range(steps):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _clusters(hot: np.ndarray) -> list[np.ndarray]:
    """Groups of touching hot pixels (8-neighbour connectivity), each as a boolean mask."""
    seen = np.zeros_like(hot, dtype=bool)
    groups = []
    rows, cols = hot.shape
    for r0, c0 in zip(*np.nonzero(hot)):
        if seen[r0, c0]:
            continue
        group = np.zeros_like(hot, dtype=bool)
        queue = deque([(r0, c0)])
        seen[r0, c0] = True
        while queue:
            r, c = queue.popleft()
            group[r, c] = True
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols and hot[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        queue.append((rr, cc))
        groups.append(group)
    return groups


def diagnose(image: Image.Image, cam: np.ndarray | None = None) -> dict:
    """Check one photo (the 224x224 crop the model sees).

    `cam` is the Grad-CAM map resized to the image, values 0-1, or None when no
    heatmap was computed; then only the photo checks run.
    Returns {"issues": [{"code", "title", "advice"}], "measures": {...}}.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mask = tomato_mask(image)
    value = _hsv(image)[2]
    # the tomato plus its bright highlights, which the colour mask leaves out
    near_tomato = mask | ((value >= 250) & _grow(mask, 3))
    measures: dict[str, float | int] = {
        "brightness": round(float(gray.mean()), 1),
        "tomato_blown_share": round(float((value[near_tomato] >= 250).mean()), 3) if mask.any() else 0.0,
        "edge_strength": round(_edge_strength(gray), 1),
        "tomato_coverage": round(float(mask.mean()), 3),
    }
    codes = []
    if measures["brightness"] < DARK_MEAN:
        codes.append("too_dark")
    elif measures["tomato_blown_share"] > TOMATO_BLOWN:
        codes.append("too_bright")
    if measures["edge_strength"] < SHARP_EDGE:
        codes.append("blurry")
    if measures["tomato_coverage"] < MIN_COVERAGE:
        codes.append("tomato_too_small")

    if cam is not None and cam.sum() > 0:
        cam = np.asarray(cam, dtype=np.float32)
        measures["attention_on_tomato"] = round(float(cam[mask].sum() / cam.sum()), 3)
        # Hot spots on a coarser grid keep the search fast; a spot counts as outside
        # the tomato when most of it lies off the tomato mask.
        step = max(1, cam.shape[0] // 56)
        small_cam, small_mask = cam[::step, ::step], mask[::step, ::step]
        outside = [g for g in _clusters(small_cam >= CAM_HOT) if small_mask[g].mean() < 0.5]
        measures["hot_spots_outside"] = len(outside)
        if (measures["tomato_coverage"] >= MIN_COVERAGE
                and measures["attention_on_tomato"] < MIN_ON_TOMATO):
            codes.append("looked_at_background")

    issues = [{"code": c, "title": ISSUES[c][0], "advice": ISSUES[c][1]} for c in codes]
    return {"issues": issues, "measures": measures}
