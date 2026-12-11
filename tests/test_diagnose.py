"""Tests for the photo check (app/diagnose.py) on generated tomato photos."""
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from app.diagnose import diagnose


def photo(bg=(245, 245, 245), color=(200, 40, 30), radius=80, size=224) -> Image.Image:
    """A tomato with a highlight and a green stem, plus a little camera noise."""
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    c = size // 2
    d.ellipse([c - radius, c - radius * 0.9, c + radius, c + radius * 0.9], fill=color)
    d.ellipse([c - radius * 0.5, c - radius * 0.6, c - radius * 0.25, c - radius * 0.35], fill=(255, 255, 255))
    d.ellipse([c - 8, c - radius * 0.9 - 6, c + 8, c - radius * 0.9 + 6], fill=(40, 120, 40))
    noisy = np.asarray(im, dtype=float) + np.random.default_rng(0).normal(0, 3, (size, size, 3))
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


def codes(image, cam=None):
    return [i["code"] for i in diagnose(image, cam)["issues"]]


@pytest.mark.parametrize("image", [
    photo(),                                  # red tomato on a white background
    photo(bg=(150, 150, 150)),                # grey background
    photo(color=(110, 70, 30)),               # rotten, brown
    photo(color=(90, 150, 40)),               # unripe, green
    photo().filter(ImageFilter.GaussianBlur(2)),  # slightly soft but usable
])
def test_good_photos_have_no_issues(image):
    assert codes(image) == []


def test_each_problem_is_named():
    assert codes(ImageEnhance.Brightness(photo(bg=(120, 120, 120))).enhance(0.25)) == ["too_dark"]
    assert codes(ImageEnhance.Brightness(photo()).enhance(2.2)) == ["too_bright"]
    assert codes(photo().filter(ImageFilter.GaussianBlur(6))) == ["blurry"]
    assert codes(photo(radius=25)) == ["tomato_too_small"]


def test_white_background_alone_is_not_overexposure():
    # a small tomato on white: the only problem is its size
    assert codes(photo(radius=25)) == ["tomato_too_small"]


def test_dark_but_sharp_photo_is_not_called_blurry():
    assert "blurry" not in codes(ImageEnhance.Brightness(photo(bg=(120, 120, 120))).enhance(0.25))


def test_heavy_jpeg_compression_is_not_flagged():
    buf = io.BytesIO()
    photo().save(buf, format="JPEG", quality=20)
    assert codes(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")) == []


def test_gradcam_on_background_is_detected():
    yy, xx = np.mgrid[:224, :224]
    on_tomato = np.exp(-((xx - 112) ** 2 + (yy - 112) ** 2) / (2 * 40 ** 2))
    on_corners = (np.exp(-((xx - 20) ** 2 + (yy - 20) ** 2) / (2 * 15 ** 2))
                  + np.exp(-((xx - 200) ** 2 + (yy - 200) ** 2) / (2 * 15 ** 2)))

    good = diagnose(photo(), on_tomato / on_tomato.max())
    assert good["issues"] == [] and good["measures"]["attention_on_tomato"] > 0.8
    assert good["measures"]["hot_spots_outside"] == 0

    bad = diagnose(photo(), on_corners / on_corners.max())
    assert [i["code"] for i in bad["issues"]] == ["looked_at_background"]
    assert bad["measures"]["attention_on_tomato"] < 0.05
    assert bad["measures"]["hot_spots_outside"] == 2


def test_every_issue_comes_with_advice():
    image = ImageEnhance.Brightness(photo(radius=25)).enhance(0.2)
    for issue in diagnose(image)["issues"]:
        assert issue["title"].endswith(".") and len(issue["advice"]) > 10
