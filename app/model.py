"""Loads the trained tomato-grading model, runs predictions and Grad-CAM explanations."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from app.diagnose import diagnose

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Same preprocessing used during training (ImageNet statistics).
RESIZE_CROP = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])
PREPROCESS = transforms.Compose([RESIZE_CROP, TO_TENSOR])


def build_model(arch: str, num_classes: int) -> torch.nn.Module:
    """Create the network shape. Weights are loaded from the checkpoint afterwards."""
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model


# ImageNet classes for fruit and vegetables. ImageNet has no "tomato" class, but a general
# classifier puts most of its probability on these (bell pepper, rose hip, pomegranate...)
# for tomato photos, and almost none for screenshots, logos or documents.
PRODUCE_CLASSES = list(range(937, 958)) + [987, 988, 989, 990, 998]


class TomatoGate:
    """Answers "is this a tomato at all?" with a general ImageNet classifier.

    The grader cannot answer this itself: it only knows fresh / rotten, and its training
    photos all come from one setup, so it cannot tell "unusual tomato photo" from
    "not a tomato". The ImageNet model has seen a million varied photos.
    """

    def __init__(self, threshold: float = 0.05, model: torch.nn.Module | None = None):
        if model is None:  # downloads ~22 MB of weights on first use, then cached by torchvision
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        self.model = model.eval()
        self.threshold = threshold

    def produce_probability(self, tensor: torch.Tensor) -> float:
        with torch.inference_mode():
            return float(self.model(tensor).softmax(dim=1)[0, PRODUCE_CLASSES].sum())


def _target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    """Last convolutional block: where Grad-CAM looks."""
    return model.features[-1] if arch == "mobilenet_v3_small" else model.layer4


def tomato_score(features: torch.Tensor, means: torch.Tensor, precision: torch.Tensor) -> torch.Tensor:
    """How unusual an image is compared with the training tomatoes (Mahalanobis distance).

    `features` is (N, D) pooled backbone features, `means` is (C, D) one mean per class,
    `precision` is the (D, D) inverse of the shared covariance of the training features.
    Returns the squared distance to the closest class: small for normal tomato photos,
    large for screenshots, logos and other images unlike the training data.
    """
    dists = []
    for m in means:
        d = features - m
        dists.append(((d @ precision) * d).sum(dim=1))
    return torch.stack(dists).min(dim=0).values


def _to_data_url(img: Image.Image, fmt: str = "PNG", quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _heat_colors(cam: np.ndarray) -> np.ndarray:
    """Map 0..1 to a transparent-to-red/yellow heat ramp (RGBA, 0..255)."""
    r = np.clip(cam * 2.0, 0, 1)
    g = np.clip(cam * 2.0 - 1.0, 0, 1)
    b = np.zeros_like(cam)
    a = np.clip(cam * 1.2, 0, 0.75)
    return (np.stack([r, g, b, a], axis=-1) * 255).astype(np.uint8)


def make_training_copy(image_bytes: bytes, short_side: int = 320) -> bytes:
    """A JPEG copy kept for human review and retraining.

    It's small enough to store thousands of them, and still larger than the 256-pixel
    resize used for training.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale = short_side / min(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_thumbnail(image_bytes: bytes, size: int = 160) -> str:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((size, size))
    return _to_data_url(img, fmt="JPEG", quality=80)


class TomatoGrader:
    def __init__(self, checkpoint_path: str | Path, gate: TomatoGate | None = None):
        self.gate = gate
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {checkpoint_path}. "
                "Train one with train.py or copy your own checkpoint there."
            )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.arch: str = ckpt["arch"]
        self.classes: list[str] = ckpt["classes"]
        self.val_accuracy: float | None = ckpt.get("val_accuracy")
        self.model = build_model(self.arch, len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.num_parameters = sum(p.numel() for p in self.model.parameters())
        # Optional "is this photo unusual?" check, added by app/ood_calibration.py.
        # Older calibrations (cosine centroids) are ignored: recalibrate to turn the check on.
        ood = ckpt.get("ood")
        ood = ood if ood and "precision" in ood else None
        self.ood_means: torch.Tensor | None = ood["means"].float() if ood else None
        self.ood_precision: torch.Tensor | None = ood["precision"].float() if ood else None
        self.ood_threshold: float | None = float(ood["threshold"]) if ood else None

    @property
    def tomato_check_enabled(self) -> bool:
        return self.gate is not None

    @property
    def unusual_check_enabled(self) -> bool:
        return self.ood_means is not None

    def logits_and_features(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One forward pass returning the class logits and the pooled backbone features."""
        store: dict = {}
        handle = self.model.avgpool.register_forward_hook(lambda _m, _i, out: store.__setitem__("f", out))
        try:
            logits = self.model(tensor)
        finally:
            handle.remove()
        return logits, store["f"].flatten(1)

    def _tomato_check(self, tensor: torch.Tensor) -> dict:
        if self.gate is None:
            return {"is_tomato": None, "produce_prob": None}
        p = self.gate.produce_probability(tensor)
        return {"is_tomato": p >= self.gate.threshold, "produce_prob": round(p, 4)}

    def _unusual_check(self, features: torch.Tensor, threshold: float | None) -> dict:
        if self.ood_means is None:
            return {"unusual": None, "ood_score": None}
        score = float(tomato_score(features.detach(), self.ood_means, self.ood_precision)[0])
        limit = self.ood_threshold if threshold is None else threshold
        return {"unusual": score > limit, "ood_score": round(score, 2)}

    def _rank(self, logits: torch.Tensor, top_k: int) -> dict:
        probs = torch.softmax(logits, dim=1)[0]
        values, indices = probs.topk(min(top_k, len(self.classes)))
        ranked = [{"label": self.classes[i], "confidence": round(float(v), 4)}
                  for v, i in zip(values.tolist(), indices.tolist())]
        return {"prediction": ranked[0]["label"], "confidence": ranked[0]["confidence"], "top_k": ranked}

    def predict(self, image_bytes: bytes, top_k: int = 3, explain: bool = False,
                ood_threshold: float | None = None) -> dict:
        """Grade one image.

        The result also has:
          - `is_tomato`: False when the ImageNet gate says this is not a tomato at all
            (None without a gate). Then no heatmap is computed and the grade is meaningless.
          - `unusual`: True when the photo looks unlike the training photos, so the grade
            deserves a human check (None when the checkpoint has no calibration).
          - `photo_check`: problems with the photo that can make a grade unreliable
            (too dark, blurry, tomato too small, model looking at the background), each
            with advice, plus the measured values (see app/diagnose.py).
        """
        image = RESIZE_CROP(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        tensor = TO_TENSOR(image).unsqueeze(0)

        with torch.inference_mode():
            logits, features = self.logits_and_features(tensor)
        result = {**self._rank(logits, top_k), **self._tomato_check(tensor),
                  **self._unusual_check(features, ood_threshold)}
        if result["is_tomato"] is False:
            return result
        if not explain:
            result["photo_check"] = diagnose(image)
            return result

        # Grad-CAM: which regions of the image pushed the model toward its answer.
        store: dict = {}
        layer = _target_layer(self.model, self.arch)

        def hook(_module, _inp, out):
            store["acts"] = out
            out.register_hook(lambda g: store.__setitem__("grads", g))

        handle = layer.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                logits = self.model(tensor)
                cls = self.classes.index(result["prediction"])
                self.model.zero_grad()
                logits[0, cls].backward()
        finally:
            handle.remove()

        weights = store["grads"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * store["acts"]).sum(dim=1))[0].detach()
        cam = cam / cam.max() if cam.max() > 0 else cam
        cam_img = Image.fromarray((cam.numpy() * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
        overlay = Image.fromarray(_heat_colors(np.asarray(cam_img) / 255.0), mode="RGBA")
        blended = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        result["heatmap"] = _to_data_url(blended)
        result["photo_check"] = diagnose(image, np.asarray(cam_img, dtype=np.float32) / 255.0)
        return result
