"""Loads the trained tomato-grading model, runs predictions and Grad-CAM explanations."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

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


def _target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    """Last convolutional block: where Grad-CAM looks."""
    return model.features[-1] if arch == "mobilenet_v3_small" else model.layer4


def tomato_score(features: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """How far an image is from the training tomatoes: 1 - best cosine similarity to a class centroid.

    `features` is (N, D) pooled backbone features, `centroids` is (C, D) L2-normalised.
    0 means "looks exactly like an average training photo"; higher means more unusual.
    """
    feats = torch.nn.functional.normalize(features, dim=1)
    return 1.0 - (feats @ centroids.T).max(dim=1).values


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


def make_thumbnail(image_bytes: bytes, size: int = 160) -> str:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((size, size))
    return _to_data_url(img, fmt="JPEG", quality=80)


class TomatoGrader:
    def __init__(self, checkpoint_path: str | Path):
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
        # Optional "is this a tomato?" check, added by app/ood_calibration.py.
        ood = ckpt.get("ood")
        self.centroids: torch.Tensor | None = ood["centroids"].float() if ood else None
        self.ood_threshold: float | None = float(ood["threshold"]) if ood else None

    @property
    def tomato_check_enabled(self) -> bool:
        return self.centroids is not None

    def logits_and_features(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One forward pass returning the class logits and the pooled backbone features."""
        store: dict = {}
        handle = self.model.avgpool.register_forward_hook(lambda _m, _i, out: store.__setitem__("f", out))
        try:
            logits = self.model(tensor)
        finally:
            handle.remove()
        return logits, store["f"].flatten(1)

    def _tomato_check(self, features: torch.Tensor, threshold: float | None) -> dict:
        if self.centroids is None:
            return {"is_tomato": None, "ood_score": None}
        score = float(tomato_score(features.detach(), self.centroids)[0])
        limit = self.ood_threshold if threshold is None else threshold
        return {"is_tomato": score <= limit, "ood_score": round(score, 4)}

    def _rank(self, logits: torch.Tensor, top_k: int) -> dict:
        probs = torch.softmax(logits, dim=1)[0]
        values, indices = probs.topk(min(top_k, len(self.classes)))
        ranked = [{"label": self.classes[i], "confidence": round(float(v), 4)}
                  for v, i in zip(values.tolist(), indices.tolist())]
        return {"prediction": ranked[0]["label"], "confidence": ranked[0]["confidence"], "top_k": ranked}

    def predict(self, image_bytes: bytes, top_k: int = 3, explain: bool = False,
                ood_threshold: float | None = None) -> dict:
        """Grade one image.

        The result also has `is_tomato` (True/False, or None when the checkpoint has no
        calibration) and `ood_score`. When `is_tomato` is False, no heatmap is computed.
        """
        image = RESIZE_CROP(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        tensor = TO_TENSOR(image).unsqueeze(0)

        with torch.inference_mode():
            logits, features = self.logits_and_features(tensor)
        result = {**self._rank(logits, top_k), **self._tomato_check(features, ood_threshold)}
        if not explain or result["is_tomato"] is False:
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
        return result
