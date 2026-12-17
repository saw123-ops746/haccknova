"""Local open-source AI models: FashionCLIP & BLIP (100% free, CPU/GPU adaptive)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import AppConfig

logger = logging.getLogger(__name__)

# FashionCLIP zero-shot vocabularies for pattern/style/attribute enrichment
STYLE_ATTRIBUTE_LABELS = [
    "solid color",
    "striped pattern",
    "checked plaid pattern",
    "floral print",
    "graphic print",
    "polka dot",
    "denim texture",
    "leather finish",
    "knitted fabric",
    "embroidered ethnic",
    "sporty athletic",
    "formal tailored",
    "casual streetwear",
    "metallic finish",
]


def _extract_feature_tensor(output: Any) -> torch.Tensor:
    """Safely extract projected tensor across Transformers 4.x and 5.x outputs."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f"Unsupported feature output type: {type(output)}")


def _load_from_hf_cached(loader_cls: Any, model_id: str, **kwargs: Any) -> Any:
    """Prefer local HuggingFace cache first to avoid unnecessary network calls."""
    try:
        return loader_cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_cls.from_pretrained(model_id, local_files_only=False, **kwargs)


class LocalFashionCLIP:
    """Singleton wrapper around local FashionCLIP (`patrickjohncyh/fashion-clip`)."""

    def __init__(self, model_id: str | None = None, device: str | None = None) -> None:
        cfg = AppConfig()
        self.model_id = model_id or cfg.fashionclip_model_id
        self.device = device or cfg.device
        self._model: CLIPModel | None = None
        self._processor: CLIPProcessor | None = None
        self._label_embeddings: np.ndarray | None = None
        self.load_time_sec: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        from transformers import CLIPModel, CLIPProcessor

        t0 = time.perf_counter()
        self._processor = _load_from_hf_cached(CLIPProcessor, self.model_id)
        self._model = _load_from_hf_cached(CLIPModel, self.model_id)
        self._model.to(self.device)
        self._model.eval()
        self.load_time_sec = round(time.perf_counter() - t0, 3)

    def encode_images(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        """Compute L2-normalized float32 FashionCLIP image embeddings."""
        if not images:
            return np.zeros((0, 512), dtype=np.float32)
        self.load()
        assert self._processor is not None and self._model is not None

        vecs: list[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            batch = [img.convert("RGB") for img in images[i : i + batch_size]]
            inputs = self._processor(images=batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self._model.get_image_features(**inputs)
                feats = _extract_feature_tensor(out).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                vecs.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)

    def encode_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Compute L2-normalized float32 FashionCLIP text embeddings."""
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        self.load()
        assert self._processor is not None and self._model is not None

        vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self._processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self._model.get_text_features(**inputs)
                feats = _extract_feature_tensor(out).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                vecs.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)

    def zero_shot_style_attributes(
        self,
        image_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Predict top fashion pattern/style attributes using FashionCLIP cosine similarity."""
        if self._label_embeddings is None:
            prompts = [f"a fashion product photo with {lbl}" for lbl in STYLE_ATTRIBUTE_LABELS]
            self._label_embeddings = self.encode_texts(prompts)
        emb = image_embedding.reshape(1, -1).astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        scores = (emb @ self._label_embeddings.T).flatten()
        order = np.argsort(-scores)[:top_k]
        return [(STYLE_ATTRIBUTE_LABELS[idx], round(float(scores[idx]), 4)) for idx in order]


class LocalBLIPCaptioner:
    """Singleton wrapper around local BLIP (`Salesforce/blip-image-captioning-base`)."""

    def __init__(self, model_id: str | None = None, device: str | None = None) -> None:
        cfg = AppConfig()
        self.model_id = model_id or cfg.blip_model_id
        self.device = device or cfg.device
        self._processor: BlipProcessor | None = None
        self._model: BlipForConditionalGeneration | None = None
        self.load_time_sec: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        from transformers import BlipForConditionalGeneration, BlipProcessor

        t0 = time.perf_counter()
        self._processor = _load_from_hf_cached(BlipProcessor, self.model_id)
        self._model = _load_from_hf_cached(BlipForConditionalGeneration, self.model_id)
        self._model.to(self.device)
        self._model.eval()
        self.load_time_sec = round(time.perf_counter() - t0, 3)

    def generate_caption(
        self,
        image: Image.Image | Path | str,
        prompt: str | None = "a fashion product photo of",
        max_new_tokens: int = 32,
    ) -> tuple[str | None, str | None]:
        """Generate a descriptive fashion caption with explicit error handling."""
        try:
            pil_img: Image.Image
            if isinstance(image, (str, Path)):
                with Image.open(image) as im:
                    pil_img = im.convert("RGB")
            else:
                pil_img = image.convert("RGB")

            self.load()
            assert self._processor is not None and self._model is not None

            if prompt:
                inputs = self._processor(images=pil_img, text=prompt, return_tensors="pt")
            else:
                inputs = self._processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.inference_mode():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=3,
                )
            caption = self._processor.decode(output_ids[0], skip_special_tokens=True).strip()
            if not caption:
                return None, "BLIP returned empty caption"
            return caption, None
        except Exception as exc:
            logger.warning("BLIP caption generation failed: %s", exc)
            return None, str(exc)


_FASHIONCLIP_SINGLETON: LocalFashionCLIP | None = None
_BLIP_SINGLETON: LocalBLIPCaptioner | None = None


def get_fashionclip() -> LocalFashionCLIP:
    """Return shared FashionCLIP instance."""
    global _FASHIONCLIP_SINGLETON
    if _FASHIONCLIP_SINGLETON is None:
        _FASHIONCLIP_SINGLETON = LocalFashionCLIP()
    return _FASHIONCLIP_SINGLETON


def get_blip_captioner() -> LocalBLIPCaptioner:
    """Return shared BLIP captioner instance."""
    global _BLIP_SINGLETON
    if _BLIP_SINGLETON is None:
        _BLIP_SINGLETON = LocalBLIPCaptioner()
    return _BLIP_SINGLETON
