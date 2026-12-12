from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

from jackal_kg_agent.models import ObjectCandidate, Pose


class ModelUnavailableError(RuntimeError):
    """Raised when a configured local model runtime is not installed or loadable."""


def resolve_gemma_model_id(model: str, hf_model_id: str | None = None) -> str:
    """Resolve project model aliases to local/Hugging Face model identifiers.

    The symbolic names are kept in configs so experiments can report "E2B" vs
    "E4B" consistently. Environment variables let a lab pin exact local model
    IDs or filesystem paths without editing benchmark configs.
    """

    if hf_model_id:
        return hf_model_id
    aliases = {
        "gemma-4-E2B": os.getenv("JACKAL_GEMMA_E2B_MODEL_ID", "google/gemma-4-E2B-it"),
        "gemma-4-e2b": os.getenv("JACKAL_GEMMA_E2B_MODEL_ID", "google/gemma-4-E2B-it"),
        "gemma-4-E4B": os.getenv("JACKAL_GEMMA_E4B_MODEL_ID", "google/gemma-4-E4B-it"),
        "gemma-4-e4b": os.getenv("JACKAL_GEMMA_E4B_MODEL_ID", "google/gemma-4-E4B-it"),
    }
    return aliases.get(model, model)


def _env_bool(name: str, *, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class YoloDetector:
    """Local YOLO proposal engine backed by Ultralytics.

    This class is intentionally lazy-loaded: importing the web API should not
    require CUDA/PyTorch, but a real perception run will fail loudly unless the
    local runtime is installed.
    """

    def __init__(
        self,
        *,
        model: str = "yolov8n.pt",
        device: str | None = None,
        min_confidence: float = 0.35,
    ) -> None:
        if model == "auto_current_nano_or_small":
            model = "yolov8n.pt"
        self.model_name = model
        self.device = device
        self.min_confidence = min_confidence
        self._model: Any | None = None

    @property
    def available(self) -> bool:
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            return False
        return True

    def detect(
        self,
        image_ref: str | Path,
        *,
        query: str | None = None,
        crop_dir: str | Path | None = None,
        robot_pose_map: Pose | None = None,
    ) -> list[ObjectCandidate]:
        _ = query
        model = self._load()
        results = model.predict(
            source=str(image_ref),
            conf=self.min_confidence,
            device=None if self.device in {None, "auto"} else self.device,
            verbose=False,
        )
        candidates: list[ObjectCandidate] = []
        for result in results:
            names = getattr(result, "names", {}) or getattr(model, "names", {})
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                confidence = float(box.conf[0])
                if confidence < self.min_confidence:
                    continue
                cls_index = int(box.cls[0])
                label = str(names.get(cls_index, f"class_{cls_index}"))
                if query and not _yolo_label_matches_query(label, query):
                    continue
                bbox = [int(round(value)) for value in box.xyxy[0].tolist()]
                candidate = ObjectCandidate(
                    label=label,
                    category=label,
                    bbox_xyxy=bbox,
                    confidence=round(confidence, 4),
                    model=f"yolo:{self.model_name}",
                    image_crop_ref=None,
                    map_pose=robot_pose_map,
                )
                if crop_dir is not None:
                    candidate.image_crop_ref = _write_crop(image_ref, crop_dir, candidate)
                candidates.append(candidate)
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        return candidates

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelUnavailableError(
                "Ultralytics is not installed. Install the perception extra or add "
                "`ultralytics` to the active environment."
            ) from exc
        self._model = YOLO(self.model_name)
        return self._model

    def load(self) -> None:
        self._load()


class NanoOwlDetector:
    """Open-vocabulary NanoOWL proposal engine using the TensorRT image encoder.

    NanoOWL's fast path is not plain OWL-ViT. It loads the OWL-ViT text/box
    heads in PyTorch but runs the image encoder through a serialized TensorRT
    engine built by `nanoowl.build_image_encoder_engine`.
    """

    def __init__(
        self,
        *,
        model: str = "google/owlvit-base-patch32",
        device: str | None = None,
        image_encoder_engine: str | Path | None = None,
        min_confidence: float = 0.08,
        max_candidates: int = 8,
        build_engine_if_missing: bool = False,
        fp16_mode: bool = True,
        onnx_opset: int = 17,
    ) -> None:
        self.model_name = model
        self.device = device or "cuda"
        self.image_encoder_engine = Path(
            os.getenv("JACKAL_NANOOWL_ENGINE_PATH")
            or image_encoder_engine
            or "models/nanoowl/owlvit-base-patch32.fp16.engine"
        )
        self.min_confidence = min_confidence
        self.max_candidates = max_candidates
        self.build_engine_if_missing = build_engine_if_missing
        self.fp16_mode = fp16_mode
        self.onnx_opset = onnx_opset
        self._predictor: Any | None = None
        self._text_cache: dict[tuple[str, ...], Any] = {}

    @property
    def available(self) -> bool:
        try:
            import nanoowl.owl_predictor  # noqa: F401
            import PIL.Image  # noqa: F401
            import tensorrt  # noqa: F401
            import torch2trt  # noqa: F401
        except ImportError:
            return False
        return self.image_encoder_engine.exists()

    def load(self) -> None:
        self._load()

    def detect(
        self,
        image_ref: str | Path,
        *,
        query: str | None = None,
        crop_dir: str | Path | None = None,
        robot_pose_map: Pose | None = None,
    ) -> list[ObjectCandidate]:
        if not query:
            return []
        predictor = self._load()
        labels = _nanoowl_prompt_labels(query)
        text_encodings = self._encode_text(labels)
        image = _load_raw_rgb_image(image_ref)
        try:
            output = predictor.predict(
                image,
                labels,
                text_encodings=text_encodings,
                threshold=self.min_confidence,
            )
        except Exception as exc:  # pragma: no cover - local model runtime boundary
            raise ModelUnavailableError(f"NanoOWL TensorRT detection failed: {exc}") from exc

        candidates: list[ObjectCandidate] = []
        width, height = image.size
        color_words = _query_color_words(query)
        category = _target_category(query) or query.lower()
        for label_index, score, box in zip(
            output.labels,
            output.scores,
            output.boxes,
            strict=False,
        ):
            confidence = float(score.detach().cpu() if hasattr(score, "detach") else score)
            if confidence < self.min_confidence:
                continue
            label = labels[int(label_index)]
            bbox = _clamped_bbox(box, width=width, height=height)
            if bbox is None:
                continue
            candidate = ObjectCandidate(
                label=query if label == category and color_words else label,
                category=category,
                bbox_xyxy=bbox,
                confidence=round(confidence, 4),
                model=f"nanoowl_trt:{self.model_name}",
                image_crop_ref=None,
                map_pose=robot_pose_map,
                attributes={},
                verification={
                    "status": "unverified",
                    "vlm_answer": None,
                    "nanoowl_score": round(confidence, 4),
                    "nanoowl_label": label,
                    "nanoowl_engine": str(self.image_encoder_engine),
                    "query_color": sorted(color_words)[0] if color_words else None,
                },
            )
            if crop_dir is not None:
                candidate.image_crop_ref = _write_crop(image_ref, crop_dir, candidate)
            candidates.append(candidate)

        candidates = _nms_candidates(candidates, iou_threshold=0.45)
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        return candidates[: self.max_candidates]

    def _load(self):
        if self._predictor is not None:
            return self._predictor
        if not self.image_encoder_engine.exists():
            if not self.build_engine_if_missing:
                raise ModelUnavailableError(
                    "NanoOWL TensorRT engine is missing at "
                    f"{self.image_encoder_engine}. Build it with: "
                    "python -m nanoowl.build_image_encoder_engine "
                    f"{self.image_encoder_engine} --model_name {self.model_name} "
                    "--fp16_mode true --onnx_opset 17"
                )
            self.image_encoder_engine.parent.mkdir(parents=True, exist_ok=True)
        try:
            from nanoowl.owl_predictor import OwlPredictor
        except ImportError as exc:
            raise ModelUnavailableError(
                "NanoOWL is not installed. Install NVIDIA-AI-IOT/nanoowl in the active environment."
            ) from exc
        try:
            if not self.image_encoder_engine.exists() and self.build_engine_if_missing:
                builder = OwlPredictor(model_name=self.model_name, device=self.device)
                builder.build_image_encoder_engine(
                    str(self.image_encoder_engine),
                    fp16_mode=self.fp16_mode,
                    onnx_opset=self.onnx_opset,
                )
            self._predictor = OwlPredictor(
                model_name=self.model_name,
                device=self.device,
                image_encoder_engine=str(self.image_encoder_engine),
            )
        except ImportError as exc:
            raise ModelUnavailableError(
                "NanoOWL TensorRT mode requires `tensorrt` and `torch2trt` in the active environment."
            ) from exc
        except Exception as exc:  # pragma: no cover - local model runtime boundary
            raise ModelUnavailableError(f"NanoOWL TensorRT engine failed to load: {exc}") from exc
        return self._predictor

    def _encode_text(self, labels: list[str]):
        key = tuple(labels)
        if key not in self._text_cache:
            self._text_cache[key] = self._load().encode_text(labels)
        return self._text_cache[key]


class SiglipRetriever:
    """Local open-vocabulary image/text scorer using Transformers models.

    The default model is SigLIP, but CLIP-like models are supported as long as
    the loaded model exposes `get_image_features` and `get_text_features`.
    """

    def __init__(
        self,
        *,
        model: str = "google/siglip-base-patch16-224",
        device: str | None = None,
    ) -> None:
        self.model_name = _normalize_embedding_model_name(model)
        self.device = device or "auto"
        self._processor: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None

    @property
    def available(self) -> bool:
        try:
            import PIL.Image  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def score(self, query: str, image_refs: list[str | Path]) -> list[tuple[str, float]]:
        if not image_refs:
            return []
        processor, model, torch = self._load()
        images = [_load_image(path) for path in image_refs]
        inputs = processor(text=[query], images=images, return_tensors="pt", padding=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        with torch.no_grad():
            if not hasattr(model, "get_image_features") or not hasattr(model, "get_text_features"):
                raise ModelUnavailableError(
                    f"{self.model_name} does not expose CLIP/SigLIP feature methods."
                )
            image_features = model.get_image_features(
                **{key: value for key, value in inputs.items() if key.startswith("pixel")}
            )
            text_features = model.get_text_features(
                **{key: value for key, value in inputs.items() if not key.startswith("pixel")}
            )
            image_features = _feature_tensor(image_features)
            text_features = _feature_tensor(text_features)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            logits = image_features @ text_features.T
            scores = torch.sigmoid(logits.squeeze(-1)).detach().cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]
        return [(str(path), float(score)) for path, score in zip(image_refs, scores, strict=False)]

    def _load(self):
        if self._processor is not None and self._model is not None and self._torch is not None:
            return self._processor, self._model, self._torch
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ModelUnavailableError(
                "Transformers, Torch, and Pillow are required for SigLIP/CLIP scoring."
            ) from exc
        device = _resolve_torch_device(torch, self.device)
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(device)
        self._model.eval()
        self._torch = torch
        return self._processor, self._model, self._torch

    def load(self) -> None:
        self._load()


class Gemma4Verifier:
    """Local Gemma visual verifier.

    The verifier expects an instruction-tuned image-to-text model and asks for a
    strict JSON answer. It never emits robot actions and only mutates the
    candidate verification metadata.
    """

    def __init__(
        self,
        *,
        model: str = "gemma-4-E2B",
        hf_model_id: str | None = None,
        device: str | None = None,
        max_new_tokens: int = 192,
        torch_dtype: str = "auto",
        quantization: str | None = None,
    ) -> None:
        self.model_alias = model
        self.model_id = resolve_gemma_model_id(model, hf_model_id)
        self.device = device or "auto"
        self.max_new_tokens = max_new_tokens
        self.torch_dtype = torch_dtype
        self.quantization = quantization
        self._processor: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None

    @property
    def available(self) -> bool:
        try:
            import PIL.Image  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    @property
    def loaded(self) -> bool:
        return self._processor is not None and self._model is not None and self._torch is not None

    def load(self) -> None:
        self._load()

    def warmup(self, image_ref: str | Path) -> dict[str, Any]:
        return self.plan_frontier(
            query="warmup object",
            robot_pose=Pose(x=0.0, y=0.0, yaw=0.0),
            frontiers=[
                {
                    "frontier_id": "warmup_frontier",
                    "x": 1.0,
                    "y": 0.0,
                    "yaw": 0.0,
                    "information_gain": 1.0,
                    "place_id": "warmup_place",
                    "frontier_type": "warmup",
                    "path_cost": 1.0,
                    "nav2_reachable": True,
                    "safety_risk": 0.0,
                    "semantic_novelty": 0.0,
                    "kg_relevance": 0.0,
                    "viewpoint_quality": 0.5,
                    "score_breakdown": {},
                }
            ],
            image_ref=image_ref,
        )

    def verify(
        self,
        query: str,
        candidate: ObjectCandidate,
        image_crop_ref: str | None = None,
    ) -> ObjectCandidate:
        image_ref = image_crop_ref or candidate.image_crop_ref
        if not image_ref:
            candidate.verification = {
                "status": "unavailable",
                "vlm_answer": {
                    "is_target": False,
                    "confidence": 0.0,
                    "object_label": candidate.label,
                    "attributes": candidate.attributes,
                    "reason": "No image crop or frame was available for VLM verification.",
                    "model": self.model_id,
                },
            }
            return candidate

        processor, model, torch = self._load()
        image = _load_image(image_ref)
        prompt = _verification_prompt(query)
        inputs = _prepare_multimodal_inputs(processor, prompt, image)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        max_new_tokens = _verify_max_new_tokens(self.max_new_tokens)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = _decode_generated_text(processor, output_ids, inputs)
        answer = _parse_json_object(decoded)
        answer = _apply_verification_guardrails(query, answer)
        is_target = bool(answer.get("is_target", False))
        confidence = _clamp_float(answer.get("confidence", candidate.confidence), 0.0, 1.0)
        candidate.verification = {
            "status": "verified" if is_target and confidence >= 0.75 else "rejected",
            "vlm_answer": {
                "is_target": is_target,
                "confidence": confidence,
                "object_label": str(answer.get("object_label", candidate.label)),
                "attributes": answer.get("attributes", candidate.attributes),
                "reason": str(answer.get("reason", "Gemma verifier returned no reason.")),
                "raw_response": decoded[-1200:],
                "model": self.model_id,
            },
        }
        candidate.confidence = round(confidence, 4)
        if is_target:
            object_label = str(answer.get("object_label", "")).strip()
            if object_label:
                candidate.label = object_label
            target_category = _target_category(query)
            if target_category and candidate.category.lower() in {"unknown", "object", "proposal"}:
                candidate.category = target_category
        if isinstance(answer.get("attributes"), dict):
            candidate.attributes.update(answer["attributes"])
        return candidate

    def plan_frontier(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[dict[str, Any]],
        image_ref: str | Path,
    ) -> dict[str, Any]:
        processor, model, torch = self._load()
        image = _load_image(image_ref)
        prompt = _planning_prompt(query, robot_pose, frontiers)
        inputs = _prepare_multimodal_inputs(processor, prompt, image)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        max_new_tokens = _planner_max_new_tokens(self.max_new_tokens)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = _decode_generated_text(processor, output_ids, inputs)
        answer = _parse_planning_answer(decoded)
        chosen = answer.get("frontier_id")
        valid_ids = {str(item["frontier_id"]) for item in frontiers}
        if chosen is not None and str(chosen) not in valid_ids:
            chosen = None
        return {
            "status": "ok" if chosen else "no_actionable_choice",
            "frontier_id": str(chosen) if chosen else None,
            "confidence": _clamp_float(answer.get("confidence", 0.0), 0.0, 1.0),
            "semantic_novelty": _clamp_float(answer.get("semantic_novelty", 0.0), 0.0, 1.0),
            "kg_relevance": _clamp_float(answer.get("kg_relevance", 0.0), 0.0, 1.0),
            "semantic_labels": _semantic_labels(answer),
            "reason": str(answer.get("reason", "Gemma returned no planning reason.")),
            "model": self.model_id,
            "raw_response": decoded[-1200:],
        }

    def describe_scene(
        self,
        *,
        query: str,
        robot_pose: Pose,
        frontiers: list[dict[str, Any]],
        image_ref: str | Path,
        map_summary: dict[str, Any] | None = None,
        point_cloud_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        processor, model, torch = self._load()
        image = _load_image(image_ref)
        prompt = _scene_ir_prompt(
            query=query,
            robot_pose=robot_pose,
            frontiers=frontiers,
            map_summary=map_summary or {},
            point_cloud_summary=point_cloud_summary or {},
        )
        inputs = _prepare_multimodal_inputs(processor, prompt, image)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        max_new_tokens = _scene_max_new_tokens(self.max_new_tokens)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = _decode_generated_text(processor, output_ids, inputs)
        scene_ir = _parse_scene_ir(decoded)
        return {
            "status": "ok",
            "scene_ir": scene_ir,
            "confidence": _clamp_float(scene_ir.get("confidence", 0.0), 0.0, 1.0),
            "model": self.model_id,
            "raw_response": decoded[-1200:],
        }

    def _load(self):
        if self._processor is not None and self._model is not None and self._torch is not None:
            return self._processor, self._model, self._torch
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as exc:
            raise ModelUnavailableError(
                f"Transformers, Torch, and Pillow are required for local Gemma verification: {exc}"
            ) from exc

        device = _resolve_torch_device(torch, self.device)
        dtype = _resolve_torch_dtype(torch, self.torch_dtype)
        kwargs: dict[str, Any] = {}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        use_device_map = False
        if str(self.quantization).lower() in {"q4", "4bit", "nf4"}:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ModelUnavailableError(
                    "4-bit Gemma loading requires a Transformers build with BitsAndBytesConfig."
                ) from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, "bfloat16", torch.float16),
            )
            kwargs["device_map"] = "auto"
            use_device_map = True
        local_files_only = _env_bool("JACKAL_HF_LOCAL_FILES_ONLY", default=True)
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            local_files_only=local_files_only,
        )
        ModelClass = _resolve_multimodal_model_class()
        self._model = ModelClass.from_pretrained(
            self.model_id,
            local_files_only=local_files_only,
            **kwargs,
        )
        if not use_device_map:
            self._model = self._model.to(device)
        self._model.eval()
        self._torch = torch
        return self._processor, self._model, self._torch


def _normalize_embedding_model_name(model: str) -> str:
    aliases = {
        "google_siglip_base_or_large": "google/siglip-base-patch16-224",
        "siglip_base": "google/siglip-base-patch16-224",
        "openclip_vit_b_32": "openai/clip-vit-base-patch32",
    }
    return aliases.get(model, model)


def _resolve_torch_device(torch: Any, requested: str | None):
    if requested in {None, "auto"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _resolve_torch_dtype(torch: Any, requested: str | None):
    if requested in {None, "auto"}:
        return None
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(str(requested).lower())


def _load_image(path: str | Path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ModelUnavailableError("Pillow is required for image loading.") from exc
    image = Image.open(path).convert("RGB")
    min_side = int(os.getenv("JACKAL_VLM_IMAGE_MIN_SIDE", "0"))
    if min_side > 0 and min(image.size) < min_side:
        scale = min_side / max(1, min(image.size))
        width = max(1, int(round(image.width * scale)))
        height = max(1, int(round(image.height * scale)))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        image = image.resize((width, height), resample=resample)
    max_side = int(os.getenv("JACKAL_VLM_IMAGE_MAX_SIDE", "384"))
    if max_side > 0 and max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    return image


def _load_raw_rgb_image(path: str | Path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ModelUnavailableError("Pillow is required for image loading.") from exc
    return Image.open(path).convert("RGB")


def _nanoowl_prompt_labels(query: str) -> list[str]:
    labels = [query.strip()]
    category = _target_category(query)
    if category and category.lower() != query.strip().lower():
        labels.append(category)
    colorless = " ".join(
        word
        for word in re.split(r"[^a-z0-9]+", query.lower())
        if word
        and word not in _COLOR_WORDS
        and word not in {"find", "look", "for", "my", "the", "a", "an"}
    )
    if colorless and colorless not in {item.lower() for item in labels}:
        labels.append(colorless)
    return _dedupe_preserve_order(labels)


def _clamped_bbox(box: Any, *, width: int, height: int) -> list[int] | None:
    values = box.detach().cpu().tolist() if hasattr(box, "detach") else list(box)
    if len(values) != 4:
        return None
    x1, y1, x2, y2 = [int(round(float(value))) for value in values]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


def _nms_candidates(
    candidates: list[ObjectCandidate],
    *,
    iou_threshold: float,
) -> list[ObjectCandidate]:
    kept: list[ObjectCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        if all(_bbox_iou(candidate.bbox_xyxy, other.bbox_xyxy) < iou_threshold for other in kept):
            kept.append(candidate)
    return kept


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    intersection = inter_w * inter_h
    if intersection <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection) / float(union) if union > 0 else 0.0


def _resolve_multimodal_model_class():
    from transformers import AutoModelForCausalLM

    try:
        from transformers import AutoModelForMultimodalLM

        return AutoModelForMultimodalLM
    except ImportError:
        pass
    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText
    except ImportError:
        pass
    try:
        from transformers import AutoModelForVision2Seq

        return AutoModelForVision2Seq
    except ImportError:
        return AutoModelForCausalLM


def _feature_tensor(value: Any) -> Any:
    if hasattr(value, "pooler_output") and value.pooler_output is not None:
        return value.pooler_output
    if hasattr(value, "image_embeds") and value.image_embeds is not None:
        return value.image_embeds
    if hasattr(value, "text_embeds") and value.text_embeds is not None:
        return value.text_embeds
    if hasattr(value, "last_hidden_state"):
        return value.last_hidden_state[:, 0]
    return value


def _prepare_multimodal_inputs(processor: Any, prompt: str, image: Any) -> dict[str, Any]:
    if hasattr(processor, "apply_chat_template"):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            return processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return processor(text=prompt, images=image, return_tensors="pt")


def _decode_generated_text(processor: Any, output_ids: Any, inputs: dict[str, Any]) -> str:
    prompt_ids = inputs.get("input_ids")
    if prompt_ids is not None and hasattr(prompt_ids, "shape") and len(prompt_ids.shape) >= 2:
        prompt_length = int(prompt_ids.shape[-1])
        output_ids = output_ids[:, prompt_length:]
    return processor.batch_decode(output_ids, skip_special_tokens=True)[0]


def _write_crop(image_ref: str | Path, crop_dir: str | Path, candidate: ObjectCandidate) -> str:
    crop_root = Path(crop_dir)
    crop_root.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
    except ImportError as exc:
        raise ModelUnavailableError("Pillow is required for crop writing.") from exc
    image = Image.open(image_ref).convert("RGB")
    x1, y1, x2, y2 = _padded_yolo_bbox(candidate.bbox_xyxy)
    width, height = image.size
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    crop_path = crop_root / f"{candidate.candidate_id}_{_slug(candidate.label)}.jpg"
    image.crop((x1, y1, x2, y2)).save(crop_path, format="JPEG", quality=90)
    return str(crop_path)


def _padded_yolo_bbox(bbox: list[int]) -> list[int]:
    padding_ratio = float(os.getenv("JACKAL_YOLO_CROP_PADDING", "0.0"))
    min_padding_px = int(os.getenv("JACKAL_YOLO_CROP_MIN_PADDING_PX", "0"))
    if padding_ratio <= 0 and min_padding_px <= 0:
        return bbox
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    pad_x = max(min_padding_px, int(round(width * padding_ratio)))
    pad_y = max(min_padding_px, int(round(height * padding_ratio)))
    return [x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y]


def _verification_prompt(query: str) -> str:
    target_guidance = _target_verification_guidance(query)
    return (
        "You are verifying a mobile robot object-search result from one camera crop.\n"
        f'Target: "{query}".\n'
        "Look only at the image. Decide whether it clearly shows the target object. "
        "The image may be a low-poly Gazebo simulation crop, so object geometry can look simplified. "
        f"{target_guidance} "
        "For a backpack, accept a simulated/low-poly bag if it has multiple backpack cues such as "
        "shoulder straps, handle, pockets, zippers, a soft pack outline, or side pockets. "
        "If the target has a color word, the reason must name at least one non-color object cue. "
        "For an open laptop, accept a simplified simulated object only when the visible screen is attached "
        "to a keyboard deck, hinge, or laptop base; reject a standalone monitor on a pole or stand. "
        "For a traffic cone, accept only an upright cone on or near the floor with a wide base, white stripe, "
        "reflective band, or similar cone-specific cue; reject overhead beams, rack posts, columns, poles, and wall panels. "
        "Reject mismatched signs, cones, boxes, panels, and storage containers when they lack the requested object's cues. "
        "Do not accept color alone.\n"
        "Return only compact JSON:\n"
        "{"
        '"is_target": true, '
        '"confidence": 0.0, '
        '"object_label": "short label", '
        '"attributes": {"color": "unknown"}, '
        '"reason": "short visual reason"'
        "}"
    )


def _apply_verification_guardrails(query: str, answer: dict[str, Any]) -> dict[str, Any]:
    if not bool(answer.get("is_target", False)):
        return answer
    target_category = _target_category(query)
    object_label = str(answer.get("object_label", ""))
    reason = str(answer.get("reason", ""))
    attributes = answer.get("attributes") if isinstance(answer.get("attributes"), dict) else {}
    visual_text = " ".join([object_label, reason, json.dumps(attributes, sort_keys=True)]).lower()

    hard_negative_terms = _target_hard_negative_terms(target_category)
    cue_terms = _target_cue_terms(target_category)
    if any(term in visual_text for term in hard_negative_terms):
        guarded = dict(answer)
        guarded["is_target"] = False
        guarded["confidence"] = min(_clamp_float(answer.get("confidence", 0.0), 0.0, 1.0), 0.35)
        guarded["reason"] = (
            "Rejected by verifier guardrail: the answer described a backpack-negative object "
            "such as a sign, cone, box, panel, or container."
        )
        return guarded

    query_has_color = bool(_query_color_words(query))
    required_cue_terms = cue_terms
    if query_has_color:
        required_cue_terms = _target_structural_cue_terms(target_category) or cue_terms
    cue_required = target_category in {"backpack", "bag", "knapsack"} or query_has_color
    if (
        cue_required
        and required_cue_terms
        and not any(term in visual_text for term in required_cue_terms)
    ):
        guarded = dict(answer)
        guarded["is_target"] = False
        guarded["confidence"] = min(_clamp_float(answer.get("confidence", 0.0), 0.0, 1.0), 0.45)
        guarded["reason"] = (
            "Rejected by verifier guardrail: colored or visually ambiguous targets require "
            "a non-color cue for the requested object in the verifier reason."
        )
        return guarded
    if target_category == "traffic cone":
        required_cone_context = {
            "base",
            "stripe",
            "stripes",
            "striped",
            "band",
            "bands",
            "reflective",
            "floor",
            "ground",
            "upright",
            "standing",
        }
        if not any(term in visual_text for term in required_cone_context):
            guarded = dict(answer)
            guarded["is_target"] = False
            guarded["confidence"] = min(_clamp_float(answer.get("confidence", 0.0), 0.0, 1.0), 0.45)
            guarded["reason"] = (
                "Rejected by verifier guardrail: traffic-cone matches require a floor/upright/base/stripe cue, "
                "not only an orange cone-like shape."
            )
            return guarded
    return answer


def _target_category(query: str) -> str:
    normalized = " ".join(re.split(r"[^a-z0-9]+", query.lower())).strip()
    for canonical, aliases in _TARGET_CATEGORY_ALIASES.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", normalized) for alias in aliases):
            return canonical
    stopwords = {"find", "look", "locate", "for", "my", "the", "a", "an", "to"}
    words = [
        word
        for word in re.split(r"[^a-z0-9]+", query.lower())
        if word and word not in stopwords and word not in _COLOR_WORDS
    ]
    return words[-1] if words else ""


_COLOR_WORDS = {
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "black",
    "white",
    "gray",
    "grey",
    "purple",
    "pink",
    "brown",
}


_TARGET_CATEGORY_ALIASES: dict[str, set[str]] = {
    "backpack": {"backpack", "bag", "knapsack", "rucksack", "schoolbag", "bookbag"},
    "suitcase": {"suitcase", "luggage", "roller bag", "rolling bag"},
    "bottle": {"bottle", "water bottle"},
    "cup": {"cup", "mug", "coffee cup"},
    "potted plant": {"potted plant", "plant", "flower pot", "flowerpot"},
    "laptop": {"laptop", "computer", "notebook computer"},
    "hard hat": {"hard hat", "helmet", "construction helmet", "safety helmet"},
    "traffic cone": {"traffic cone", "cone", "safety cone"},
    "stop sign": {"stop sign"},
}


_TARGET_CUE_TERMS: dict[str, set[str]] = {
    "backpack": {
        "backpack",
        "bag",
        "knapsack",
        "pack",
        "strap",
        "straps",
        "shoulder",
        "handle",
        "zipper",
        "zippers",
        "pocket",
        "pockets",
        "pouch",
        "soft",
        "fabric",
        "rounded",
        "side pocket",
    },
    "suitcase": {"suitcase", "luggage", "handle", "wheels", "roller", "case", "rectangular"},
    "bottle": {"bottle", "cap", "neck", "cylindrical", "cylinder", "label"},
    "cup": {"cup", "mug", "handle", "opening", "rim", "coffee"},
    "potted plant": {"plant", "potted", "pot", "leaves", "leaf", "stem", "greenery"},
    "laptop": {"laptop", "keyboard", "screen", "computer", "hinge", "open"},
    "hard hat": {"hard hat", "helmet", "brim", "dome", "ridge", "construction", "safety"},
    "traffic cone": {"traffic cone", "cone", "conical", "stripe", "base", "safety"},
    "stop sign": {"stop sign", "stop", "octagon", "sign"},
}


_TARGET_STRUCTURAL_CUE_TERMS: dict[str, set[str]] = {
    "backpack": {
        "strap",
        "straps",
        "shoulder",
        "handle",
        "zipper",
        "zippers",
        "pocket",
        "pockets",
        "pouch",
        "soft",
        "fabric",
        "rounded",
        "backpack-like",
        "bag-like",
        "pack-like",
        "pack outline",
        "soft pack outline",
        "shape consistent",
        "resembles a backpack",
        "distinct shape",
    },
    "suitcase": {
        "handle",
        "handles",
        "wheel",
        "wheels",
        "roller",
        "rolling",
        "telescoping",
        "upright",
        "rectangular",
    },
    "bottle": {"cap", "neck", "cylindrical", "cylinder", "label"},
    "cup": {"handle", "opening", "rim", "mug", "coffee"},
    "potted plant": {"leaves", "leaf", "stem", "greenery", "pot", "potted"},
    "laptop": {"keyboard", "screen", "hinge", "open"},
    "hard hat": {
        "hard hat",
        "hat",
        "brim",
        "dome",
        "ridge",
        "helmet",
        "helmet-like",
        "construction",
        "safety",
    },
    "traffic cone": {"traffic cone", "cone", "conical", "stripe", "base", "safety"},
    "stop sign": {"octagon", "sign"},
}


_TARGET_HARD_NEGATIVE_TERMS: dict[str, set[str]] = {
    "backpack": {"box", "sign", "cone", "panel", "container", "crate", "cylinder", "traffic"},
    "suitcase": {"sign", "cone", "plant", "bottle", "cup"},
    "bottle": {"sign", "cone", "box", "laptop", "plant"},
    "cup": {"sign", "cone", "box", "laptop", "plant"},
    "potted plant": {"sign", "cone", "box", "laptop", "bottle", "cup"},
    "laptop": {"sign", "cone", "box", "plant", "bottle", "cup"},
    "hard hat": {"sign", "cone", "box", "backpack", "bottle", "cup", "shelf", "rack", "beam"},
    "traffic cone": {
        "sign",
        "box",
        "backpack",
        "bottle",
        "cup",
        "helmet",
        "hat",
        "shelf",
        "rack",
        "beam",
    },
    "stop sign": {"backpack", "bottle", "cup", "plant", "laptop", "helmet"},
}


def _target_cue_terms(category: str) -> set[str]:
    return _TARGET_CUE_TERMS.get(category, {category} if category else set())


def _target_structural_cue_terms(category: str) -> set[str]:
    return _TARGET_STRUCTURAL_CUE_TERMS.get(category, set())


def _target_hard_negative_terms(category: str) -> set[str]:
    return _TARGET_HARD_NEGATIVE_TERMS.get(category, set())


def _target_verification_guidance(query: str) -> str:
    category = _target_category(query)
    cues = sorted(_target_cue_terms(category))
    if not cues:
        return "Use object shape and context, not only color."
    return "Expected non-color cues for this target include: " + ", ".join(cues[:8]) + "."


def _query_color_words(query: str) -> set[str]:
    return {word for word in re.split(r"[^a-z0-9]+", query.lower()) if word in _COLOR_WORDS}


def _planning_prompt(query: str, robot_pose: Pose, frontiers: list[dict[str, Any]]) -> str:
    options = _planning_frontier_options(robot_pose, frontiers[:8])
    return (
        "You are a visual-semantic advisor for a mobile robot object-search mission.\n"
        "You do not control velocity. Do not invent object ground truth.\n"
        "The robot's Nav2/frontier/KG planner already handled numeric geometry.\n"
        "Do not do math and do not compare raw coordinates or scores.\n"
        "Use the image to identify visible places, objects, landmarks, hazards, doors, corridors, rooms, signs, shelves, or aisles.\n"
        "Use the candidate option words only as plain-language context.\n"
        f'Target object: "{query}".\n'
        f"Candidate options, best geometric option first: {json.dumps(options, separators=(',', ':'))}\n"
        "Choose a frontier only if the image gives a semantic clue relevant to the target or to safe exploration.\n"
        "If the image gives no useful clue, set frontier_id to null and let the geometry planner continue.\n"
        "Return only one compact JSON object:\n"
        "{"
        '"frontier_id":"candidate id or null",'
        '"confidence":0.0,'
        '"semantic_novelty":0.0,'
        '"kg_relevance":0.0,'
        '"semantic_labels":{"places":[],"objects":[],"landmarks":[],"hazards":[],"spatial_relations":[]},'
        '"reason":"short visual reason"'
        "}"
    )


def _scene_ir_prompt(
    *,
    query: str,
    robot_pose: Pose,
    frontiers: list[dict[str, Any]],
    map_summary: dict[str, Any],
    point_cloud_summary: dict[str, Any],
) -> str:
    options = _planning_frontier_options(robot_pose, frontiers[:6])
    geometry_context = {
        "frontier_options": options,
        "map": _compact_map_summary(map_summary),
        "point_cloud": _compact_point_cloud_summary(point_cloud_summary),
    }
    return (
        "Create a compact semantic-map IR for a mobile robot from the current camera image.\n"
        "Do not invent hidden objects. Use only what is visible plus the provided map context.\n"
        "The map context is qualitative; do not do coordinate math.\n"
        "Use one-line JSON with no markdown fence, no indentation, and short labels.\n"
        f'Current search target: "{query}".\n'
        f"Map context: {json.dumps(geometry_context, separators=(',', ':'))}\n"
        "Return only one compact JSON object:\n"
        "{"
        '"objects":["short visible object labels"],'
        '"place_type":"corridor|room|aisle|doorway|unknown",'
        '"places":["short visible place labels"],'
        '"landmarks":["doors, signs, shelves, aisles, corners"],'
        '"hazards":["blocked path, people, glass, clutter"],'
        '"openings":["visible openings or likely exits"],'
        '"spatial_relations":["object near landmark"],'
        '"target_relevance":0.0,'
        '"confidence":0.0,'
        '"summary":"one sentence"'
        "}"
    )


def _compact_map_summary(map_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": map_summary.get("source", "unknown"),
        "coverage": map_summary.get("coverage", "unknown"),
        "unknown_space": map_summary.get("unknown_space", "unknown"),
        "occupied_space": map_summary.get("occupied_space", "unknown"),
    }


def _compact_point_cloud_summary(point_cloud_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "available": bool(point_cloud_summary.get("available", False)),
        "density": point_cloud_summary.get("density", "unknown"),
        "frame": point_cloud_summary.get("frame_id", "unknown"),
    }


def _planning_frontier_options(
    robot_pose: Pose, frontiers: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    for index, frontier in enumerate(frontiers):
        x, y = _frontier_xy(frontier)
        path_cost = _float_or_none(frontier.get("path_cost"))
        distance = path_cost
        if distance is None and x is not None and y is not None:
            distance = math.hypot(x - robot_pose.x, y - robot_pose.y)
        options.append(
            {
                "id": str(frontier.get("frontier_id") or frontier.get("id") or f"frontier_{index}"),
                "geometry_rank": index + 1,
                "direction": _relative_direction(robot_pose, x, y),
                "travel": _bucket(
                    distance, [(5.0, "near"), (14.0, "medium"), (26.0, "far")], "very_far"
                ),
                "unexplored_area": _bucket(
                    _float_or_none(frontier.get("information_gain")),
                    [(2.0, "small"), (5.0, "medium"), (8.0, "large")],
                    "very_large",
                ),
                "risk": _bucket(
                    _float_or_none(frontier.get("safety_risk")),
                    [(0.35, "low"), (0.7, "medium")],
                    "high",
                ),
                "reachable": _reachable_word(frontier.get("nav2_reachable")),
                "kind": str(frontier.get("frontier_type") or "frontier").replace("_", " "),
            }
        )
    return options


def _frontier_xy(frontier: dict[str, Any]) -> tuple[float | None, float | None]:
    x = _float_or_none(frontier.get("x"))
    y = _float_or_none(frontier.get("y"))
    if x is not None and y is not None:
        return x, y
    pose = frontier.get("pose_map")
    if isinstance(pose, dict):
        return _float_or_none(pose.get("x")), _float_or_none(pose.get("y"))
    return None, None


def _relative_direction(robot_pose: Pose, x: float | None, y: float | None) -> str:
    if x is None or y is None:
        return "unknown"
    bearing = math.atan2(y - robot_pose.y, x - robot_pose.x)
    relative = _normalize_angle(bearing - robot_pose.yaw)
    degrees = math.degrees(relative)
    if -22.5 <= degrees <= 22.5:
        return "ahead"
    if 22.5 < degrees <= 67.5:
        return "front_left"
    if 67.5 < degrees <= 112.5:
        return "left"
    if 112.5 < degrees <= 157.5:
        return "back_left"
    if degrees > 157.5 or degrees < -157.5:
        return "behind"
    if -157.5 <= degrees < -112.5:
        return "back_right"
    if -112.5 <= degrees < -67.5:
        return "right"
    return "front_right"


def _normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _bucket(
    value: float | None,
    thresholds: list[tuple[float, str]],
    overflow_label: str,
) -> str:
    if value is None:
        return "unknown"
    for threshold, label in thresholds:
        if value <= threshold:
            return label
    return overflow_label


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _reachable_word(value: Any) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _parse_json_object(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced + _balanced_json_candidates(text)
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    partial = _partial_json_fields(text)
    if partial:
        return partial
    return {
        "is_target": False,
        "confidence": 0.0,
        "reason": "Verifier did not return parseable JSON.",
    }


def _parse_planning_answer(text: str) -> dict[str, Any]:
    answer = _parse_json_object(text)
    frontier_match = re.search(r'"frontier_id"\s*:\s*(null|"([^"]+)")', text)
    if frontier_match:
        answer["frontier_id"] = (
            None if frontier_match.group(1) == "null" else frontier_match.group(2)
        )
    for key in ("confidence", "semantic_novelty", "kg_relevance"):
        match = re.search(rf'"{key}"\s*:\s*(-?\d+(?:\.\d+)?)', text)
        if match:
            answer[key] = float(match.group(1))
    if "reason" not in answer or answer["reason"] == "Verifier did not return parseable JSON.":
        answer["reason"] = "Parsed partial Gemma planner output."
    return answer


def _parse_scene_ir(text: str) -> dict[str, Any]:
    answer = _parse_json_object(text)
    partial_scene = _partial_scene_ir_fields(text)
    if answer.get("reason") == "Verifier did not return parseable JSON.":
        answer = partial_scene
    elif partial_scene:
        answer = {**partial_scene, **answer}
    return {
        "place_type": str(_first_text(answer.get("place_type")) or "unknown"),
        "places": _string_list(answer.get("places")),
        "objects": _string_list(answer.get("objects")),
        "landmarks": _string_list(answer.get("landmarks")),
        "hazards": _string_list(answer.get("hazards")),
        "openings": _string_list(answer.get("openings")),
        "spatial_relations": _string_list(answer.get("spatial_relations")),
        "target_relevance": _clamp_float(answer.get("target_relevance", 0.0), 0.0, 1.0),
        "confidence": _clamp_float(answer.get("confidence", 0.0), 0.0, 1.0),
        "summary": str(_first_text(answer.get("summary")) or "No parseable scene summary."),
    }


def _planner_max_new_tokens(configured_max: int) -> int:
    raw_value = os.getenv("JACKAL_VLM_PLANNER_MAX_NEW_TOKENS", "32")
    try:
        requested = int(raw_value)
    except ValueError:
        requested = 32
    return max(8, min(configured_max, requested))


def _verify_max_new_tokens(configured_max: int) -> int:
    raw_value = os.getenv("JACKAL_VLM_VERIFY_MAX_NEW_TOKENS", "32")
    try:
        requested = int(raw_value)
    except ValueError:
        requested = 32
    return max(16, min(configured_max, requested))


def _scene_max_new_tokens(configured_max: int) -> int:
    raw_value = os.getenv("JACKAL_VLM_SCENE_MAX_NEW_TOKENS", "48")
    try:
        requested = int(raw_value)
    except ValueError:
        requested = 48
    return max(24, min(configured_max, requested))


def _semantic_labels(answer: dict[str, Any]) -> dict[str, list[str]]:
    raw = answer.get("semantic_labels")
    if not isinstance(raw, dict):
        return {
            "places": [],
            "objects": [],
            "landmarks": [],
            "hazards": [],
            "spatial_relations": [],
        }
    return {
        "places": _string_list(raw.get("places")),
        "objects": _string_list(raw.get("objects")),
        "landmarks": _string_list(raw.get("landmarks")),
        "hazards": _string_list(raw.get("hazards")),
        "spatial_relations": _string_list(raw.get("spatial_relations")),
    }


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list | tuple | set):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _first_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list | tuple):
        for item in value:
            text = _first_text(item)
            if text:
                return text
    return str(value)


def _balanced_json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : index + 1])
                start = None
    return candidates


def _partial_json_fields(text: str) -> dict[str, Any]:
    """Recover explicit fields from a truncated JSON response.

    Local VLMs sometimes start a valid compact JSON answer but hit max token
    length before the closing braces. If the high-value fields are present, keep
    them instead of treating the visual decision as a hard rejection.
    """

    result: dict[str, Any] = {}
    bool_match = re.search(r'"is_target"\s*:\s*(true|false)', text, flags=re.IGNORECASE)
    if bool_match:
        result["is_target"] = bool_match.group(1).lower() == "true"
    confidence_match = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if confidence_match:
        result["confidence"] = float(confidence_match.group(1))
    label_match = re.search(r'"object_label"\s*:\s*"([^"]*)', text)
    if label_match:
        result["object_label"] = label_match.group(1)
    color_match = re.search(r'"color"\s*:\s*"([^"]*)', text)
    if color_match:
        result["attributes"] = {"color": color_match.group(1)}
    reason_match = re.search(r'"reason"\s*:\s*"([^"]*)', text, flags=re.DOTALL)
    if reason_match:
        result["reason"] = reason_match.group(1).strip()
    if "is_target" in result or "confidence" in result:
        result.setdefault("reason", "Recovered explicit fields from truncated Gemma JSON.")
        return result
    return {}


def _partial_scene_ir_fields(text: str) -> dict[str, Any]:
    """Recover scene IR fields from a local VLM response cut off by max tokens."""

    result: dict[str, Any] = {}
    for key in ("place_type", "summary"):
        match = re.search(rf'"{key}"\s*:\s*"([^"]*)', text, flags=re.DOTALL)
        if match:
            result[key] = match.group(1).strip()
    for key in ("objects", "places", "landmarks", "hazards", "openings", "spatial_relations"):
        items = _partial_array_strings(text, key)
        if items:
            result[key] = items
    for key in ("target_relevance", "confidence"):
        match = re.search(rf'"{key}"\s*:\s*(-?\d+(?:\.\d+)?)', text)
        if match:
            result[key] = float(match.group(1))
    if result and "summary" not in result:
        visible = (
            _string_list(result.get("objects"))
            + _string_list(result.get("landmarks"))
            + _string_list(result.get("places"))
        )
        if visible:
            result["summary"] = "Visible scene elements: " + ", ".join(visible[:6]) + "."
    if result and "confidence" not in result:
        result["confidence"] = 0.45
    return result


def _partial_array_strings(text: str, key: str) -> list[str]:
    array_start = re.search(rf'"{key}"\s*:\s*\[', text)
    if array_start:
        tail = text[array_start.end() :]
        close_index = tail.find("]")
        next_key = re.search(r',\s*"[A-Za-z_][A-Za-z0-9_]*"\s*:', tail)
        limit = len(tail)
        if close_index >= 0:
            limit = min(limit, close_index)
        if next_key is not None:
            limit = min(limit, next_key.start())
        return _dedupe_preserve_order(
            item.strip() for item in re.findall(r'"([^"]+)"', tail[:limit])
        )
    string_match = re.search(rf'"{key}"\s*:\s*"([^"]*)', text, flags=re.DOTALL)
    if not string_match:
        return []
    return _dedupe_preserve_order(
        item.strip() for item in re.split(r"[,;/|]", string_match.group(1)) if item.strip()
    )


def _dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        normalized = re.sub(r"\s+", " ", value).strip()
        key = normalized.lower()
        if not normalized or key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return deduped


def _clamp_float(value: Any, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = low
    if math.isnan(parsed):
        parsed = low
    return round(max(low, min(high, parsed)), 4)


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "candidate"


def _yolo_label_matches_query(label: str, query: str) -> bool:
    label_text = label.lower().strip()
    query_text = query.lower().replace("-", " ").strip()
    if label_text in query_text or query_text in label_text:
        return True
    query_terms = {term for term in re.split(r"[^a-z0-9]+", query_text) if term}
    label_terms = {term for term in re.split(r"[^a-z0-9]+", label_text) if term}
    if not label_terms:
        return False
    if _is_yolo_family_proposal(label_text, query_text, label_terms, query_terms):
        return True
    return label_terms.issubset(query_terms)


def _is_yolo_family_proposal(
    label_text: str,
    query_text: str,
    label_terms: set[str],
    query_terms: set[str],
) -> bool:
    """Allow known YOLO class families to propose synonym targets.

    This is proposal matching, not final acceptance: strict mode still requires
    Gemma to verify the crop before FOUND.
    """

    families = [
        (
            {"backpack", "bag", "knapsack", "rucksack", "schoolbag", "bookbag"},
            {"backpack", "handbag", "suitcase"},
        ),
        ({"suitcase", "luggage", "roller", "rolling"}, {"suitcase", "handbag", "backpack"}),
        ({"mug", "cup", "coffee"}, {"cup"}),
        ({"bottle", "water"}, {"bottle"}),
        ({"plant", "potted", "flowerpot"}, {"potted plant", "plant"}),
        ({"laptop", "computer", "notebook"}, {"laptop"}),
        ({"stop", "sign"}, {"stop sign"}),
    ]
    for target_terms, detector_terms in families:
        detector_matches = any(
            detector == label_text or detector in label_terms for detector in detector_terms
        )
        if detector_matches and bool(query_terms & target_terms):
            return True
    return any(
        alias in query_text and alias in label_text
        for aliases in _TARGET_CATEGORY_ALIASES.values()
        for alias in aliases
    )
