from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from jackal_kg_agent.models import ASRResponse, TTSResponse


class AudioRuntimeUnavailable(RuntimeError):
    """Raised when strict local audio mode is enabled but runtime pieces are missing."""


class ParakeetASRService:
    """Local NVIDIA Parakeet ASR adapter with deterministic fallback for CI.

    Set `JACKAL_ASR_STRICT=1` for robot experiments where a missing local ASR
    model should fail instead of returning the demo transcript.
    """

    def __init__(self) -> None:
        self.model_name = os.getenv("JACKAL_PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v2")
        self.strict = _env_flag("JACKAL_ASR_STRICT", default=False)
        self._model: Any | None = None

    def transcribe(
        self,
        audio_bytes: bytes | None = None,
        transcript_hint: str | None = None,
    ) -> ASRResponse:
        if audio_bytes:
            try:
                return self._transcribe_with_nemo(audio_bytes)
            except AudioRuntimeUnavailable:
                if self.strict:
                    raise
            except Exception as exc:
                if self.strict:
                    raise AudioRuntimeUnavailable(f"Parakeet ASR failed: {exc}") from exc
        text = transcript_hint or os.getenv("JACKAL_SIMULATION_TRANSCRIPT", "find my red backpack")
        confidence = 0.89 if transcript_hint else 0.25
        return ASRResponse(text=text, confidence=confidence, language="en")

    def status(self) -> dict[str, Any]:
        return {
            "provider": "parakeet",
            "model": self.model_name,
            "nemo_available": _has_module("nemo"),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "strict": self.strict,
        }

    def _transcribe_with_nemo(self, audio_bytes: bytes) -> ASRResponse:
        model = self._load_nemo_model()
        audio_path = _audio_bytes_to_wav(audio_bytes)
        try:
            result = model.transcribe([str(audio_path)])
        finally:
            audio_path.unlink(missing_ok=True)
        text = _extract_transcript(result)
        if not text:
            raise AudioRuntimeUnavailable("Parakeet returned an empty transcript.")
        return ASRResponse(text=text, confidence=0.90, language="en")

    def _load_nemo_model(self):
        if self._model is not None:
            return self._model
        try:
            import nemo.collections.asr as nemo_asr
        except ImportError as exc:
            raise AudioRuntimeUnavailable(
                "NVIDIA NeMo is not installed. Install NeMo locally for Parakeet ASR."
            ) from exc
        self._model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_name)
        return self._model


class PiperTTSService:
    """Local Piper TTS adapter with a tone fallback for CI and UI smoke tests."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        repo_root = Path(__file__).resolve().parents[2]
        default_piper_bin = repo_root / ".venv" / "bin" / "piper"
        default_model = (
            repo_root / "models" / "piper" / "en_US-lessac-medium" / "en_US-lessac-medium.onnx"
        )
        default_config = default_model.with_suffix(default_model.suffix + ".json")
        self.piper_bin = (
            os.getenv("PIPER_BIN")
            or shutil.which("piper")
            or (str(default_piper_bin) if default_piper_bin.exists() else None)
        )
        self.piper_model = os.getenv("PIPER_MODEL") or (
            str(default_model) if default_model.exists() else None
        )
        self.piper_config = os.getenv("PIPER_CONFIG") or (
            str(default_config) if default_config.exists() else None
        )
        self.strict = _env_flag("JACKAL_TTS_STRICT", default=False)

    def speak(self, text: str, voice: str = "en_US") -> TTSResponse:
        audio_id = _safe_audio_id(text, suffix="piper" if self._can_use_piper() else "sim")
        output_path = self.output_dir / f"{audio_id}.wav"
        if not output_path.exists():
            if self._can_use_piper():
                try:
                    self._write_piper_wav(output_path, text=text)
                except Exception as exc:
                    if self.strict:
                        raise AudioRuntimeUnavailable(f"Piper TTS failed: {exc}") from exc
                    self._write_notification_wav(output_path, text=text, voice=voice)
            else:
                if self.strict:
                    raise AudioRuntimeUnavailable(
                        "Piper is not configured. Set PIPER_BIN and PIPER_MODEL."
                    )
                self._write_notification_wav(output_path, text=text, voice=voice)
        return TTSResponse(audio_url=f"/tts/audio/{output_path.name}")

    def audio_path(self, filename: str) -> Path:
        return self.output_dir / filename

    def status(self) -> dict[str, Any]:
        return {
            "provider": "piper",
            "piper_bin": self.piper_bin,
            "piper_model": self.piper_model,
            "piper_model_exists": bool(self.piper_model and Path(self.piper_model).exists()),
            "strict": self.strict,
            "ready": self._can_use_piper(),
        }

    def _can_use_piper(self) -> bool:
        return bool(self.piper_bin and self.piper_model and Path(self.piper_model).exists())

    def _write_piper_wav(self, path: Path, *, text: str) -> None:
        command = [
            str(self.piper_bin),
            "--model",
            str(self.piper_model),
            "--output_file",
            str(path),
        ]
        if self.piper_config:
            command.extend(["--config", str(self.piper_config)])
        subprocess.run(
            command,
            input=text,
            text=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def _write_notification_wav(self, path: Path, *, text: str, voice: str) -> None:
        _ = (text, voice)
        sample_rate = 16_000
        duration_s = 0.55
        frames = int(sample_rate * duration_s)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            for index in range(frames):
                envelope = min(1.0, index / 1200) * min(1.0, (frames - index) / 1200)
                sample = int(12000 * envelope * math.sin(2 * math.pi * 880 * index / sample_rate))
                wav.writeframesraw(sample.to_bytes(2, byteorder="little", signed=True))


def _extract_transcript(result: Any) -> str:
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, str):
            return first.strip()
        text = getattr(first, "text", None)
        if text:
            return str(text).strip()
    text = getattr(result, "text", None)
    return str(text).strip() if text else ""


def _audio_bytes_to_wav(audio_bytes: bytes) -> Path:
    if audio_bytes.startswith(b"RIFF"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            path = Path(handle.name)
            handle.write(audio_bytes)
            return path
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioRuntimeUnavailable(
            "Browser audio is not WAV and ffmpeg is unavailable for conversion."
        )
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as source:
        source_path = Path(source.name)
        source.write(audio_bytes)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as target:
        target_path = Path(target.name)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(source_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(target_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        source_path.unlink(missing_ok=True)
    return target_path


def _safe_audio_id(text: str, *, suffix: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in text)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return (cleaned[:80] or "notification") + f"_{suffix}"


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None
