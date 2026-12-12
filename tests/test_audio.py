from __future__ import annotations

import wave

from jackal_kg_agent.audio import _audio_bytes_to_wav


def test_audio_bytes_to_wav_preserves_wav_payload(tmp_path):
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframesraw((0).to_bytes(2, byteorder="little", signed=True) * 160)

    output = _audio_bytes_to_wav(source.read_bytes())

    assert output.suffix == ".wav"
    assert output.read_bytes().startswith(b"RIFF")
    output.unlink()
