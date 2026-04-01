import os

from dotenv import load_dotenv

load_dotenv()

_pipeline_cache = {}


def load_pipeline(device="cpu"):
    if device not in _pipeline_cache:
        from pyannote.audio import Pipeline

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN env var required for pyannote diarization")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        import torch
        pipeline.to(torch.device(device))
        _pipeline_cache[device] = pipeline
    return _pipeline_cache[device]


def diarize(audio_path, device="cpu"):
    """Run speaker diarization on an audio file.

    Returns list of segments:
        [{"speaker": "SPEAKER_00", "start": 0.0, "end": 5.2}, ...]
    """
    pipeline = load_pipeline(device)
    diarization = pipeline(audio_path)

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "speaker": speaker,
            "start": turn.start,
            "end": turn.end,
        })
    return segments
