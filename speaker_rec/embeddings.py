import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

SAMPLE_RATE = 16000
MIN_SEGMENT_SEC = 0.5


_model_cache = {}


def load_model(device="cpu"):
    if device not in _model_cache:
        run_opts = {"device": device}
        _model_cache[device] = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts=run_opts,
        )
    return _model_cache[device]


def load_audio(path):
    signal, sr = torchaudio.load(path)
    if signal.shape[0] > 1:
        signal = signal.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        signal = torchaudio.functional.resample(signal, sr, SAMPLE_RATE)
    return signal


def extract_embedding(model, waveform):
    with torch.no_grad():
        emb = model.encode_batch(waveform)
    return emb.squeeze().cpu().numpy()


def extract_segment_embedding(model, audio_path, start_sec, end_sec):
    waveform = load_audio(audio_path)
    start_sample = int(start_sec * SAMPLE_RATE)
    end_sample = int(end_sec * SAMPLE_RATE)
    segment = waveform[:, start_sample:end_sample]
    if segment.shape[1] < SAMPLE_RATE * MIN_SEGMENT_SEC:
        return None
    return extract_embedding(model, segment)
