from speaker_rec.embeddings import load_model, load_audio, extract_embedding
from speaker_rec.enroll import enroll_speaker
from speaker_rec.identify import identify_speakers, cosine_similarity
from speaker_rec.store import (
    add_speaker,
    get_all_embeddings,
    list_speakers,
    delete_speaker,
)

__all__ = [
    "load_model",
    "load_audio",
    "extract_embedding",
    "enroll_speaker",
    "identify_speakers",
    "cosine_similarity",
    "add_speaker",
    "get_all_embeddings",
    "list_speakers",
    "delete_speaker",
]
