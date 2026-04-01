import json
from collections import defaultdict

import numpy as np
from numpy.linalg import norm

from speaker_rec.embeddings import extract_segment_embedding
from speaker_rec.store import get_all_embeddings, DEFAULT_DB


def load_transcript(path):
    with open(path) as f:
        return json.load(f)


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (norm(a) * norm(b)))


def compute_speaker_embeddings(model, audio_path, transcript):
    segments_by_speaker = defaultdict(list)
    for seg in transcript:
        segments_by_speaker[seg["speaker"]].append(seg)

    speaker_embeddings = {}
    for label, segs in segments_by_speaker.items():
        embs = []
        for seg in segs:
            emb = extract_segment_embedding(model, audio_path, seg["start"], seg["end"])
            if emb is not None:
                embs.append(emb)
        if embs:
            speaker_embeddings[label] = np.mean(embs, axis=0)
    return speaker_embeddings


def match_speakers(speaker_embeddings, enrolled_embeddings, enrolled_metadata, threshold=0.25):
    name_to_indices = defaultdict(list)
    for i, meta in enumerate(enrolled_metadata):
        name_to_indices[meta["name"]].append(i)

    results = {}
    for label, emb in speaker_embeddings.items():
        best_name, best_score = "UNKNOWN", -1.0
        for name, indices in name_to_indices.items():
            scores = [cosine_similarity(emb, enrolled_embeddings[i]) for i in indices]
            max_score = max(scores)
            if max_score > best_score:
                best_score = max_score
                best_name = name
        if best_score < threshold:
            best_name = "UNKNOWN"
        results[label] = {"match": best_name, "score": best_score}
    return results


def identify_speakers(model, audio_path, transcript, threshold=0.25, db_path=DEFAULT_DB):
    enrolled_embs, enrolled_meta = get_all_embeddings(db_path)
    if len(enrolled_meta) == 0:
        return {"error": "No enrolled speakers"}
    speaker_embs = compute_speaker_embeddings(model, audio_path, transcript)
    return match_speakers(speaker_embs, enrolled_embs, enrolled_meta, threshold)
