from speaker_rec.embeddings import load_audio, extract_embedding
from speaker_rec.store import add_speaker, DEFAULT_DB


def enroll_speaker(model, name, audio_paths, db_path=DEFAULT_DB):
    results = []
    for path in audio_paths:
        waveform = load_audio(path)
        embedding = extract_embedding(model, waveform)
        add_speaker(name, embedding, path, db_path)
        results.append({"name": name, "source": str(path), "embedding_dim": len(embedding)})
    return results
