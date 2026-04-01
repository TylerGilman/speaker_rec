import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, Query, HTTPException, WebSocket, WebSocketDisconnect

from speaker_rec.embeddings import load_model, load_audio, extract_embedding, SAMPLE_RATE, MIN_SEGMENT_SEC
from speaker_rec.enroll import enroll_speaker
from speaker_rec.identify import identify_speakers, cosine_similarity
from speaker_rec.store import list_speakers, delete_speaker, get_all_embeddings, DEFAULT_DB

import numpy as np
from collections import defaultdict

app = FastAPI(title="Speaker Recognition API")

_device = "cpu"
_db_path = DEFAULT_DB


def _get_model():
    return load_model(device=_device)


def _save_upload(upload: UploadFile, suffix=".wav") -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(upload.file.read())
    tmp.close()
    return Path(tmp.name)


@app.post("/enroll")
async def api_enroll(
    name: str = Form(...),
    audio: UploadFile = File(...),
):
    path = _save_upload(audio)
    try:
        model = _get_model()
        results = enroll_speaker(model, name, [str(path)], _db_path)
        return {"status": "ok", "enrolled": results}
    finally:
        path.unlink(missing_ok=True)


@app.post("/identify")
async def api_identify(
    audio: UploadFile = File(...),
    transcript: UploadFile = File(...),
    threshold: float = Query(0.25),
):
    audio_path = _save_upload(audio)
    transcript_path = _save_upload(transcript, suffix=".json")
    try:
        model = _get_model()
        with open(transcript_path) as f:
            transcript_data = json.load(f)
        results = identify_speakers(model, str(audio_path), transcript_data, threshold, _db_path)
        if "error" in results:
            raise HTTPException(status_code=400, detail=results["error"])
        return {"status": "ok", "matches": results}
    finally:
        audio_path.unlink(missing_ok=True)
        transcript_path.unlink(missing_ok=True)


@app.websocket("/ws/identify")
async def ws_identify(websocket: WebSocket):
    """Real-time speaker identification over WebSocket.

    Client sends JSON messages:
        {"speaker": "speaker1", "audio": "<base64 wav bytes>"}

    Server responds immediately:
        {"speaker": "speaker1", "match": "Trump", "score": 0.82, "segments": 3}

    The server accumulates embeddings per speaker label and refines
    confidence as more segments arrive.
    """
    await websocket.accept()
    model = _get_model()
    enrolled_embs, enrolled_meta = get_all_embeddings(_db_path)

    if len(enrolled_meta) == 0:
        await websocket.send_json({"error": "No enrolled speakers"})
        await websocket.close()
        return

    # Group enrolled embeddings by name for matching
    name_to_indices = defaultdict(list)
    for i, meta in enumerate(enrolled_meta):
        name_to_indices[meta["name"]].append(i)

    # Accumulate embeddings per speaker label across the session
    speaker_embeddings = defaultdict(list)

    try:
        while True:
            data = await websocket.receive_json()
            speaker_label = data.get("speaker")
            audio_b64 = data.get("audio")

            if not speaker_label or not audio_b64:
                await websocket.send_json({"error": "need 'speaker' and 'audio' fields"})
                continue

            # Decode base64 audio, save to temp file for torchaudio
            import base64
            audio_bytes = base64.b64decode(audio_b64)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp.write(audio_bytes)
            tmp.close()

            try:
                waveform = load_audio(tmp.name)
                if waveform.shape[1] < SAMPLE_RATE * MIN_SEGMENT_SEC:
                    await websocket.send_json({
                        "speaker": speaker_label,
                        "error": "segment too short (< 0.5s)",
                    })
                    continue

                emb = extract_embedding(model, waveform)
                speaker_embeddings[speaker_label].append(emb)

                # Average all embeddings for this speaker so far
                avg_emb = np.mean(speaker_embeddings[speaker_label], axis=0)

                # Find best match
                best_name, best_score = "UNKNOWN", -1.0
                for name, indices in name_to_indices.items():
                    scores = [cosine_similarity(avg_emb, enrolled_embs[i]) for i in indices]
                    max_score = max(scores)
                    if max_score > best_score:
                        best_score = max_score
                        best_name = name

                await websocket.send_json({
                    "speaker": speaker_label,
                    "match": best_name,
                    "score": round(best_score, 4),
                    "segments": len(speaker_embeddings[speaker_label]),
                })
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    except WebSocketDisconnect:
        pass


@app.get("/speakers")
async def api_list_speakers():
    return {"speakers": list_speakers(_db_path)}


@app.delete("/speakers/{name}")
async def api_delete_speaker(name: str):
    deleted = delete_speaker(name, _db_path)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Speaker '{name}' not found")
    return {"status": "ok", "deleted": deleted}


@app.get("/health")
async def health():
    return {"status": "ok"}


def run(host="0.0.0.0", port=8000, device="cpu", db_path=DEFAULT_DB):
    import uvicorn
    global _device, _db_path
    _device = device
    _db_path = db_path
    uvicorn.run(app, host=host, port=port)
