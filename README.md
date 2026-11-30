# speaker_rec

Speaker enrollment, diarization labeling, and real-time voice identification using ECAPA-TDNN embeddings and pyannote.

<!-- TODO: add screenshot/GIF/demo -->

## Overview

`speaker_rec` maps anonymous diarization speaker labels (such as `SPEAKER_00`, `SPEAKER_01`) to known identities using pretrained speaker embeddings.

- **Speaker embeddings (`speechbrain/spkrec-ecapa-voxceleb`)**: Extracts 192-dimensional ECAPA-TDNN embeddings via SpeechBrain (`EncoderClassifier`). Audio is decoded with `torchaudio`, downmixed to mono, and resampled to 16 kHz. Segments shorter than 0.5 s are skipped.
- **Persistent embedding store (SQLite)**: Stores raw `float32` 192-D embedding blobs alongside speaker names and source paths in a local WAL-mode SQLite database (`~/.speaker_rec/speakers.db` by default), supporting multiple enrollment clips per speaker.
- **Diarization (`pyannote/speaker-diarization-3.1`)**: Produces time-stamped speaker turn segments (`speaker`, `start`, `end`) via `pyannote.audio`.
- **Cluster-level matching**: For each diarized speaker label, segment embeddings are mean-pooled into a single speaker vector and scored via cosine similarity against every enrolled embedding. Each enrolled identity is scored by its max similarity across enrolled clips; matches below the cosine threshold (default `0.25`) return `UNKNOWN`.
- **Batch and streaming interfaces**: Exposes a CLI, a FastAPI REST API for enrollment and transcript-based identification, and a WebSocket endpoint (`/ws/identify`) that accumulates segment embeddings per speaker label and refines predictions as new audio chunks arrive.

## Architecture

```text
Enrollment clips ──► embeddings.py (ECAPA-TDNN, 192-D) ──► store.py (SQLite WAL)
                                                                 │
Target audio ──► diarize.py (pyannote 3.1)                       │
                       │  segments [{speaker, start, end}]       │
                       ▼                                         ▼
                 identify.py (segment mean-pool + max cosine match)
                       │
                       ├──► cli.py    (python -m speaker_rec)
                       └──► server.py (FastAPI REST + WS /ws/identify)
```

Key modules in `speaker_rec/`:

- `embeddings.py`: Model loading/caching per device (`cpu`/`cuda`), 16 kHz mono resampling, full-clip and time-sliced embedding extraction.
- `store.py`: SQLite schema (`speakers` table with index on `name`), `float32` blob serialization, CRUD helpers.
- `enroll.py`: Multi-clip enrollment pipeline (`enroll_speaker`).
- `diarize.py`: Cached `pyannote/speaker-diarization-3.1` wrapper returning segment lists.
- `identify.py`: Transcript loading, per-label mean embedding computation, thresholded cosine matching.
- `cli.py` / `__main__.py`: `argparse` CLI entry point (`enroll`, `identify`, `list`, `delete`, `serve`).
- `server.py`: FastAPI HTTP and WebSocket service served with `uvicorn`.

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Models and credentials

- **ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`)**: Downloaded automatically on first run and cached under `pretrained_models/spkrec-ecapa-voxceleb`. No token required.
- **Pyannote diarization (`pyannote/speaker-diarization-3.1`)**: Required only when using `speaker_rec.diarize` (or the diarization test). Accept the model terms on Hugging Face for `pyannote/speaker-diarization-3.1` (and its gated dependency `pyannote/segmentation-3.0`), then expose a Hugging Face access token via the `HF_TOKEN` environment variable or a local `.env` file (loaded by `python-dotenv`):

```bash
export HF_TOKEN=your_huggingface_token
```

## Usage

### CLI

Run via `python -m speaker_rec`. Global flags (`--db`, `--device`) must precede the subcommand.

```bash
# Enroll a speaker from one or more audio clips
python -m speaker_rec --device cpu enroll --name "Alice" --audio alice_1.wav alice_2.wav

# List enrolled speakers and clip counts
python -m speaker_rec list

# Identify speakers in a diarized transcript JSON
python -m speaker_rec identify \
  --audio meeting.wav \
  --transcript transcript.json \
  --threshold 0.25

# Delete all embeddings for a speaker
python -m speaker_rec delete --name "Alice"

# Start the FastAPI server (defaults: --host 0.0.0.0 --port 8000)
python -m speaker_rec --db ~/.speaker_rec/speakers.db --device cuda serve --port 8000
```

Expected `transcript.json` format (matches the output of `speaker_rec.diarize.diarize`):

```json
[
  {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.2},
  {"speaker": "SPEAKER_01", "start": 5.4, "end": 11.8}
]
```

### Python API (diarize + identify)

```python
from speaker_rec import load_model, enroll_speaker, identify_speakers
from speaker_rec.diarize import diarize

model = load_model(device="cpu")
enroll_speaker(model, "Alice", ["alice_ref.wav"])
segments = diarize("meeting.wav", device="cpu")
matches = identify_speakers(model, "meeting.wav", segments, threshold=0.25)
```

### Server API

Start with `python -m speaker_rec serve`. Endpoints:

| Method / Path | Parameters / Payload | Description |
| --- | --- | --- |
| `POST /enroll` | Multipart form: `name`, `audio` | Extract embedding and store clip for speaker |
| `POST /identify` | Multipart form: `audio`, `transcript` (JSON); query: `threshold` (default `0.25`) | Map transcript speaker labels to enrolled names |
| `WS /ws/identify` | JSON frames: `{"speaker": "<label>", "audio": "<base64 audio>"}` | Incremental per-session speaker identification |
| `GET /speakers` | None | List enrolled speakers, clip counts, and sources |
| `DELETE /speakers/{name}` | Path: `name` | Remove all embeddings for a speaker |
| `GET /health` | None | Health check (`{"status": "ok"}`) |

Each `/ws/identify` frame returns `{"speaker": "<label>", "match": "<name>", "score": 0.82, "segments": 3}` using the running mean of all valid (`>= 0.5s`) segments received for that speaker label in the session.

### Integration test

`tests/test_with_youtube.py` downloads two public YouTube clips via `yt-dlp` (cached in `tests/fixtures/`), verifies 192-D embedding extraction and same-speaker cosine similarity, and runs enrollment + identification with both a hardcoded transcript and `pyannote` diarization (requires `HF_TOKEN` unless diarization output is already cached):

```bash
python tests/test_with_youtube.py --device cpu
# Optional flags: --redownload, --rediarize
```

## Status / Known Gaps

- **Diarization is not wired into the CLI or REST API**: `speaker_rec/diarize.py` is usable from Python and tested in `tests/test_with_youtube.py`, but `cli.py` and `server.py` currently require a pre-computed transcript JSON.
- **WebSocket matching lacks thresholding and live reloads**: `/ws/identify` does not apply a minimum cosine similarity threshold (it never returns `UNKNOWN` when speakers are enrolled) and loads the SQLite database once on connection, so enrollments or deletions mid-session require reconnecting.
- **Per-segment audio decoding**: `identify.py` calls `extract_segment_embedding()` per segment, which re-loads and resamples the full audio file on every segment rather than decoding it once.
- **Packaging and tests**: There is no `pyproject.toml` / console script entry point yet, and test coverage consists of the online YouTube integration script rather than offline unit tests.

## Repository Layout

```text
speaker_rec/
├── __init__.py          # Public library exports (excludes diarize)
├── __main__.py          # `python -m speaker_rec` entry point
├── cli.py               # CLI subcommands (enroll, identify, list, delete, serve)
├── diarize.py           # pyannote/speaker-diarization-3.1 pipeline wrapper
├── embeddings.py        # SpeechBrain ECAPA-TDNN loading and audio preprocessing
├── enroll.py            # Speaker enrollment workflow
├── identify.py          # Segment embedding aggregation and cosine matching
├── server.py            # FastAPI REST + WebSocket API
└── store.py             # SQLite WAL embedding store
tests/
└── test_with_youtube.py # End-to-end yt-dlp + ECAPA-TDNN + pyannote test script
requirements.txt
LICENSE
```

## License

MIT License. See [LICENSE](LICENSE).
