"""
Integration test for speaker_rec using YouTube audio.

Downloads two clips of the same speaker (Trump), enrolls from one,
and verifies identification against the other. Clips are cached in
tests/fixtures/ so they only download once.

Usage:
    .venv/bin/python tests/test_with_youtube.py [--device cpu|cuda] [--redownload]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from speaker_rec.embeddings import load_model, load_audio, extract_embedding, SAMPLE_RATE
from speaker_rec.enroll import enroll_speaker
from speaker_rec.identify import identify_speakers, cosine_similarity
from speaker_rec.store import get_all_embeddings, delete_speaker

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Two different clips of the same speaker
CLIPS = {
    "clip_a": {
        "url": "https://www.youtube.com/watch?v=1ryqgcqMgkI",
        "label": "Trump press Q&A",
    },
    "clip_b": {
        "url": "https://www.youtube.com/watch?v=fn73x2ij9GE",
        "label": "Trump cabinet meeting",
    },
}

MAX_DURATION_SEC = 30


def find_clip(name):
    """Check if a clip already exists in fixtures (any extension)."""
    if not FIXTURES_DIR.exists():
        return None
    for f in FIXTURES_DIR.iterdir():
        if f.stem == name:
            return f
    return None


def download_clip(url, output_path):
    """Download audio in best available format, preserving correct extension."""
    # Use %(ext)s so yt-dlp adds the real extension
    output_template = str(output_path.parent / output_path.stem) + ".%(ext)s"
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--format", "bestaudio",
        "--no-playlist",
        "--quiet",
        "-o", output_template,
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  yt-dlp error: {result.stderr}")
        return None
    return find_clip(output_path.stem)


def ensure_clips(redownload=False):
    """Download clips if not already cached in tests/fixtures/."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = {}
    for name, clip in CLIPS.items():
        existing = find_clip(name)
        if existing and not redownload:
            print(f"  {clip['label']}: cached ({existing.name})")
            downloaded[name] = existing
            continue

        # Remove old file if redownloading
        if existing:
            existing.unlink()

        print(f"  {clip['label']}: downloading...")
        out = FIXTURES_DIR / name
        actual_path = download_clip(clip["url"], out)
        if not actual_path:
            print(f"  FAILED to download {name}.")
            sys.exit(1)
        downloaded[name] = actual_path
        print(f"  Saved to {actual_path.name}")
    return downloaded


def test_embedding_extraction(model, audio_path, clip_label):
    print(f"\n[Test] Embedding extraction — {clip_label}")
    print(f"  Source: {audio_path.name}")
    waveform = load_audio(str(audio_path))
    duration_sec = waveform.shape[1] / SAMPLE_RATE
    max_samples = MAX_DURATION_SEC * SAMPLE_RATE
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
        print(f"  Audio: {duration_sec:.1f}s total, trimmed to {MAX_DURATION_SEC}s")
    else:
        print(f"  Audio: {duration_sec:.1f}s")
    emb = extract_embedding(model, waveform)
    assert emb.shape == (192,), f"Expected (192,), got {emb.shape}"
    assert not np.all(emb == 0), "Embedding is all zeros"
    print(f"  Embedding: dim={emb.shape[0]}, norm={np.linalg.norm(emb):.4f}")
    print(f"  PASS")
    return emb


def test_same_speaker_similarity(emb_a, emb_b, label_a, label_b):
    print(f"\n[Test] Same-speaker similarity — {label_a} vs {label_b}")
    score = cosine_similarity(emb_a, emb_b)
    print(f"  Cosine similarity: {score:.4f} (threshold: 0.25)")
    assert score > 0.25, f"Same-speaker score too low: {score:.4f} (expected > 0.25)"
    print(f"  PASS")
    return score


def test_enroll_and_identify_fake_transcript(model, clip_a_path, clip_b_path, label_a, label_b, db_path):
    print(f"\n[Test] Enroll + Identify (hardcoded transcript)")
    print(f"  Enroll source:   {label_a} ({clip_a_path.name})")
    print(f"  Identify source: {label_b} ({clip_b_path.name})")

    enroll_speaker(model, "Trump", [str(clip_a_path)], db_path)
    _, meta = get_all_embeddings(db_path)
    assert len(meta) == 1, f"Expected 1 enrolled, got {len(meta)}"
    print(f"  Enrolled: {meta[0]['name']} (1 clip)")

    transcript = [
        {"speaker": "speaker1", "start": 0.0, "end": 15.0, "text": "segment 1"},
        {"speaker": "speaker1", "start": 15.0, "end": 30.0, "text": "segment 2"},
    ]
    print(f"  Transcript: 2 segments, 0-30s, labeled 'speaker1'")

    results = identify_speakers(model, str(clip_b_path), transcript, threshold=0.25, db_path=db_path)
    assert "error" not in results, f"Identification failed: {results}"
    match = results["speaker1"]
    print(f"  Result: speaker1 -> {match['match']} (score: {match['score']:.4f})")
    assert match["match"] == "Trump", f"Expected 'Trump', got '{match['match']}'"
    print(f"  PASS")

    delete_speaker("Trump", db_path)


def test_enroll_and_identify_diarized(model, clip_a_path, clip_b_path, label_a, label_b, db_path, device, rediarize=False):
    print(f"\n[Test] Enroll + Identify (pyannote diarization)")
    print(f"  Enroll source:   {label_a} ({clip_a_path.name})")
    print(f"  Identify source: {label_b} ({clip_b_path.name})")

    from speaker_rec.diarize import diarize

    enroll_speaker(model, "Trump", [str(clip_a_path)], db_path)
    _, meta = get_all_embeddings(db_path)
    assert len(meta) == 1, f"Expected 1 enrolled, got {len(meta)}"
    print(f"  Enrolled: {meta[0]['name']} (1 clip)")

    # Cache diarization results to avoid re-running (slow on CPU)
    diarization_cache = FIXTURES_DIR / f"{clip_b_path.stem}_diarization.json"
    if diarization_cache.exists() and not rediarize:
        print(f"  Diarization: cached ({diarization_cache.name})")
        with open(diarization_cache) as f:
            segments = json.load(f)
    else:
        print(f"  Diarizing {clip_b_path.name} (this is slow on CPU)...")
        segments = diarize(str(clip_b_path), device=device)
        with open(diarization_cache, "w") as f:
            json.dump(segments, f, indent=2)
        print(f"  Cached to {diarization_cache.name}")
    print(f"  Found {len(segments)} segments across {len(set(s['speaker'] for s in segments))} speakers:")
    for spk in sorted(set(s["speaker"] for s in segments)):
        spk_segs = [s for s in segments if s["speaker"] == spk]
        total_dur = sum(s["end"] - s["start"] for s in spk_segs)
        print(f"    {spk}: {len(spk_segs)} segments, {total_dur:.1f}s total")

    results = identify_speakers(model, str(clip_b_path), segments, threshold=0.25, db_path=db_path)
    assert "error" not in results, f"Identification failed: {results}"

    print(f"  Identification results:")
    trump_found = False
    for label, info in sorted(results.items()):
        print(f"    {label} -> {info['match']} (score: {info['score']:.4f})")
        if info["match"] == "Trump":
            trump_found = True

    assert trump_found, "Trump not identified in any speaker segment"
    print(f"  PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--redownload", action="store_true", help="Force re-download cached clips")
    parser.add_argument("--rediarize", action="store_true", help="Force re-run diarization")
    args = parser.parse_args()

    print("Checking test clips...")
    downloaded = ensure_clips(redownload=args.redownload)

    tmpdir = tempfile.mkdtemp(prefix="speaker_rec_test_")
    db_path = Path(tmpdir) / "test.db"

    print(f"\nLoading model (device={args.device})...")
    model = load_model(device=args.device)

    label_a = CLIPS["clip_a"]["label"]
    label_b = CLIPS["clip_b"]["label"]

    emb_a = test_embedding_extraction(model, downloaded["clip_a"], label_a)
    emb_b = test_embedding_extraction(model, downloaded["clip_b"], label_b)
    test_same_speaker_similarity(emb_a, emb_b, label_a, label_b)
    test_enroll_and_identify_fake_transcript(model, downloaded["clip_a"], downloaded["clip_b"], label_a, label_b, db_path)
    test_enroll_and_identify_diarized(model, downloaded["clip_a"], downloaded["clip_b"], label_a, label_b, db_path, args.device, args.rediarize)

    print("\n=== All tests passed ===")

    # Clean up temp db only, fixtures are kept
    import shutil
    shutil.rmtree(tmpdir)


if __name__ == "__main__":
    main()
