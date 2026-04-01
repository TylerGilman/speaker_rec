import argparse

from speaker_rec.embeddings import load_model
from speaker_rec.store import DEFAULT_DB, list_speakers, delete_speaker
from speaker_rec.enroll import enroll_speaker
from speaker_rec.identify import load_transcript, identify_speakers


def cmd_enroll(args):
    model = load_model(device=args.device)
    results = enroll_speaker(model, args.name, args.audio, args.db)
    print(f"Enrolled '{args.name}' with {len(results)} clip(s).")


def cmd_identify(args):
    model = load_model(device=args.device)
    transcript = load_transcript(args.transcript)
    results = identify_speakers(model, args.audio, transcript, args.threshold, args.db)

    if "error" in results:
        print(results["error"])
        return

    print("Results:")
    for label, info in sorted(results.items()):
        print(f"  {label} -> {info['match']} (score: {info['score']:.3f})")


def cmd_list(args):
    speakers = list_speakers(args.db)
    if not speakers:
        print("No enrolled speakers.")
        return
    for s in speakers:
        print(f"  {s['name']} ({s['clips']} clip(s))")
        for src in s["sources"]:
            print(f"    - {src}")


def cmd_delete(args):
    deleted = delete_speaker(args.name, args.db)
    print(f"Deleted {deleted} embedding(s) for '{args.name}'.")


def cmd_serve(args):
    from speaker_rec.server import run
    print(f"Starting server on {args.host}:{args.port} (device={args.device})")
    run(host=args.host, port=args.port, device=args.device, db_path=args.db)


def main():
    parser = argparse.ArgumentParser(prog="speaker_rec")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite database path")
    parser.add_argument("--device", default="cpu", help="Device: cpu or cuda")
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="Enroll a known speaker")
    p_enroll.add_argument("--name", required=True, help="Speaker name")
    p_enroll.add_argument("--audio", nargs="+", required=True, help="Audio file(s)")

    p_identify = sub.add_parser("identify", help="Identify speakers in a transcript")
    p_identify.add_argument("--audio", required=True, help="Source audio file")
    p_identify.add_argument("--transcript", required=True, help="Transcript JSON file")
    p_identify.add_argument("--threshold", type=float, default=0.25)

    sub.add_parser("list", help="List enrolled speakers")

    p_delete = sub.add_parser("delete", help="Delete an enrolled speaker")
    p_delete.add_argument("--name", required=True)

    p_serve = sub.add_parser("serve", help="Start the API server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    cmds = {"enroll": cmd_enroll, "identify": cmd_identify, "list": cmd_list, "delete": cmd_delete, "serve": cmd_serve}
    cmds[args.command](args)
