"""How much does streaming + review cost or save? Owner: Alyaa. (TASKS: 'time to first field, review time per note')

For every sample note it measures, with a simulated clinician who answers after --think seconds:
  first_field_s   time until the FIRST field appears on screen (streaming)
  whole_answer_s  time the clinician would wait to see ANYTHING without streaming (generate_batch of the same prompt)
  review_wait_s   total time spent waiting for the clinician (this is human time, not model time)
  total_s         start to final FHIR bundle, including review waits
The point for the slides: with streaming the first field appears after first_field_s instead of whole_answer_s.

Run:  python benchmarks/measure_stream.py --repeats 5 --think 0
      python benchmarks/measure_stream.py --notes note_01.txt note_03.txt
With ENGINE=mock the numbers only test the script, and only note_01.txt is used by default (the mock always
answers with note_01's data, so the validator rightly rejects it for any other note). Use the real engine for the report.
"""
import argparse
import asyncio
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def one_run(note: str, think: float) -> dict:
    from app import pipeline
    from app.schema.fhir_models import extraction_json_schema
    from app.schema.prompts import build_prompt
    from app.serving import get_engine

    t0 = time.perf_counter()
    first_field = None
    stats = {}
    waited = 0.0       # human time, measured here: when the pipeline is driven in-process, its own review_wait_s
                       # misses the think time (its timer starts only after we resume it)
    async for ev in pipeline.extract_stream(note):
        if ev["type"] == "field" and first_field is None:
            first_field = time.perf_counter() - t0
        elif ev["type"] == "review_required":
            t_think = time.perf_counter()
            await asyncio.sleep(think)                       # the clinician reads the card
            waited += time.perf_counter() - t_think
            await pipeline.submit_review(ev["session_id"], {"action": "approve"})
        elif ev["type"] == "done":
            stats = ev["stats"]
        elif ev["type"] == "error":
            raise RuntimeError(ev["message"])
    t1 = time.perf_counter()
    await get_engine().generate_batch([build_prompt(note)], extraction_json_schema())
    whole = time.perf_counter() - t1
    return {"first_field_s": first_field, "whole_answer_s": whole, "review_wait_s": waited,
            "reviews": stats.get("reviews"), "total_s": stats.get("total_s")}


def _mean(values):
    vals = [v for v in values if v is not None]          # a run with no field has first_field_s = None
    return round(statistics.mean(vals), 3) if vals else None


def pick_notes(args) -> dict:
    from app import config
    notes = {p.name: p.read_text(encoding="utf-8").strip()
             for p in sorted((ROOT / "data" / "sample_notes").glob("*.txt"))}
    if args.notes:
        missing = [n for n in args.notes if n not in notes]
        if missing:
            sys.exit(f"unknown note(s): {missing}. Available: {sorted(notes)}")
        return {n: notes[n] for n in args.notes}
    if config.ENGINE == "mock":
        print("ENGINE=mock: using note_01.txt only (the mock always answers with note_01's data). "
              "These numbers only test the script.")
        return {"note_01.txt": notes["note_01.txt"]}
    return notes


async def main_async(args) -> None:
    from app import config
    notes = pick_notes(args)
    await one_run(next(iter(notes.values())), 0)             # warm-up (model load, caches): not recorded
    rows = []
    for name, note in notes.items():
        try:
            runs = [await one_run(note, args.think) for _ in range(args.repeats)]
        except RuntimeError as e:                            # e.g. validation failed: report it, keep going
            print(f"{name}: SKIPPED ({str(e)[:120]})")
            continue
        row = {"note": name, "engine": config.ENGINE, "repeats": args.repeats, "think_s": args.think}
        for k in ("first_field_s", "whole_answer_s", "review_wait_s", "reviews", "total_s"):
            row[k] = _mean(r[k] for r in runs)
        rows.append(row)
        print(f"{name}: first field {row['first_field_s']}s vs whole answer {row['whole_answer_s']}s | "
              f"{row['reviews']} reviews, waited {row['review_wait_s']}s | total {row['total_s']}s")
    if not rows:
        sys.exit("no note could be measured")
    out = ROOT / "benchmarks" / "results" / "stream_latency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--think", type=float, default=0.0, help="seconds the simulated clinician takes per review")
    ap.add_argument("--notes", nargs="*", help="note file names to measure, e.g. note_01.txt (default: all; mock: note_01 only)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
