"""Compare FP16 vs 4-bit. Owner: Yomna (accuracy part: Sohaila).

Run: python benchmarks/run_benchmark.py --engine vllm --notes data/sample_notes
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="mock")
    ap.add_argument("--notes", default="data/sample_notes")
    ap.add_argument("--batch-sizes", default="1,8,32")
    args = ap.parse_args()

    # TODO[Yomna]: load notes, run generate_batch for each batch size
    # TODO[Yomna]: measure notes/minute, tokens/second, time-to-first-token, peak GPU memory
    # TODO[Yomna]: save results as CSV in benchmarks/results/ and make one chart for the slides
    # TODO[Sohaila]: field-level accuracy vs data/gold/ (precision/recall) and schema-validity rate
    # TODO[ALL]: one summary table: FP16 vs 4-bit -> speed, memory, accuracy
    raise NotImplementedError(args)


if __name__ == "__main__":
    main()
