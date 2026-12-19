"""Compare FP16 vs 4-bit. Owner: Yomna (accuracy part: Sohaila).

Two steps. A GPU can hold only ONE variant at a time, so you run the benchmark once per variant
(a fresh process each time, so the memory numbers are clean), then build the report.

  # 1) once per variant (change MODEL_NAME / QUANTIZATION through the flags)
  python benchmarks/run_benchmark.py --engine vllm --label fp16 --model Qwen/Qwen2.5-3B-Instruct     --quantization none
  python benchmarks/run_benchmark.py --engine vllm --label awq4 --model Qwen/Qwen2.5-3B-Instruct-AWQ --quantization awq
  # optional ablation: same 4-bit model with prefix caching OFF
  python benchmarks/run_benchmark.py --engine vllm --label awq4_nocache --model Qwen/Qwen2.5-3B-Instruct-AWQ --quantization awq --no-prefix-cache

  # 2) chart + table for the slides (reads every benchmarks/results/bench_*.csv)
  python benchmarks/run_benchmark.py --report

Smoke test without a GPU:  python benchmarks/run_benchmark.py --engine mock --label mock --batch-sizes 1,4
"""
import argparse
import asyncio
import csv
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # so `python benchmarks/run_benchmark.py` can import `app`
RESULTS = ROOT / "benchmarks" / "results"

FIELDS = ["label", "engine", "model", "quantization", "prefix_cache", "batch_size", "repeat", "notes",
          "wall_s", "notes_per_min", "out_tokens", "tokens_per_s", "ttft_mean_s", "ttft_p50_s",
          "valid_rate", "peak_gpu_mb", "load_s"]


# ------------------------------------------------------------------ measuring
class GpuMemorySampler:
    """Polls nvidia-smi in a thread and keeps the maximum 'memory used' (MiB) of GPU 0.

    It sees ALL processes on the GPU, which is what we want: vLLM's engine core runs in a separate
    process, so torch.cuda.max_memory_allocated() in this process would show ~0.
    CAUTION: vLLM reserves gpu_memory_utilization (default 90%) of the GPU up front for the KV cache, so
    this number is close for FP16 and 4-bit. The honest memory comparison is the WEIGHTS size
    (model_sizes.csv) and how many tokens of KV cache fit (vLLM prints it at startup).
    """
    def __init__(self, every_s: float = 0.2):
        self.every_s, self.peak, self._stop, self._t = every_s, None, threading.Event(), None

    @staticmethod
    def _read():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
            return float(out[0]) if out else None
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            v = self._read()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            time.sleep(self.every_s)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=2)


def load_notes(folder: str) -> list[str]:
    paths = sorted(Path(folder).glob("*.txt"))
    if not paths:
        raise SystemExit(f"No .txt notes in {folder}")
    return [p.read_text() for p in paths]


_counter = 0


def make_workload(notes: list[str], n: int) -> list[str]:
    """n notes. We have only a few real (synthetic) notes, so each copy gets a UNIQUE encounter id.
    Otherwise identical prompts would be answered from the prefix cache and flatter the numbers.
    The shared instructions stay identical (that part SHOULD hit the prefix cache)."""
    global _counter
    out = []
    for i in range(n):
        _counter += 1
        out.append(f"Encounter ID: ENC-{_counter:06d}\n{notes[i % len(notes)]}")
    return out


def _valid(raw: str) -> bool:
    from app.schema.fhir_models import ExtractionResult
    try:
        ExtractionResult.model_validate_json(raw)
        return True
    except Exception:
        return False


async def run_once(engine, notes, batch_size, schema, build_prompt):
    texts = make_workload(notes, batch_size)
    prompts = [build_prompt(t) for t in texts]
    with GpuMemorySampler() as mem:
        t0 = time.perf_counter()
        res = await engine.generate_batch_detailed(prompts, schema)
        wall = time.perf_counter() - t0
    toks = [r.n_tokens for r in res if r.n_tokens]
    ttfts = [r.ttft_s for r in res if r.ttft_s is not None]
    return {
        "notes": batch_size, "wall_s": round(wall, 3), "notes_per_min": round(batch_size / wall * 60, 1),
        "out_tokens": sum(toks) if toks else "",
        "tokens_per_s": round(sum(toks) / wall, 1) if toks else "",
        "ttft_mean_s": round(statistics.mean(ttfts), 3) if ttfts else "",
        "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else "",
        "valid_rate": round(sum(_valid(r.text) for r in res) / len(res), 3),
        "peak_gpu_mb": mem.peak if mem.peak is not None else "",
    }


async def run_benchmark(args) -> Path:
    # Settings must be in the environment BEFORE app.config is imported (it reads .env at import).
    os.environ["ENGINE"] = args.engine
    if args.model is not None:
        os.environ["MODEL_NAME"] = args.model
    if args.quantization is not None:
        os.environ["QUANTIZATION"] = args.quantization
    if args.no_prefix_cache:
        os.environ["ENABLE_PREFIX_CACHING"] = "0"

    from app import config
    from app.schema.fhir_models import extraction_json_schema
    from app.schema.prompts import build_prompt
    from app.serving import get_engine

    notes, schema = load_notes(args.notes), extraction_json_schema()
    t0 = time.perf_counter()
    engine = get_engine(args.engine)
    load_s = round(time.perf_counter() - t0, 1)
    print(f"[{args.label}] engine={args.engine} model={config.MODEL_NAME or 'mock'} loaded in {load_s}s")

    await run_once(engine, notes, 2, schema, build_prompt)          # warm-up: not recorded (CUDA graphs, caches)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"bench_{args.label}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for b in [int(x) for x in args.batch_sizes.split(",")]:
            for rep in range(1, args.repeats + 1):
                row = await run_once(engine, notes, b, schema, build_prompt)
                row.update(label=args.label, engine=args.engine, model=config.MODEL_NAME or "mock",
                           quantization=config.QUANTIZATION if args.engine != "mock" else "",
                           prefix_cache=0 if args.no_prefix_cache else 1, batch_size=b, repeat=rep, load_s=load_s)
                w.writerow(row)
                f.flush()
                print(f"  batch={b:<3} rep={rep}  {row['notes_per_min']:>8} notes/min  "
                      f"{row['tokens_per_s'] or '-':>7} tok/s  ttft={row['ttft_mean_s'] or '-'}s  "
                      f"valid={row['valid_rate']}  peak={row['peak_gpu_mb'] or '-'} MiB")
    print(f"saved {out}")
    return out


# ------------------------------------------------------------------ report (chart + table)
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def _fmt(v, nd=1, unit=""):
    return "n/a" if v is None else f"{v:.{nd}f}{unit}"


def load_results() -> dict[str, dict[int, dict]]:
    """{label: {batch_size: averaged metrics}} from every bench_*.csv."""
    data: dict[str, dict[int, dict]] = {}
    for path in sorted(RESULTS.glob("bench_*.csv")):
        rows = list(csv.DictReader(open(path)))
        for r in rows:
            d = data.setdefault(r["label"], {}).setdefault(int(r["batch_size"]), {"_rows": []})
            d["_rows"].append(r)
    for label, per_b in data.items():
        for b, d in per_b.items():
            rows = d.pop("_rows")
            for k in ("notes_per_min", "tokens_per_s", "ttft_mean_s", "valid_rate", "peak_gpu_mb", "load_s"):
                d[k] = _mean([_num(r[k]) for r in rows])
            d["model"], d["quantization"], d["prefix_cache"] = rows[0]["model"], rows[0]["quantization"], rows[0]["prefix_cache"]
    return data


def load_side_tables():
    sizes, acc = {}, {}
    p = RESULTS / "model_sizes.csv"
    if p.exists():
        sizes = {r["repo"]: _num(r["weights_gb"]) for r in csv.DictReader(open(p))}
    p = RESULTS / "accuracy.csv"          # Sohaila: columns label,precision,recall,f1,schema_valid_rate
    if p.exists():
        acc = {r["label"]: r for r in csv.DictReader(open(p))}
    return sizes, acc


def build_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_results()
    if not data:
        raise SystemExit("No benchmarks/results/bench_*.csv yet. Run the benchmark first.")
    sizes, acc = load_side_tables()
    labels = list(data)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for lab in labels:
        bs = sorted(data[lab])
        axes[0].plot(bs, [data[lab][b]["notes_per_min"] for b in bs], marker="o", label=lab)
        ttft = [data[lab][b]["ttft_mean_s"] for b in bs]
        if all(t is not None for t in ttft):
            axes[1].plot(bs, ttft, marker="o", label=lab)
    axes[0].set(title="Throughput (higher is better)", xlabel="batch size (notes sent at once)", ylabel="notes per minute")
    axes[1].set(title="Time to first token (lower is better)", xlabel="batch size", ylabel="seconds")
    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.grid(alpha=.3)
        ax.legend()
    top = {lab: data[lab][max(data[lab])] for lab in labels}
    mem = [top[lab]["peak_gpu_mb"] for lab in labels]
    axes[2].bar(labels, [(m or 0) / 1024 for m in mem], color="#6a8caf")
    axes[2].set(title="Peak GPU memory incl. KV cache (GB)", ylabel="GB")
    for i, m in enumerate(mem):
        axes[2].text(i, (m or 0) / 1024, "n/a" if m is None else f"{m/1024:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    chart = RESULTS / "summary_chart.png"
    fig.savefig(chart, dpi=160)

    head = ["Variant", "Weights (GB)", f"Notes/min", "Tokens/s", "TTFT (s)", "Peak GPU (GB)", "Valid JSON", "Field F1"]
    rows = []
    for lab in labels:
        d = top[lab]
        a = acc.get(lab)
        rows.append([lab, _fmt(sizes.get(d["model"]), 1), _fmt(d["notes_per_min"], 0), _fmt(d["tokens_per_s"], 0),
                     _fmt(d["ttft_mean_s"], 2), _fmt(None if d["peak_gpu_mb"] is None else d["peak_gpu_mb"] / 1024, 1),
                     _fmt(None if d["valid_rate"] is None else d["valid_rate"] * 100, 0, "%"),
                     a["f1"] if a else "pending (Sohaila)"])
    with open(RESULTS / "summary_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    (RESULTS / "summary_table.md").write_text(
        f"Largest batch size per variant (batch={max(max(data[l]) for l in labels)}).\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nsaved {chart}\nsaved {RESULTS/'summary_table.md'} and summary_table.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description="FP16 vs 4-bit serving benchmark")
    ap.add_argument("--engine", default="mock", help="mock | vllm | llamacpp")
    ap.add_argument("--notes", default="data/sample_notes")
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--label", default=None, help="name of this variant in the CSV/chart, e.g. fp16 or awq4")
    ap.add_argument("--model", default=None, help="overrides MODEL_NAME")
    ap.add_argument("--quantization", default=None, help="awq | none (overrides QUANTIZATION)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-prefix-cache", action="store_true", help="ablation: switch prefix caching off")
    ap.add_argument("--report", action="store_true", help="build chart + table from existing CSVs and exit")
    args = ap.parse_args(argv)
    if args.report:
        return build_report()
    args.label = args.label or args.engine
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
