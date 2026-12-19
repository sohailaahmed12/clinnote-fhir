"""Quantization helpers. Owner: Yomna.

Recommended path (decided with the T4 in mind): do NOT quantize the 7B model ourselves on Colab.
Download the official 4-bit AWQ checkpoint and MEASURE it. Quantizing a model needs more memory/time
than a free T4 gives, and the official checkpoint is the same technique (AWQ).

Commands (run from the repo root):
  python -m app.serving.quantize sizes                      # file sizes from the Hugging Face Hub, no download
  python -m app.serving.quantize sizes --repos A B          # your own list of repos
  python -m app.serving.quantize quantize-awq SRC OUT       # OPTIONAL: quantize a SMALL model yourself (untested)
"""
import argparse
import csv
from pathlib import Path

# Model plan. Same family so the comparison is fair (Qwen2.5-Instruct has no "thinking mode" to disable).
DEFAULT_REPOS = {
    "3B FP16 (baseline, fits a T4)": "Qwen/Qwen2.5-3B-Instruct",
    "3B AWQ 4-bit": "Qwen/Qwen2.5-3B-Instruct-AWQ",
    "7B FP16 (does NOT fit a T4)": "Qwen/Qwen2.5-7B-Instruct",
    "7B AWQ 4-bit (headline model)": "Qwen/Qwen2.5-7B-Instruct-AWQ",
}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf")


def repo_size_gb(repo_id: str) -> float:
    """Total size of the weight files of a Hub repo, in GB (10^9 bytes). Needs internet, not a GPU."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo_id, files_metadata=True)
    return sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(WEIGHT_SUFFIXES)) / 1e9


def disk_size_gb(path: str | Path) -> float:
    """Same, for a local folder (e.g. the downloaded or self-quantized model)."""
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.suffix in WEIGHT_SUFFIXES) / 1e9


def write_sizes_csv(repos: dict[str, str], out: str = "benchmarks/results/model_sizes.csv") -> list[dict]:
    rows = [{"variant": name, "repo": repo, "weights_gb": round(repo_size_gb(repo), 2)} for name, repo in repos.items()]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "repo", "weights_gb"])
        w.writeheader()
        w.writerows(rows)
    return rows


def quantize_awq(src: str, out_dir: str, group_size: int = 128) -> None:
    """OPTIONAL and UNTESTED here: quantize a small model to 4-bit AWQ with AutoAWQ (pip install autoawq).

    AutoAWQ's maintenance status changes; if it fails to install, say so in the report and use the
    official checkpoints instead. Use a small model (<=1.5B) on a free T4.
    """
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoAWQForCausalLM.from_pretrained(src)
    model.quantize(tok, quant_config={"zero_point": True, "q_group_size": group_size, "w_bit": 4, "version": "GEMM"})
    model.save_quantized(out_dir)
    tok.save_pretrained(out_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sizes")
    s.add_argument("--repos", nargs="*")
    q = sub.add_parser("quantize-awq")
    q.add_argument("src")
    q.add_argument("out")
    args = ap.parse_args(argv)
    if args.cmd == "sizes":
        repos = {r: r for r in args.repos} if args.repos else DEFAULT_REPOS
        for r in write_sizes_csv(repos):
            print(f"{r['variant']:<34} {r['weights_gb']:>6.2f} GB   {r['repo']}")
    else:
        quantize_awq(args.src, args.out)


if __name__ == "__main__":
    main()
