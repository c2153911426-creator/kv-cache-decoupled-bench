"""Step 2: Decoupled K vs. V Fake Quantization sensitivity benchmark.

Evaluates WikiText-2 Perplexity under asymmetric K/V bit-width combinations
(e.g., FP16, K8/V16, K16/V8, K4/V16, K16/V4, K4/V4, K3/V16, K16/V3, K2/V16, K16/V2)
and also logs layer-wise K vs. V distribution / outlier statistics to explain *why*
Keys and Values exhibit different quantization sensitivity.

Usage:
    python -m src.decoupled_quant_bench --model Qwen/Qwen2.5-1.5B
    python -m src.decoupled_quant_bench --model Qwen/Qwen2.5-1.5B --granularity per_channel
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm

from src.baseline_bench import load_model
from src.quantization import DecoupledQuantCache, effective_kv_compression_ratio


# Default decoupled bit-width sweep: (label, k_bits, v_bits)
DEFAULT_CONFIGS: list[tuple[str, int, int]] = [
    ("FP16 (Baseline)", 16, 16),
    ("K8 / V16", 8, 16),
    ("K16 / V8", 16, 8),
    ("K8 / V8", 8, 8),
    ("K4 / V16", 4, 16),
    ("K16 / V4", 16, 4),
    ("K4 / V4", 4, 4),
    ("K4 / V2", 4, 2),
    ("K2 / V4", 2, 4),
    ("K3 / V16", 3, 16),
    ("K16 / V3", 16, 3),
    ("K2 / V16", 2, 16),
    ("K16 / V2", 16, 2),
]


def load_wikitext2_tokens(tokenizer: Any, max_tokens: int) -> torch.Tensor:
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(line for line in dataset["text"] if line.strip())
    encodings = tokenizer(text, return_tensors="pt").input_ids
    return encodings[:, : min(encodings.size(1), max_tokens)]


@torch.inference_mode()
def evaluate_ppl_with_quant_cache(
    model: Any,
    encodings: torch.Tensor,
    device: str,
    k_bits: int,
    v_bits: int,
    group_size: int = 64,
    granularity: str = "per_token",
    window_size: int = 1024,
    stride: int = 512,
) -> float:
    """Sliding-window WikiText-2 PPL using DecoupledQuantCache."""
    seq_len = encodings.size(1)
    nll_sum = 0.0
    token_count = 0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + window_size, seq_len)
        trg_len = end_loc - prev_end_loc
        if trg_len <= 0:
            break

        input_ids = encodings[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        cache = DecoupledQuantCache(
            k_bits=k_bits,
            v_bits=v_bits,
            group_size=group_size,
            granularity=granularity,
        )
        outputs = model(
            input_ids=input_ids,
            labels=target_ids,
            past_key_values=cache,
            use_cache=True,
        )

        valid_targets = trg_len - 1 if begin_loc == 0 else trg_len
        if valid_targets > 0:
            nll_sum += outputs.loss.item() * valid_targets
            token_count += valid_targets

        del cache, outputs, input_ids, target_ids
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return math.exp(nll_sum / token_count)


@torch.inference_mode()
def collect_kv_outlier_stats(
    model: Any,
    encodings: torch.Tensor,
    device: str,
    sample_len: int = 1024,
) -> pd.DataFrame:
    """Inspect layer-wise Key vs. Value magnitude & outlier statistics."""
    input_ids = encodings[:, : min(sample_len, encodings.size(1))].to(device)
    outputs = model(input_ids=input_ids, use_cache=True)
    past_kv = outputs.past_key_values

    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    if hasattr(past_kv, "layers"):
        for layer in past_kv.layers:
            pairs.append((layer.keys, layer.values))
    elif hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        pairs = list(zip(past_kv.key_cache, past_kv.value_cache))
    else:
        pairs = list(past_kv)

    rows = []
    for layer_idx, (k, v) in enumerate(pairs):
        k_abs = k.float().abs()
        v_abs = v.float().abs()

        k_med = k_abs.median().item()
        v_med = v_abs.median().item()
        k_max = k_abs.max().item()
        v_max = v_abs.max().item()

        rows.append(
            {
                "layer": layer_idx,
                "k_std": round(k.float().std().item(), 4),
                "v_std": round(v.float().std().item(), 4),
                "k_max_abs": round(k_max, 4),
                "v_max_abs": round(v_max, 4),
                "k_outlier_ratio": round(k_max / max(k_med, 1e-8), 2),
                "v_outlier_ratio": round(v_max / max(v_med, 1e-8), 2),
            }
        )

    del past_kv, outputs, input_ids
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Decoupled K/V fake quantization benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument(
        "--granularity",
        type=str,
        default="per_token",
        choices=["per_token", "per_channel"],
    )
    parser.add_argument("--window-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Device: {device} | Model: {args.model}")
    print(
        f"Quantization: granularity={args.granularity}, group_size={args.group_size} | "
        f"Eval: window={args.window_size}, stride={args.stride}, max_tokens={args.max_tokens}"
    )

    tokenizer, model = load_model(args.model, dtype=dtype, device=device)
    print("Loading WikiText-2 test split ...")
    encodings = load_wikitext2_tokens(tokenizer, max_tokens=args.max_tokens)
    print(f"Loaded {encodings.size(1)} evaluation tokens.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Layer-wise K vs. V outlier stats
    print("\nCollecting layer-wise K vs. V outlier statistics ...")
    stats_df = collect_kv_outlier_stats(model, encodings, device=device, sample_len=args.window_size)
    stats_path = out_dir / "kv_stats.csv"
    stats_df.to_csv(stats_path, index=False)
    print(
        f"Mean outlier ratio (max / median |x|) across {len(stats_df)} layers -> "
        f"Key: {stats_df['k_outlier_ratio'].mean():.1f}x | "
        f"Value: {stats_df['v_outlier_ratio'].mean():.1f}x"
    )
    print(f"Saved: {stats_path}")

    # 2. Decoupled K/V quantization sweep
    rows = []
    baseline_ppl: float | None = None
    for label, k_bits, v_bits in tqdm(DEFAULT_CONFIGS, desc="Decoupled K/V sweep"):
        ppl = evaluate_ppl_with_quant_cache(
            model=model,
            encodings=encodings,
            device=device,
            k_bits=k_bits,
            v_bits=v_bits,
            group_size=args.group_size,
            granularity=args.granularity,
            window_size=args.window_size,
            stride=args.stride,
        )
        if baseline_ppl is None:
            baseline_ppl = ppl

        rows.append(
            {
                "config": label,
                "k_bits": k_bits,
                "v_bits": v_bits,
                "granularity": args.granularity,
                "group_size": args.group_size,
                "compression_ratio": round(effective_kv_compression_ratio(k_bits, v_bits), 2),
                "ppl": round(ppl, 4),
                "delta_ppl": round(ppl - baseline_ppl, 4),
            }
        )
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out_csv = out_dir / f"decoupled_quant_{args.granularity}.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== Decoupled K vs. V Quantization Results ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
