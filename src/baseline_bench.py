"""Step 1: Full-precision (FP16) KV Cache baseline benchmark.

Measures:
1. Analytical vs. actual KV cache memory across sequence lengths.
2. Prefill latency (ms) and autoregressive decode throughput (tokens/s).
3. Optional comparison against decoding WITHOUT KV cache (use_cache=False).
4. WikiText-2 perplexity using a standard sliding-window evaluation.

Usage:
    python -m src.baseline_bench --model Qwen/Qwen2.5-1.5B
    python -m src.baseline_bench --model Qwen/Qwen2.5-1.5B --skip-ppl   # fast sanity run
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_id: str, dtype: torch.dtype, device: str) -> tuple[Any, Any]:
    """Load tokenizer and causal LM across transformers 4.x / 5.x APIs."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

    model.to(device)
    model.eval()
    return tokenizer, model


def get_kv_config(model: Any) -> tuple[int, int, int]:
    """Return (num_layers, num_kv_heads, head_dim) from model config."""
    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    num_q_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_q_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // num_q_heads))
    return num_layers, num_kv_heads, head_dim


def analytical_kv_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> int:
    """Compute exact KV cache size: 2 (K & V) * L_layers * H_kv * d_head * B * T * sizeof(dtype)."""
    return 2 * num_layers * num_kv_heads * head_dim * batch_size * seq_len * bytes_per_elem


def measure_past_kv_bytes(past_key_values: Any) -> int:
    """Compute actual byte size of past_key_values (supports DynamicCache & legacy tuples)."""
    if past_key_values is None:
        return 0

    total = 0
    if hasattr(past_key_values, "layers"):
        # transformers >= 4.54 DynamicCache
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None:
                total += layer.keys.numel() * layer.keys.element_size()
            if getattr(layer, "values", None) is not None:
                total += layer.values.numel() * layer.values.element_size()
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        # earlier DynamicCache
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            total += k.numel() * k.element_size()
            total += v.numel() * v.element_size()
    else:
        # legacy tuple of (key, value) tensors
        for k, v in past_key_values:
            total += k.numel() * k.element_size()
            total += v.numel() * v.element_size()
    return total


def sync_and_clear(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


@torch.inference_mode()
def benchmark_seq_len(
    model: Any,
    seq_len: int,
    decode_tokens: int,
    device: str,
    bytes_per_elem: int,
    measure_no_cache: bool = False,
) -> dict[str, Any]:
    """Measure prefill latency, KV cache VRAM, and decode throughput for one sequence length."""
    num_layers, num_kv_heads, head_dim = get_kv_config(model)
    vocab_size = int(model.config.vocab_size)
    input_ids = torch.randint(0, vocab_size, (1, seq_len), device=device)

    # Warmup (excluded from timing)
    _ = model(input_ids=input_ids[:, : min(64, seq_len)], use_cache=True)
    sync_and_clear(device)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        base_mem_bytes = torch.cuda.memory_allocated()
    else:
        base_mem_bytes = 0

    # --- Prefill (process entire prompt once and build KV cache) ---
    t0 = time.perf_counter()
    outputs = model(input_ids=input_ids, use_cache=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    past_kv = outputs.past_key_values
    kv_bytes_actual = measure_past_kv_bytes(past_kv)
    kv_bytes_theory = analytical_kv_bytes(
        num_layers, num_kv_heads, head_dim, seq_len, batch_size=1, bytes_per_elem=bytes_per_elem
    )

    # --- Decode WITH KV cache ---
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    t1 = time.perf_counter()
    for _ in range(decode_tokens):
        outputs = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
        past_kv = outputs.past_key_values
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    decode_tps_cached = decode_tokens / decode_s
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device.startswith("cuda") else float("nan")
    )
    mem_overhead_mb = (
        (torch.cuda.max_memory_allocated() - base_mem_bytes) / (1024**2)
        if device.startswith("cuda")
        else float("nan")
    )

    del past_kv, outputs
    sync_and_clear(device)

    # --- Optional decode WITHOUT KV cache (shows why caching matters) ---
    decode_tps_nocache = float("nan")
    if measure_no_cache:
        full_ids = input_ids.clone()
        t2 = time.perf_counter()
        for _ in range(decode_tokens):
            out = model(input_ids=full_ids, use_cache=False)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            full_ids = torch.cat([full_ids, nxt], dim=1)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        decode_tps_nocache = decode_tokens / (time.perf_counter() - t2)
        del full_ids, out
        sync_and_clear(device)

    return {
        "seq_len": seq_len,
        "decode_tokens": decode_tokens,
        "prefill_ms": round(prefill_ms, 2),
        "decode_tps_cached": round(decode_tps_cached, 2),
        "decode_tps_nocache": round(decode_tps_nocache, 2) if not math.isnan(decode_tps_nocache) else None,
        "speedup_vs_nocache": (
            round(decode_tps_cached / decode_tps_nocache, 2)
            if not math.isnan(decode_tps_nocache) and decode_tps_nocache > 0
            else None
        ),
        "kv_cache_theory_mb": round(kv_bytes_theory / (1024**2), 2),
        "kv_cache_actual_mb": round(kv_bytes_actual / (1024**2), 2),
        "peak_vram_mb": round(peak_mem_mb, 2),
        "peak_delta_mb": round(mem_overhead_mb, 2),
    }


@torch.inference_mode()
def evaluate_wikitext2_ppl(
    model: Any,
    tokenizer: Any,
    device: str,
    window_size: int = 1024,
    stride: int = 512,
    max_eval_tokens: int = 8192,
) -> float:
    """Compute sliding-window perplexity on WikiText-2 (test split)."""
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(line for line in dataset["text"] if line.strip())
    encodings = tokenizer(text, return_tensors="pt").input_ids
    seq_len = min(encodings.size(1), max_eval_tokens)
    encodings = encodings[:, :seq_len]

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
        target_ids[:, :-trg_len] = -100  # only score non-overlapping target tokens

        outputs = model(input_ids=input_ids, labels=target_ids, use_cache=False)
        # transformers averages loss over shifted targets; trg_len tokens (minus 1 if begin_loc==0)
        valid_targets = trg_len - 1 if begin_loc == 0 else trg_len
        if valid_targets > 0:
            nll_sum += outputs.loss.item() * valid_targets
            token_count += valid_targets

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return math.exp(nll_sum / token_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="FP16 KV Cache baseline benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--no-cache-seq-len", type=int, default=512,
                        help="Run use_cache=False comparison at this seq_len (set -1 to disable)")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--ppl-window", type=int, default=1024)
    parser.add_argument("--ppl-stride", type=int, default=512)
    parser.add_argument("--ppl-max-tokens", type=int, default=8192)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    bytes_per_elem = 2 if dtype == torch.float16 else 4

    print(f"Device: {device} | dtype: {dtype}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / (1024**2):.0f} MiB)")

    print(f"Loading model: {args.model} ...")
    tokenizer, model = load_model(args.model, dtype=dtype, device=device)
    num_layers, num_kv_heads, head_dim = get_kv_config(model)
    print(
        f"Model KV config: layers={num_layers}, kv_heads={num_kv_heads}, "
        f"head_dim={head_dim}, vocab={model.config.vocab_size}"
    )

    rows = []
    for seq_len in args.seq_lens:
        print(f"\nBenchmarking seq_len={seq_len}, decode_tokens={args.decode_tokens} ...")
        row = benchmark_seq_len(
            model=model,
            seq_len=seq_len,
            decode_tokens=args.decode_tokens,
            device=device,
            bytes_per_elem=bytes_per_elem,
            measure_no_cache=(seq_len == args.no_cache_seq_len),
        )
        rows.append(row)
        print(
            f"  prefill={row['prefill_ms']} ms | "
            f"decode(cached)={row['decode_tps_cached']} tok/s | "
            f"KV theory/actual={row['kv_cache_theory_mb']}/{row['kv_cache_actual_mb']} MB | "
            f"peak VRAM={row['peak_vram_mb']} MB"
        )
        if row["decode_tps_nocache"] is not None:
            print(
                f"  decode(NO cache)={row['decode_tps_nocache']} tok/s "
                f"-> KV cache speedup: {row['speedup_vs_nocache']}x"
            )

    df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "baseline_results.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== Baseline Latency & Memory Summary ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {csv_path}")

    if not args.skip_ppl:
        print(
            f"\nEvaluating WikiText-2 Perplexity "
            f"(window={args.ppl_window}, stride={args.ppl_stride}, max_tokens={args.ppl_max_tokens}) ..."
        )
        ppl = evaluate_wikitext2_ppl(
            model=model,
            tokenizer=tokenizer,
            device=device,
            window_size=args.ppl_window,
            stride=args.ppl_stride,
            max_eval_tokens=args.ppl_max_tokens,
        )
        ppl_path = out_dir / "baseline_ppl.txt"
        ppl_path.write_text(
            f"model={args.model}\nwindow={args.ppl_window}\nstride={args.ppl_stride}\n"
            f"max_tokens={args.ppl_max_tokens}\nppl={ppl:.4f}\n",
            encoding="utf-8",
        )
        print(f"WikiText-2 Perplexity (FP16 baseline): {ppl:.4f}")
        print(f"Saved: {ppl_path}")


if __name__ == "__main__":
    main()
