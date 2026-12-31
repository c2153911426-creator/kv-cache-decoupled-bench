"""Step 3: Hybrid Axis-Decoupled Quantization + Eviction vs. Quantization NIAH Benchmark.

Part 1 — Hybrid Axis-Decoupled PPL (WikiText-2):
    Tests K (per-channel) + V (per-token) vs. uniform quantization at 4-bit / 3-bit / 2-bit.

Part 2 — Needle-in-a-Haystack (NIAH) Long-Context Recall:
    Places a random 6-digit passkey at 5 depths (10%, 30%, 50%, 70%, 90%) inside a
    ~2048-token haystack, compresses the prefilled KV cache, and evaluates exact recall:
      - FP16 Baseline (1x)
      - Hybrid Decoupled K4 (per-ch) / V4 (per-tok) (4x)
      - Hybrid Decoupled K4 (per-ch) / V2 (per-tok) (5.33x)
      - Attention Sink (4) + Sliding Window 50% (2x)
      - Attention Sink (4) + Sliding Window 25% (4x)

Usage:
    python -m src.eviction_niah_bench --model Qwen/Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
import gc
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from src.baseline_bench import load_model
from src.decoupled_quant_bench import load_wikitext2_tokens
from src.quantization import (
    DecoupledQuantCache,
    effective_kv_compression_ratio,
    fake_quantize_asymmetric,
)


FILLER_SENTENCES = [
    "The coastal observatory recorded steady barometric readings throughout the autumn season.",
    "Municipal archives preserved detailed engineering blueprints from the early twentieth century.",
    "Botanical researchers cataloged alpine mosses growing along shaded granite ridges.",
    "Maritime logistics depended on predictable tidal schedules and clear harbor signals.",
    "Regional libraries digitized thousands of historical maps for public academic access.",
    "Geological surveys noted subtle mineral variations across neighboring river basins.",
    "Acoustic engineers tested reverberation times inside newly renovated concert halls.",
    "Astronomical clubs organized weekend workshops on telescope alignment and star charts.",
]


def _iter_cache_layers(past_kv: Any) -> list[tuple[Any, str]]:
    """Return mutable layer references supporting transformers 4.x and 5.x DynamicCache."""
    if hasattr(past_kv, "layers"):
        return [(layer, "layer_obj") for layer in past_kv.layers]
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        return [(i, "list_idx") for i in range(len(past_kv.key_cache))]
    raise TypeError(f"Unsupported cache object type: {type(past_kv)}")


def compress_kv_cache_inplace(
    past_kv: Any,
    method: str,
    group_size: int = 64,
    num_sinks: int = 4,
    keep_ratio: float = 0.5,
) -> None:
    """Apply post-prefill compression (quantization or sink+window eviction) in-place."""
    if method == "fp16":
        return

    layers = _iter_cache_layers(past_kv)
    for ref, mode in layers:
        if mode == "layer_obj":
            k, v = ref.keys, ref.values
        else:
            k, v = past_kv.key_cache[ref], past_kv.value_cache[ref]

        if method == "hybrid_k4_v4":
            k_new = fake_quantize_asymmetric(k, bits=4, group_size=group_size, granularity="per_channel")
            v_new = fake_quantize_asymmetric(v, bits=4, group_size=group_size, granularity="per_token")
        elif method == "hybrid_k4_v2":
            k_new = fake_quantize_asymmetric(k, bits=4, group_size=group_size, granularity="per_channel")
            v_new = fake_quantize_asymmetric(v, bits=2, group_size=group_size, granularity="per_token")
        elif method == "per_tok_k4_v4":
            k_new = fake_quantize_asymmetric(k, bits=4, group_size=group_size, granularity="per_token")
            v_new = fake_quantize_asymmetric(v, bits=4, group_size=group_size, granularity="per_token")
        elif method == "sink_window":
            seq_len = k.shape[-2]
            budget = max(num_sinks + 16, int(seq_len * keep_ratio))
            if seq_len > budget:
                recent = budget - num_sinks
                k_new = torch.cat([k[:, :, :num_sinks, :], k[:, :, -recent:, :]], dim=-2).contiguous()
                v_new = torch.cat([v[:, :, :num_sinks, :], v[:, :, -recent:, :]], dim=-2).contiguous()
            else:
                k_new, v_new = k, v
        else:
            raise ValueError(f"Unknown compression method: {method}")

        if mode == "layer_obj":
            ref.keys = k_new
            ref.values = v_new
        else:
            past_kv.key_cache[ref] = k_new
            past_kv.value_cache[ref] = v_new


def build_niah_prompt(
    tokenizer: Any,
    target_tokens: int,
    depth_ratio: float,
    passkey: str,
    rng: random.Random,
) -> tuple[str, str]:
    """Build (context_text, question_suffix) with passkey inserted at depth_ratio."""
    needle = f"Important record: the secret passkey is {passkey}. Remember this passkey."
    # Estimate ~16 tokens per filler sentence
    num_sentences = max(20, target_tokens // 15)
    sentences = [rng.choice(FILLER_SENTENCES) for _ in range(num_sentences)]
    insert_idx = max(1, min(len(sentences) - 1, int(len(sentences) * depth_ratio)))
    sentences.insert(insert_idx, needle)

    context = " ".join(sentences)
    # Trim or pad context roughly to target_tokens while preserving the needle
    ids = tokenizer.encode(context, add_special_tokens=False)
    if len(ids) > target_tokens:
        # Keep window centered around target length from the start if needle is inside
        needle_pos_char = context.find(passkey)
        frac = needle_pos_char / max(1, len(context))
        if frac < 0.95:
            # Trim proportionally from both ends only if needed; simplest is adjusting num_sentences
            scale = target_tokens / len(ids)
            num_sentences = max(10, int(num_sentences * scale))
            sentences = [rng.choice(FILLER_SENTENCES) for _ in range(num_sentences)]
            insert_idx = max(1, min(len(sentences) - 1, int(len(sentences) * depth_ratio)))
            sentences.insert(insert_idx, needle)
            context = " ".join(sentences)

    question = (
        "\n\nQuestion: What is the 6-digit secret passkey mentioned in the text above?\n"
        "Answer: The 6-digit secret passkey is "
    )
    return context, question


@torch.inference_mode()
def run_single_niah(
    model: Any,
    tokenizer: Any,
    device: str,
    context: str,
    question: str,
    passkey: str,
    method: str,
    keep_ratio: float = 0.5,
    max_new_tokens: int = 12,
) -> tuple[bool, str]:
    """Prefill context -> compress KV cache -> feed question & decode greedily."""
    ctx_ids = tokenizer(context, return_tensors="pt").input_ids.to(device)
    q_ids = tokenizer(question, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    orig_ctx_len = ctx_ids.shape[1]
    outputs = model(input_ids=ctx_ids, use_cache=True)
    past_kv = outputs.past_key_values

    compress_kv_cache_inplace(past_kv, method=method, keep_ratio=keep_ratio)

    # Feed question tokens one-by-one with explicit original RoPE positions
    cur_pos = orig_ctx_len
    last_logits = outputs.logits[:, -1, :]
    for i in range(q_ids.shape[1]):
        tok = q_ids[:, i : i + 1]
        pos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        out = model(input_ids=tok, past_key_values=past_kv, position_ids=pos, use_cache=True)
        past_kv = out.past_key_values
        last_logits = out.logits[:, -1, :]
        cur_pos += 1

    generated: list[int] = []
    for _ in range(max_new_tokens):
        next_tok = last_logits.argmax(dim=-1, keepdim=True)
        tok_id = next_tok.item()
        generated.append(tok_id)
        if tok_id == tokenizer.eos_token_id:
            break
        pos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        out = model(input_ids=next_tok, past_key_values=past_kv, position_ids=pos, use_cache=True)
        past_kv = out.past_key_values
        last_logits = out.logits[:, -1, :]
        cur_pos += 1

    pred_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    hit = passkey in pred_text

    del past_kv, outputs, ctx_ids, q_ids
    return hit, pred_text


@torch.inference_mode()
def evaluate_hybrid_ppl(
    model: Any,
    encodings: torch.Tensor,
    device: str,
    window_size: int = 1024,
    stride: int = 512,
    group_size: int = 64,
) -> pd.DataFrame:
    """Compare Hybrid (K per-channel + V per-token) against FP16 baseline on WikiText-2."""
    configs = [
        ("FP16 (Baseline)", 16, 16, "per_channel", "per_token"),
        ("Hybrid K4(ch) / V4(tok)", 4, 4, "per_channel", "per_token"),
        ("Hybrid K4(ch) / V3(tok)", 4, 3, "per_channel", "per_token"),
        ("Hybrid K4(ch) / V2(tok)", 4, 2, "per_channel", "per_token"),
        ("Hybrid K3(ch) / V3(tok)", 3, 3, "per_channel", "per_token"),
        ("Hybrid K3(ch) / V2(tok)", 3, 2, "per_channel", "per_token"),
        ("Hybrid K2(ch) / V2(tok)", 2, 2, "per_channel", "per_token"),
    ]
    rows = []
    base_ppl: float | None = None

    for label, kb, vb, kg, vg in tqdm(configs, desc="Hybrid axis-decoupled PPL"):
        seq_len = encodings.size(1)
        nll_sum = 0.0
        token_count = 0
        prev_end = 0

        for begin in range(0, seq_len, stride):
            end = min(begin + window_size, seq_len)
            trg_len = end - prev_end
            if trg_len <= 0:
                break
            inp = encodings[:, begin:end].to(device)
            tgt = inp.clone()
            tgt[:, :-trg_len] = -100

            cache = DecoupledQuantCache(
                k_bits=kb,
                v_bits=vb,
                group_size=group_size,
                k_granularity=kg,
                v_granularity=vg,
            )
            out = model(input_ids=inp, labels=tgt, past_key_values=cache, use_cache=True)
            valid = trg_len - 1 if begin == 0 else trg_len
            if valid > 0:
                nll_sum += out.loss.item() * valid
                token_count += valid
            del cache, out, inp, tgt
            prev_end = end
            if end == seq_len:
                break

        ppl = math.exp(nll_sum / token_count)
        if base_ppl is None:
            base_ppl = ppl
        rows.append(
            {
                "config": label,
                "k_bits": kb,
                "v_bits": vb,
                "compression_ratio": round(effective_kv_compression_ratio(kb, vb), 2),
                "ppl": round(ppl, 4),
                "delta_ppl": round(ppl - base_ppl, 4),
            }
        )
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid decoupled quantization & NIAH recall benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--niah-context-tokens", type=int, default=2048)
    parser.add_argument("--trials-per-depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Model: {args.model}")
    tokenizer, model = load_model(args.model, dtype=dtype, device=device)

    # Part 1: Hybrid Axis-Decoupled PPL
    print("\n[Part 1/2] Evaluating Hybrid Axis-Decoupled Quantization (K per-channel + V per-token) ...")
    encodings = load_wikitext2_tokens(tokenizer, max_tokens=8192)
    hybrid_df = evaluate_hybrid_ppl(model, encodings, device=device)
    hybrid_csv = out_dir / "hybrid_decoupled_ppl.csv"
    hybrid_df.to_csv(hybrid_csv, index=False)
    print("\n=== Hybrid Axis-Decoupled PPL (K: per_channel, V: per_token) ===")
    print(hybrid_df.to_string(index=False))
    print(f"Saved: {hybrid_csv}")

    # Part 2: Needle-in-a-Haystack (Eviction vs. Decoupled Quantization)
    print(
        f"\n[Part 2/2] Running Needle-in-a-Haystack (context~{args.niah_context_tokens} tokens, "
        f"{args.trials_per_depth} trials/depth) ..."
    )
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    methods = [
        ("FP16 (1x)", "fp16", 1.0),
        ("Hybrid K4(ch)/V4(tok) (4x)", "hybrid_k4_v4", 1.0),
        ("Hybrid K4(ch)/V2(tok) (5.3x)", "hybrid_k4_v2", 1.0),
        ("Per-Token K4/V4 (4x)", "per_tok_k4_v4", 1.0),
        ("Sink+Window 50% (2x)", "sink_window", 0.50),
        ("Sink+Window 25% (4x)", "sink_window", 0.25),
    ]

    rng = random.Random(args.seed)
    # Pre-generate identical test cases for fair comparison across all methods
    test_cases = []
    for depth in depths:
        for trial in range(args.trials_per_depth):
            passkey = str(rng.randint(100000, 999999))
            ctx, q = build_niah_prompt(tokenizer, args.niah_context_tokens, depth, passkey, rng)
            test_cases.append((depth, trial, passkey, ctx, q))

    niah_rows = []
    for label, method, keep_ratio in tqdm(methods, desc="NIAH methods"):
        for depth in depths:
            subset = [tc for tc in test_cases if tc[0] == depth]
            hits = 0
            for _, _, passkey, ctx, q in subset:
                ok, _ = run_single_niah(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    context=ctx,
                    question=q,
                    passkey=passkey,
                    method=method,
                    keep_ratio=keep_ratio,
                )
                hits += int(ok)
            niah_rows.append(
                {
                    "method": label,
                    "depth_pct": int(depth * 100),
                    "accuracy": round(hits / len(subset), 4),
                    "hits": hits,
                    "trials": len(subset),
                }
            )
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    niah_df = pd.DataFrame(niah_rows)
    niah_csv = out_dir / "niah_results.csv"
    niah_df.to_csv(niah_csv, index=False)

    pivot = niah_df.pivot(index="method", columns="depth_pct", values="accuracy")
    pivot["avg"] = pivot.mean(axis=1).round(3)
    print("\n=== Needle-in-a-Haystack Recall by Depth (%) ===")
    print(pivot.to_string())
    print(f"\nSaved: {niah_csv}")


if __name__ == "__main__":
    main()
