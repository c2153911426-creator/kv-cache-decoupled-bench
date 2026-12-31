# Decoupled KV Cache Compression Benchmark

A lightweight, reproducible empirical study of **decoupled Key (K) vs. Value (V) cache compression** for long-context Large Language Model (LLM) inference, evaluated on `Qwen/Qwen2.5-1.5B` using a single consumer GPU (NVIDIA RTX 4060 Laptop, 8 GB VRAM).

## Motivation & Research Questions

1. **Baseline bottleneck**: How accurately does the analytical KV cache formula match real GPU memory, and how much speedup does KV caching provide?
2. **K vs. V asymmetry**: Under the same bit budget, **do Keys and Values exhibit different sensitivity** to quantization bit-width and quantization axis (`per_token` vs. `per_channel`)?
3. **Quantization vs. Eviction**: At matched 4× compression, how does **axis-decoupled quantization** compare against **Attention Sink + Sliding Window token eviction** on long-context recall (Needle-in-a-Haystack)?

---

## Key Findings

### 1. Exact KV Cache Scaling & 2.99× Decode Speedup

On `Qwen2.5-1.5B` (28 layers, 2 GQA KV heads, `head_dim=128`, FP16), measured KV cache memory matches $2 \cdot L_{\text{layers}} \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot T \cdot 2\text{ bytes}$ exactly (`14 / 28 / 56 / 112 MB` at `512 / 1024 / 2048 / 4096` tokens), while KV caching yields a **2.99× decode speedup** even at 512 tokens (`33.31` vs. `11.13` tok/s).

![Baseline Scaling](results/figures/fig1_baseline_scaling.png)

### 2. Why Keys and Values Must Be Decoupled: Extreme Channel-Wise Key Outliers

Across all 28 layers of `Qwen2.5-1.5B`, **Keys exhibit ~2× higher mean outlier ratio (`max |x| / median |x|`) than Values (`29.4×` vs. `15.2×`)**, with extreme spikes in early/mid layers:
- **Layer 0 Key**: `max |x| = 321.25` (**231.8×** outlier ratio) vs. Value `max |x| = 4.39` (`25.1×`)
- **Layer 1 Key**: `max |x| = 102.69` (**87.3×** outlier ratio) vs. Value `max |x| = 3.07` (`15.4×`)
- **Layer 15 Key**: `max |x| = 56.91` (**59.0×** outlier ratio) vs. Value `max |x| = 5.08` (`11.9×`)

![Layer-wise KV Outliers](results/figures/fig2_kv_outliers.png)

### 3. Dramatic Axis-Sensitivity Flip & Hybrid Axis-Decoupled Gains (WikiText-2)

Because Key outliers concentrate in specific feature channels, **per-token 4-bit Key quantization collapses completely** (`PPL = 17,672.6`), whereas switching Keys to **per-channel** recovers PPL **1,700×** back to `10.30`. Conversely, Values perform consistently better under **per-token** quantization (`K16/V2`: `13.31` per-token vs. `26.21` per-channel).

Decoupling **both** bit-width and quantization axis — **Key `per_channel` + Value `per_token`** — outperforms both uniform strategies:

| Configuration | Quantization Axis | Compression | WikiText-2 PPL ↓ | Δ PPL |
|---|---|---:|---:|---:|
| FP16 Baseline | — | 1.00× | **10.1569** | `0.0000` |
| `K4 / V4` | Uniform `per_token` | 4.00× | 21,926.15 | `+21,916.0` |
| `K4 / V4` | Uniform `per_channel` | 4.00× | 10.5217 | `+0.3648` |
| **`Hybrid K4(ch) / V4(tok)`** | **K `per_ch` + V `per_tok`** | **4.00×** | **10.3677** | **`+0.2109`** |
| `K4 / V2` | Uniform `per_channel` | 5.33× | 27.1471 | `+16.9902` |
| **`Hybrid K4(ch) / V2(tok)`** | **K `per_ch` + V `per_tok`** | **5.33×** | **13.6150** | **`+3.4581`** |
| **`Hybrid K3(ch) / V3(tok)`** | **K `per_ch` + V `per_tok`** | **5.33×** | **11.5781** | **`+1.4213`** |

![Decoupled PPL Results](results/figures/fig3_decoupled_ppl.png)

### 4. Needle-in-a-Haystack Recall: Quantization Preserves Memory Where Eviction Forgets

On ~2048-token passkey retrieval across 5 context depths (`10%, 30%, 50%, 70%, 90%`, 3 trials per depth):
- **Hybrid `K4(ch)/V4(tok)` (4×)** and even **Hybrid `K4(ch)/V2(tok)` (5.3×)** preserve **100% recall** across all depths.
- **Attention Sink + Sliding Window** at the same **4×** budget drops to **20% average recall**, losing all passkeys in evicted early/middle spans.
- **Naive Per-Token `K4/V4` (4×)** collapses to **0% recall**.

![NIAH Heatmap](results/figures/fig4_niah_heatmap.png)

---

## Project Structure

```text
kv-cache-decoupled-bench/
├── src/
│   ├── __init__.py
│   ├── baseline_bench.py         # Step 1: FP16 baseline (VRAM, speed, PPL)
│   ├── quantization.py           # Asymmetric fake quantizer + DecoupledQuantCache
│   ├── decoupled_quant_bench.py  # Step 2: K/V bit-width & axis sweep + outlier stats
│   ├── eviction_niah_bench.py    # Step 3: Hybrid axis-decoupled PPL & NIAH recall
│   └── plot_results.py           # Step 4: Publication-style figure generator
├── results/
│   ├── *.csv                     # Raw reproducible benchmark outputs
│   └── figures/                  # Generated PNG plots
├── requirements.txt
└── README.md
```

## Reproducing All Experiments

```powershell
# 1. Install CUDA PyTorch and dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Step 1: FP16 VRAM & throughput baseline
python -m src.baseline_bench --model Qwen/Qwen2.5-1.5B --skip-ppl

# 3. Step 2: Decoupled K vs. V sensitivity sweep (per-token & per-channel)
python -m src.decoupled_quant_bench --model Qwen/Qwen2.5-1.5B --granularity per_token
python -m src.decoupled_quant_bench --model Qwen/Qwen2.5-1.5B --granularity per_channel

# 4. Step 3: Hybrid axis-decoupled PPL & Needle-in-a-Haystack recall
python -m src.eviction_niah_bench --model Qwen/Qwen2.5-1.5B

# 5. Step 4: Generate all figures
python -m src.plot_results
```

## Limitations & Future Work

- **Fake vs. real quantized kernels**: Current experiments simulate quantization error via quantize-dequantize (`FP16 -> INTb -> FP16`) to cleanly isolate accuracy/recall effects; integrating real bit-packed INT4/INT2 Triton/CUDA kernels would quantify wall-clock memory bandwidth savings.
- **Layer-adaptive bit allocation**: Since Key outliers spike sharply in Layer 0 (`231.8×`), Layer 1 (`87.3×`), and Layer 15 (`59.0×`), keeping only outlier-heavy layers at higher precision could push average compression beyond 6× with minimal PPL loss.
- **Longer contexts & multiple families**: Extending evaluation to 8k–32k contexts and comparing `Llama-3.2` / `Mistral` architectures.
