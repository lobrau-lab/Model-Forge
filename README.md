# Model Forge

A browser-based neural architecture studio, Apple Silicon M5 frontier designer, and Teacher–Student progressive growth workbench for creating, distilling, auditing, quantizing, verifying, and exporting models to valid `.gguf` (v3), sharded `.safetensors`, Hugging Face `config.json`, and runnable Apple Silicon M5 training pipelines.

## Apple Silicon M5 Frontier Presets (10–15 GB Target)

Designed to fit cleanly inside 10–15 GB (`Q4_K_M`) on Apple M5 Unified Memory (24 GB / 48 GB / 64 GB), engineered to surpass **Qwen 2.5** (low bar) and challenge or beat **Qwen 3.5** (high bar):

1. **M5-Hydra-24B-A3B** (`hybrid-deltanet`): 3:1 interleaved Gated DeltaNet linear attention + QK-Norm GQA, 32 routed + 1 shared expert (~3.2B active), 2 MTP speculative heads (~13.5 GB).
2. **M5-Aegis-22B-MLA** (`deepseek-mla`): DeepSeek Multi-Head Latent Attention (`kv_lora_rank=256`) + 24 routed + 1 shared expert + 2 MTP heads (~12.4 GB).
3. **M5-Kronos-14B-Loop** (`qwen3`): Dense 14B QK-Norm with 2× Recursive Depth Sharing (32 physical layers = 64 virtual reasoning layers) + 2 MTP heads (~10.3 GB).
4. **M5-Vortex-26B-Qwen3MoE** (`qwen3`): Fine-grained Qwen3-MoE with 48 routed + 2 shared experts (~3.1B active) + 2 MTP heads (~14.5 GB).
5. **M5-Titans-21B-MAC** (`custom` blueprint): Titans Neural Long-Term Memory + persistent surprise tokens + 16 MoE experts + MTP (~11.9 GB).
6. **M5-Apex-18B-Dense** (`qwen3`): High-capacity dense 18.5B QK-Norm + 2 MTP speculative heads with zero MoE routing overhead (~11.8 GB).

## Universal Inference Server & Teacher–Student Growth Sequence

Connect directly from the **Grow & M5** studio to any local or remote OpenAI-compatible inference server to harvest reasoning traces (`<think>`), soft-logit top-k distributions, and curriculum pairs:

- **Apple MLX-LM Server**: `mlx_lm.server --model mlx-community/Qwen3-32B-4bit --port 8080`
- **llama.cpp Server**: `llama-server -m teacher.gguf --port 8080 --host 127.0.0.1`
- **Ollama**: `OLLAMA_ORIGINS="*" ollama serve`
- **LM Studio / vLLM / SGLang / Custom OpenAI-compatible endpoints**

The **6-Stage Progressive Growth Sequence** grows a fast Seed Embryo into the full 10–15 GB target model:
1. Seed Embryo Initialization
2. Teacher Curriculum & Soft-Logit Distillation (`distill_corpus.jsonl`)
3. Function-Preserving Width Growth (`Net2Wider` / HyperCloning — executable live in-browser on Float32 tensors)
4. Progressive Depth Stacking (`Net2Deeper` zero-init residual identity blocks — executable live in-browser)
5. Sparse MoE Upcycling + MTP Speculative Head Graft
6. On-Policy KD, GRPO Reasoning & M5 `Q4_K_M` / `imatrix` Quantization Calibration (exportable as runnable `m5_teacher_student_grow.py`)

## Supported Architecture Families

- **DeltaNet Hybrid (`hybrid-deltanet`)**: Configurable `N:1` Gated DeltaNet + QK-Norm GQA interleaving, optional MoE, MTP heads, and recursive depth loops.
- **Qwen 2.5 (`qwen2`) & Qwen 3 (`qwen3` / `qwen3-moe`)**: GQA with QKV biases or independent `head_dim` + per-head QK-Norm, 151.9k Qwen BPE vocabulary, and 1M RoPE base frequency.
- **DeepSeek MLA (`deepseek-mla`)**: Multi-Head Latent Attention (`kv_lora_rank` / `q_lora_rank`) paired with shared and routed Mixture-of-Experts.
- **Mamba SSM (`mamba`)**, **Llama (`llama`)**, **Sparse MoE (`moe`)**, **GPT-2 (`gpt2`)**, **BERT (`bert`)**.
- **Custom & Brand-New Experimental Architectures**: Build completely new families with custom family IDs, symbolic dimension variables, `deltanet`/`mtp`/`memory`/`ssm` layer types, and custom GGUF/config metadata KVs.

## Using Generated Files

### Using `.gguf` with llama.cpp

```bash
# Run local inference with llama.cpp on Apple Silicon M5 (Metal GPU + Neural Accelerators)
llama-cli -m your-model-name.gguf -c 16384 -ngl 99 -p "Solve step by step:" -n 512

# Launch an OpenAI-compatible server
llama-server -m your-model-name.gguf -c 16384 -ngl 99 --port 8080
```

### Using `.safetensors` with Hugging Face / PyTorch / MLX

```python
from safetensors.torch import load_file
import json

with open("your-model-name-config.json") as f:
    config = json.load(f)

weights = load_file("your-model-name.safetensors")
print(f"Loaded {len(weights)} tensors for {config['model_type']}")
```
