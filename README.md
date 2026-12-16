# Model Forge

A browser-based neural architecture studio for designing, auditing, quantizing, verifying, and exporting machine learning models to valid `.gguf` (v3), sharded `.safetensors`, and Hugging Face `config.json` files.

## Supported Architecture Families

- **Qwen 2.5 (`qwen2`)**: Grouped-Query Attention (GQA) with QKV biases, SwiGLU MLP, 151.9k Qwen BPE vocabulary, and 1M RoPE base frequency.
- **Qwen 3 (`qwen3` & `qwen3-moe`)**: Independent `head_dim`, per-head QK-Norm (`q_norm` / `k_norm`), bias-free QKV projections, and optional sparse routed + shared experts.
- **Llama (`llama`)**: GQA/MQA, RoPE/YaRN, SwiGLU MLP, and optional weight tying.
- **DeepSeek MLA (`deepseek-mla`)**: Multi-Head Latent Attention (`kv_lora_rank` / `q_lora_rank`) paired with shared and routed Mixture-of-Experts.
- **Mamba SSM (`mamba`)**: Attention-free selective state-space model with depthwise `Conv1D`, HiPPO `A_log` initialization, and O(1) recurrent state cache.
- **Sparse MoE, GPT-2, and BERT**: Mixtral-style MoE, learned-position GPT-2, and bidirectional BERT encoders.
- **Custom & Brand-New Experimental Architectures**: Build completely new families (e.g., Titans Neural Memory, RWKV-7, Hybrid SSM+MoE) with custom family IDs, symbolic dimension variables, custom GGUF/config metadata KVs, and per-layer (`{i}`) / per-expert (`{e}`) repetition.

## Using Generated Files

### Using `.gguf` with llama.cpp

```bash
# Run local inference with llama.cpp
llama-cli -m your-model-name.gguf -c 4096 -p "Once upon a time" -n 128

# Launch an OpenAI-compatible server
llama-server -m your-model-name.gguf -c 4096 --port 8080
```

### Using `.safetensors` with Hugging Face / PyTorch

```python
from safetensors.torch import load_file
import json

with open("your-model-name-config.json") as f:
    config = json.load(f)

weights = load_file("your-model-name.safetensors")
print(f"Loaded {len(weights)} tensors for {config['model_type']}")
```

## Quantization, Alignment & Verification

- **Real Binary Encodings**: IEEE 754 `F32`, `F16`, `BF16`, GGML `Q8_0` (34B / 32-element block), `Q4_0` (18B / 32-element block), and `Q4_K_M` (144B / 256-element super-block).
- **Spec-Compliant Padding**: GGUF v3 header-to-data alignment padding plus per-tensor byte alignment (8B–128B).
- **Multi-Shard Safetensors**: Automatic shard splitting with `model.safetensors.index.json` when a max shard size is configured.
- **Client-Side Binary Inspector**: Round-trip verify exported files or drop any external `.gguf` / `.safetensors` binary to inspect headers, alignment offsets, metadata, and SHA-256 checksums.
