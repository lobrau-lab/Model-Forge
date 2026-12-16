# ModelForge

A browser-based tool for generating and exporting machine learning model files in `.GGUF` and `.safetensors` formats. 

## Technical Overview

ModelForge allows you to design model architectures (Llama, GPT2) and forge them into valid tensor files directly in your browser. All weights are generated and packed client-side, respecting precise industry-standard constraints for quantization and data alignment.

## Using Generated Files

Once you have exported your forked model, you can use it with various inference engines.

### Using .GGUF with llama.cpp

The `.GGUF` format is the primary format for `llama.cpp`. You can run inference using the following command:

```bash
# Basic inference with the main tool
./main -m your-model-name.gguf -p "Once upon a time" -n 128

# If using server mode
./server -m your-model-name.gguf -c 2048
```

### Using .safetensors with Hugging Face

The `.safetensors` format is widely used in the Python ecosystem. You can load it using the `safetensors` library:

```python
from safetensors.torch import load_file
import torch

# Load the weights
weights = load_file("your-model-name.safetensors")

# Use in a model structure
# model.load_state_dict(weights)
```

## Custom Blueprints

You can define entirely new architectures using the **Blueprint** tab. This allows you to specify:
- **Layer Types**: Linear, Norm, Embedding, Attention, or Custom.
- **Dynamic Shapes**: Use variables like `hiddenSize`, `vocabSize`, and `intermediateSize`.
- **Iteration**: Use the `{i}` token in layer names to automatically generate tensor names for each block in a multi-layered model.

Example Blueprint JSON Fragment:
```json
[
  { "name": "model.embed.weight", "type": "embedding", "shape": ["vocabSize", "hiddenSize"] },
  { "name": "model.layer.{i}.weight", "type": "linear", "shape": ["hiddenSize", "hiddenSize"] }
]
```

## Constraints & Compatibility

- **Quantization**: Simulated formats (F16, Q8_0, Q4_K_M) are metadata-tagged for compatibility with quantization-aware loaders.
- **Alignment**: Configurable byte alignment (default 32B) ensures high-performance memory mapping on modern hardware.
