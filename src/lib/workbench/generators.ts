import JSZip from 'jszip';
import { SCRIPT_FAMILIES, getSystemTemplate } from './catalog';
import {
  AuditedSample,
  BaseModelSpec,
  BenchmarkPrompt,
  ProgrammingLanguage,
  PruneEstimation,
  SpecializationMode,
  TrainingConfig,
  VocabScriptFilter,
} from './types';

export function generatePruneVocabPy(
  model: BaseModelSpec,
  filters: VocabScriptFilter,
  mode: SpecializationMode
): string {
  const activeSpecs = SCRIPT_FAMILIES.filter((s) => filters[s.key]);
  const combinedPatterns = activeSpecs.map((s) => `    r"${s.pythonRegex}",  # ${s.label}`).join('\n');
  const activeLabels = activeSpecs.map((s) => s.label).join(', ') || 'None (inspection only)';

  return `#!/usr/bin/env python3
"""
Domain-Locked Vocabulary & Embedding Matrix Pruner (prune_vocab.py)
Target Base Model : ${model.hfRepo}
Specialization    : ${mode.toUpperCase()} (English & Code Domain-Locked)
Pruned Scripts    : ${activeLabels}

Strips unused non-English natural-language tokens from tokenizer.json,
model.embed_tokens.weight, and lm_head.weight while preserving:
  1. All 256 byte-level fallback tokens (0x00–0xFF / GPT-2 byte-BPE glyphs)
  2. All special control & chat-template tokens (added_tokens)
  3. Whitespace & multi-space indentation sequences
  4. Printable ASCII (0x20–0x7E) & English subwords
  5. Programming & mathematical operators
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Set

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

PRUNE_REGEX_LIST = [
${combinedPatterns || '    # No non-English script filters enabled'}
]
PRUNE_PATTERN = re.compile("|".join(PRUNE_REGEX_LIST)) if PRUNE_REGEX_LIST else None

# Mandatory Whitelist: ASCII printable, whitespace, programming & math operators
OPERATOR_WHITELIST = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    " !\\"#$%&'()*+,-./:;<=>?@[\\\\]^_\`{|}~\\t\\n\\r"
    "±×÷≠≤≥≈∞∑∏√∂∫→←↔⇒⇔λμσπΔΩ—–‘’“”…"
)

# GPT-2 / Qwen / Llama byte-level BPE printable surrogate range (U+0100–U+0143)
GPT2_BYTE_BPE_CHARS = set(chr(c) for c in range(0x0100, 0x0144)) | {"Ġ", "Ċ", "ĉ", "▁"}


def is_whitelisted_token(token_str: str, token_id: int, special_ids: Set[int]) -> bool:
    """Enforce mandatory preservation whitelist so code syntax & byte fallback never break."""
    if token_id in special_ids:
        return True
    # Raw hex byte tokens (<0x00> .. <0xFF>)
    if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", token_str):
        return True
    # Single-byte / byte-BPE fallback glyphs
    if len(token_str) == 1 and (ord(token_str) <= 0xFF or token_str in GPT2_BYTE_BPE_CHARS):
        return True
    # Pure whitespace / indentation merges
    cleaned = token_str.replace("Ġ", " ").replace("Ċ", "\\n").replace("ĉ", "\\t").replace("▁", " ")
    if cleaned.strip() == "":
        return True
    # Pure ASCII + programming/math operators
    if all(ch in OPERATOR_WHITELIST or ch in GPT2_BYTE_BPE_CHARS for ch in token_str):
        return True
    return False


def should_keep_token(token_str: str, token_id: int, special_ids: Set[int]) -> bool:
    if is_whitelisted_token(token_str, token_id, special_ids):
        return True
    if PRUNE_PATTERN is None:
        return True
    if PRUNE_PATTERN.search(token_str):
        return False
    return True


def prune_tokenizer_and_weights(model_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Loading tokenizer and config from {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    config = AutoConfig.from_pretrained(model_dir)

    tok_json_path = model_dir / "tokenizer.json"
    if not tok_json_path.exists():
        tokenizer.save_pretrained(output_dir)
        tok_json_path = output_dir / "tokenizer.json"

    with open(tok_json_path, "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    special_ids: Set[int] = set(tokenizer.all_special_ids)
    for added in tok_data.get("added_tokens", []):
        if "id" in added:
            special_ids.add(int(added["id"]))

    vocab: Dict[str, int] = tok_data["model"]["vocab"]
    sorted_items = sorted(vocab.items(), key=lambda kv: kv[1])

    keep_old_ids: List[int] = []
    old_to_new: Dict[int, int] = {}
    new_vocab: Dict[str, int] = {}

    for token_str, old_id in sorted_items:
        if should_keep_token(token_str, old_id, special_ids):
            new_id = len(keep_old_ids)
            keep_old_ids.append(old_id)
            old_to_new[old_id] = new_id
            new_vocab[token_str] = new_id

    # Pad to multiple of 64 for optimal GPU Tensor Core / Metal 4 TensorOps alignment
    pad_target = ((len(keep_old_ids) + 63) // 64) * 64
    extra_needed = pad_target - len(keep_old_ids)
    if extra_needed > 0:
        for token_str, old_id in sorted_items:
            if old_id not in old_to_new:
                new_id = len(keep_old_ids)
                keep_old_ids.append(old_id)
                old_to_new[old_id] = new_id
                new_vocab[token_str] = new_id
                extra_needed -= 1
                if extra_needed == 0:
                    break

    orig_vocab_size = len(sorted_items)
    new_vocab_size = len(keep_old_ids)
    print(f"[2/4] Vocabulary pruned: {orig_vocab_size:,} -> {new_vocab_size:,} "
          f"(-{orig_vocab_size - new_vocab_size:,} tokens, {(1 - new_vocab_size / orig_vocab_size) * 100:.1f}% reduction)")

    # Filter BPE merges so every merge references retained tokens only
    if "merges" in tok_data["model"] and isinstance(tok_data["model"]["merges"], list):
        kept_merges = []
        for merge in tok_data["model"]["merges"]:
            parts = merge.split(" ") if isinstance(merge, str) else list(merge)
            if len(parts) == 2 and parts[0] in new_vocab and parts[1] in new_vocab:
                kept_merges.append(merge)
        tok_data["model"]["merges"] = kept_merges

    tok_data["model"]["vocab"] = new_vocab
    for added in tok_data.get("added_tokens", []):
        if added.get("id") in old_to_new:
            added["id"] = old_to_new[added["id"]]

    # Copy tokenizer auxiliary files and write pruned tokenizer.json
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    with open(output_dir / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tok_data, f, ensure_ascii=False, indent=2)

    # Update config.json vocab_size and special token IDs
    config.vocab_size = new_vocab_size
    for attr in ["bos_token_id", "eos_token_id", "pad_token_id"]:
        val = getattr(config, attr, None)
        if isinstance(val, int) and val in old_to_new:
            setattr(config, attr, old_to_new[val])
        elif isinstance(val, list):
            setattr(config, attr, [old_to_new[v] for v in val if v in old_to_new])
    config.save_pretrained(output_dir)

    print("[3/4] Slicing model.embed_tokens.weight and lm_head.weight across safetensors shards ...")
    keep_tensor = torch.tensor(keep_old_ids, dtype=torch.long)
    shard_files = sorted(model_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    embed_keys = {"model.embed_tokens.weight", "lm_head.weight", "transformer.wte.weight"}
    total_params_removed = 0

    for shard_path in shard_files:
        state_dict = load_file(str(shard_path))
        modified = False
        for key in list(state_dict.keys()):
            if key in embed_keys:
                tensor = state_dict[key]
                orig_rows = tensor.shape[0]
                valid_idx = keep_tensor[keep_tensor < orig_rows]
                state_dict[key] = tensor.index_select(0, valid_idx).contiguous()
                removed_params = (orig_rows - state_dict[key].shape[0]) * tensor.shape[1]
                total_params_removed += removed_params
                modified = True
                print(f"   -> Pruned {key}: {tuple(tensor.shape)} -> {tuple(state_dict[key].shape)}")
        save_file(state_dict, str(output_dir / shard_path.name))

    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        shutil.copy2(index_file, output_dir / index_file.name)

    bf16_gb = (total_params_removed * 2) / 1e9
    print(f"[4/4] Done! Removed {total_params_removed / 1e6:.2f}M embedding params (~{bf16_gb:.2f} GB BF16 saved).")
    print(f"      Pruned checkpoint written to: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prune non-English vocabulary from open-weight LLMs.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Local path to downloaded Hugging Face checkpoint (e.g. ./checkpoints/${model.id})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./checkpoints/${model.id}-en-code-pruned"),
        help="Destination directory for the pruned checkpoint",
    )
    args = parser.parse_args()
    prune_tokenizer_and_weights(args.model_dir, args.output_dir)
`;
}

export function generateTrainConfigYaml(
  config: TrainingConfig,
  model: BaseModelSpec,
  mode: SpecializationMode,
  languages: ProgrammingLanguage[],
  hybridCodeWeight: number,
  estimation: PruneEstimation
): string {
  const sysTemplate = getSystemTemplate(mode, languages).replace(/"/g, '\\"');
  return `# Domain-Locked LLM Specialization Training Configuration
# Generated by Model Forge Specialization Workbench

specialization:
  mode: "${mode}"
  domain_lock: "english_only_and_code"
  target_languages: [${languages.map((l) => `"${l}"`).join(', ')}]
  hybrid_code_weight_pct: ${mode === 'hybrid' ? hybridCodeWeight : mode === 'code' ? 100 : 0}
  system_template: "${sysTemplate}"

model:
  base_repo: "${model.hfRepo}"
  pruned_checkpoint_path: "./checkpoints/${model.id}-en-code-pruned"
  original_vocab_size: ${estimation.originalVocab}
  pruned_vocab_size: ${estimation.prunedVocab}
  estimated_vram_freed_gb: ${estimation.totalTrainingVramFreedGb.toFixed(2)}

hardware:
  backend: "${config.hardware === 'mlx' ? 'apple_silicon_mlx_metal4' : 'nvidia_cuda_pytorch'}"
  precision: "${config.method === 'qlora' ? 'nf4_bf16' : 'bf16'}"
  gradient_checkpointing: ${config.gradCheckpoint}
  mask_prompt_loss: ${config.maskPrompt}

training:
  method: "${config.method}"
  learning_rate: ${config.learningRate}
  per_device_batch_size: ${config.batchSize}
  gradient_accumulation_steps: ${config.gradAccumSteps}
  effective_batch_size: ${config.batchSize * config.gradAccumSteps}
  max_seq_length: ${config.maxSeqLen}
  num_train_epochs: ${config.epochs}
  warmup_ratio: ${config.warmupRatio}
  lr_scheduler: "cosine"
  seed: 42
  output_dir: "${config.outputDir}"

adapter:
  enabled: ${config.method === 'lora' || config.method === 'qlora' || config.method === 'dpo'}
  r: ${config.loraRank}
  lora_alpha: ${config.loraAlpha}
  lora_dropout: ${config.loraDropout}
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

datasets:
  train_file: "./train.jsonl"
  eval_file: "./eval.jsonl"
  benchmark_file: "./benchmark_prompts.jsonl"
`;
}

export function generateRunTrainPy(
  config: TrainingConfig,
  model: BaseModelSpec,
  mode: SpecializationMode
): string {
  if (config.hardware === 'mlx') {
    const quantFlag = config.method === 'qlora' ? '\n        "--load-in-4bit",' : '';
    const fineTuneType =
      config.method === 'full_sft' ? 'full' : config.method === 'dpo' ? 'lora' : 'lora';

    return `#!/usr/bin/env python3
"""
Apple Silicon MLX Training Runner (run_train.py)
Hardware Target : Apple Silicon Unified Memory (M-Series / M5 GPU Neural Accelerators, Metal 4 TensorOps)
Specialization  : ${mode.toUpperCase()} — ${model.name}
Method          : ${config.method.toUpperCase()}

Requires: pip install mlx mlx-lm pyyaml
"""

import subprocess
import sys
from pathlib import Path
import yaml


def main() -> None:
    cfg_path = Path("train_config.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError("train_config.yaml not found in working directory.")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_path = cfg["model"]["pruned_checkpoint_path"]
    if not Path(model_path).exists():
        print(f"[Notice] Pruned checkpoint '{model_path}' not found locally; falling back to HF repo: {cfg['model']['base_repo']}")
        model_path = cfg["model"]["base_repo"]

    # Prepare MLX data directory (expects train.jsonl & valid.jsonl)
    data_dir = Path("./mlx_data")
    data_dir.mkdir(exist_ok=True)
    (data_dir / "train.jsonl").write_text(Path("train.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (data_dir / "valid.jsonl").write_text(Path("eval.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    # Write MLX LoRA config block
    mlx_cfg = {
        "model": model_path,
        "train": True,
        "data": str(data_dir),
        "fine_tune_type": "${fineTuneType}",
        "batch_size": cfg["training"]["per_device_batch_size"],
        "iters": max(100, cfg["training"]["num_train_epochs"] * 250),
        "learning_rate": cfg["training"]["learning_rate"],
        "max_seq_length": cfg["training"]["max_seq_length"],
        "grad_checkpoint": cfg["hardware"]["gradient_checkpointing"],
        "mask_prompt": cfg["hardware"]["mask_prompt_loss"],
        "adapter_path": cfg["training"]["output_dir"],
        "lora_parameters": {
            "rank": cfg["adapter"]["r"],
            "alpha": cfg["adapter"]["lora_alpha"],
            "dropout": cfg["adapter"]["lora_dropout"],
            "scale": round(cfg["adapter"]["lora_alpha"] / max(1, cfg["adapter"]["r"]), 2),
        },
    }
    mlx_yaml = Path("mlx_lora_runtime.yaml")
    mlx_yaml.write_text(yaml.safe_dump(mlx_cfg, sort_keys=False), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--config",
        str(mlx_yaml),${quantFlag}
    ]
    print("Launching Apple Silicon MLX training:")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
`;
  }

  return `#!/usr/bin/env python3
"""
NVIDIA CUDA / PyTorch Training Runner (run_train.py)
Hardware Target : NVIDIA CUDA GPU (BF16 + FlashAttention / SDPA)
Specialization  : ${mode.toUpperCase()} — ${model.name}
Method          : ${config.method.toUpperCase()}

Requires: pip install torch transformers datasets peft trl bitsandbytes accelerate pyyaml
"""

from pathlib import Path
import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    cfg = yaml.safe_load(Path("train_config.yaml").read_text(encoding="utf-8"))
    model_path = cfg["model"]["pruned_checkpoint_path"]
    if not Path(model_path).exists():
        print(f"[Notice] Pruned checkpoint '{model_path}' not found; loading {cfg['model']['base_repo']}")
        model_path = cfg["model"]["base_repo"]

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if cfg["training"]["method"] == "qlora":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    dataset = load_dataset(
        "json",
        data_files={
            "train": cfg["datasets"]["train_file"],
            "eval": cfg["datasets"]["eval_file"],
        },
    )

    peft_config = None
    if cfg["adapter"]["enabled"]:
        peft_config = LoraConfig(
            r=cfg["adapter"]["r"],
            lora_alpha=cfg["adapter"]["lora_alpha"],
            lora_dropout=cfg["adapter"]["lora_dropout"],
            target_modules=cfg["adapter"]["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )

    sft_args = SFTConfig(
        output_dir=cfg["training"]["output_dir"],
        learning_rate=cfg["training"]["learning_rate"],
        per_device_train_batch_size=cfg["training"]["per_device_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        max_length=cfg["training"]["max_seq_length"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        lr_scheduler_type=cfg["training"]["lr_scheduler"],
        gradient_checkpointing=cfg["hardware"]["gradient_checkpointing"],
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(cfg["training"]["output_dir"])
    print(f"Training complete. Saved domain-locked specialist to {cfg['training']['output_dir']}")


if __name__ == "__main__":
    main()
`;
}

export function formatSamplesToJsonl(
  samples: AuditedSample[],
  split?: 'train' | 'eval',
  onlyPassed = true
): string {
  const filtered = samples.filter((s) => {
    if (onlyPassed && !s.auditPassed) return false;
    if (split && s.split !== split) return false;
    return true;
  });

  return filtered
    .map((s) =>
      JSON.stringify({
        messages: [
          { role: 'system', content: s.system },
          { role: 'user', content: s.prompt },
          { role: 'assistant', content: s.response },
        ],
        metadata: {
          id: s.id,
          mode: s.mode,
          task_tag: s.taskTag,
          language: s.language || null,
          english_ratio: s.englishRatio,
          code_ratio: s.codeRatio,
          audit_passed: s.auditPassed,
        },
      })
    )
    .join('\n');
}

export function formatBenchmarksToJsonl(benchmarks: BenchmarkPrompt[]): string {
  return benchmarks
    .map((b) =>
      JSON.stringify({
        id: b.id,
        mode: b.mode,
        category: b.category,
        language: b.language || null,
        prompt: b.prompt,
        rubric: b.rubric,
      })
    )
    .join('\n');
}

export async function exportLocalBundleZip(params: {
  mode: SpecializationMode;
  model: BaseModelSpec;
  filters: VocabScriptFilter;
  languages: ProgrammingLanguage[];
  hybridCodeWeight: number;
  estimation: PruneEstimation;
  config: TrainingConfig;
  samples: AuditedSample[];
  benchmarks: BenchmarkPrompt[];
}): Promise<void> {
  const zip = new JSZip();

  const passedSamples = params.samples.filter((s) => s.auditPassed);
  const trainLines = formatSamplesToJsonl(passedSamples, 'train', true);
  let evalLines = formatSamplesToJsonl(passedSamples, 'eval', true);
  if (!evalLines && passedSamples.length > 0) {
    evalLines = formatSamplesToJsonl([passedSamples[passedSamples.length - 1]], undefined, true);
  }

  const prunePy = generatePruneVocabPy(params.model, params.filters, params.mode);
  const trainYaml = generateTrainConfigYaml(
    params.config,
    params.model,
    params.mode,
    params.languages,
    params.hybridCodeWeight,
    params.estimation
  );
  const runTrainPy = generateRunTrainPy(params.config, params.model, params.mode);
  const benchJsonl = formatBenchmarksToJsonl(params.benchmarks);

  const readme = `# Domain-Locked LLM Specialization Bundle (${params.mode.toUpperCase()})

Base Model: ${params.model.hfRepo}
Hardware Target: ${params.config.hardware === 'mlx' ? 'Apple Silicon MLX (macOS 26.2+ Metal 4 TensorOps)' : 'NVIDIA CUDA / PyTorch'}
Training Method: ${params.config.method.toUpperCase()}
Pruned Vocab: ${params.estimation.originalVocab.toLocaleString()} -> ${params.estimation.prunedVocab.toLocaleString()} (-${params.estimation.removedPct.toFixed(1)}%)

## Quickstart
1. Download the base checkpoint locally:
   \`huggingface-cli download ${params.model.hfRepo} --local-dir ./checkpoints/${params.model.id}\`
2. Prune non-English vocabulary & embedding rows:
   \`python prune_vocab.py --model-dir ./checkpoints/${params.model.id} --output-dir ./checkpoints/${params.model.id}-en-code-pruned\`
3. Launch domain-locked fine-tuning:
   \`python run_train.py\`
4. Evaluate against \`benchmark_prompts.jsonl\`.
`;

  zip.file('train.jsonl', trainLines + '\n');
  zip.file('eval.jsonl', evalLines + '\n');
  zip.file('prune_vocab.py', prunePy);
  zip.file('train_config.yaml', trainYaml);
  zip.file('run_train.py', runTrainPy);
  zip.file('benchmark_prompts.jsonl', benchJsonl + '\n');
  zip.file('README.md', readme);

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `llm-specialist-${params.mode}-${params.model.id}.zip`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
