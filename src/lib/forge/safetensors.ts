import { ModelArchitecture, TensorInfo } from './types';
import { getEffectiveFamilyName, getEffectiveHeadDim } from './generator';

export interface SafetensorsShard {
  filename: string;
  blob: Blob;
  tensorNames: string[];
  byteLength: number;
}

export interface SafetensorsExportResult {
  shards: SafetensorsShard[];
  indexJson?: string;
}

function toSafetensorsEntry(tensor: TensorInfo): {
  dtype: string;
  shape: number[];
  buffer: ArrayBuffer;
} {
  const rawBuffer = tensor.data.buffer.slice(
    tensor.data.byteOffset,
    tensor.data.byteOffset + tensor.data.byteLength
  );

  switch (tensor.dtype) {
    case 'F32':
      return { dtype: 'F32', shape: tensor.shape, buffer: rawBuffer };
    case 'F16':
      return { dtype: 'F16', shape: tensor.shape, buffer: rawBuffer };
    case 'BF16':
      return { dtype: 'BF16', shape: tensor.shape, buffer: rawBuffer };
    case 'Q8_0':
    case 'Q4_0':
    case 'Q4_K_M':
    case 'IQ4_NL':
      return { dtype: 'U8', shape: [rawBuffer.byteLength], buffer: rawBuffer };
    default:
      return { dtype: tensor.dtype, shape: tensor.shape, buffer: rawBuffer };
  }
}

function packSingleSafetensors(arch: ModelArchitecture, tensors: TensorInfo[]): Blob {
  const metadataMap: Record<string, string> = {
    format: 'pt',
    architecture: getEffectiveFamilyName(arch),
    model_name: arch.name,
    quantization: arch.exportConfig.quantization,
    vocab_source: arch.vocabSource || 'llama-default',
    alignment: String(arch.exportConfig.alignment),
    seed: String(arch.seed ?? 42),
  };

  if (arch.architecture === 'custom' && arch.blueprint?.customMetadata) {
    for (const entry of arch.blueprint.customMetadata) {
      if (entry.key.trim()) {
        metadataMap[entry.key.trim()] = entry.value;
      }
    }
  }

  const header: Record<string, unknown> = {
    __metadata__: metadataMap,
  };

  let currentOffset = 0;
  const tensorBuffers: ArrayBuffer[] = [];
  const alignment = Math.max(1, arch.exportConfig.alignment || 8);

  for (const tensor of tensors) {
    const entry = toSafetensorsEntry(tensor);

    const paddingNeeded = (alignment - (currentOffset % alignment)) % alignment;
    if (paddingNeeded > 0) {
      tensorBuffers.push(new ArrayBuffer(paddingNeeded));
      currentOffset += paddingNeeded;
    }

    header[tensor.name] = {
      dtype: entry.dtype,
      shape: entry.shape,
      data_offsets: [currentOffset, currentOffset + entry.buffer.byteLength],
    };

    currentOffset += entry.buffer.byteLength;
    tensorBuffers.push(entry.buffer);
  }

  const headerString = JSON.stringify(header);
  const headerBytes = new TextEncoder().encode(headerString);
  const paddingSize = (8 - (headerBytes.length % 8)) % 8;
  const paddedHeaderBytes = new Uint8Array(headerBytes.length + paddingSize);
  paddedHeaderBytes.set(headerBytes);
  for (let i = 0; i < paddingSize; i++) {
    paddedHeaderBytes[headerBytes.length + i] = 0x20;
  }

  const headerLengthBuffer = new ArrayBuffer(8);
  new DataView(headerLengthBuffer).setBigUint64(0, BigInt(paddedHeaderBytes.length), true);

  return new Blob([headerLengthBuffer, paddedHeaderBytes, ...tensorBuffers], {
    type: 'application/octet-stream',
  });
}

export function exportSafetensors(arch: ModelArchitecture, tensors: TensorInfo[]): Blob {
  return packSingleSafetensors(arch, tensors);
}

export function exportShardedSafetensors(
  arch: ModelArchitecture,
  tensors: TensorInfo[]
): SafetensorsExportResult {
  const maxBytes = arch.exportConfig.maxShardSizeMB
    ? arch.exportConfig.maxShardSizeMB * 1024 * 1024
    : arch.exportConfig.maxShardSize
      ? arch.exportConfig.maxShardSize * 1024 * 1024 * 1024
      : Infinity;

  const groups: TensorInfo[][] = [];
  let currentGroup: TensorInfo[] = [];
  let currentBytes = 0;

  for (const t of tensors) {
    if (currentGroup.length > 0 && currentBytes + t.byteLength > maxBytes) {
      groups.push(currentGroup);
      currentGroup = [];
      currentBytes = 0;
    }
    currentGroup.push(t);
    currentBytes += t.byteLength;
  }
  if (currentGroup.length > 0) {
    groups.push(currentGroup);
  }

  if (groups.length <= 1) {
    const blob = packSingleSafetensors(arch, tensors);
    return {
      shards: [
        {
          filename: `${arch.name}.safetensors`,
          blob,
          tensorNames: tensors.map((t) => t.name),
          byteLength: blob.size,
        },
      ],
    };
  }

  const totalCount = String(groups.length).padStart(5, '0');
  const weightMap: Record<string, string> = {};
  let totalSize = 0;

  const shards: SafetensorsShard[] = groups.map((group, idx) => {
    const shardNum = String(idx + 1).padStart(5, '0');
    const filename = `${arch.name}-${shardNum}-of-${totalCount}.safetensors`;
    const blob = packSingleSafetensors(arch, group);
    for (const t of group) {
      weightMap[t.name] = filename;
      totalSize += t.byteLength;
    }
    return {
      filename,
      blob,
      tensorNames: group.map((t) => t.name),
      byteLength: blob.size,
    };
  });

  const indexJson = JSON.stringify(
    {
      metadata: {
        total_size: totalSize,
      },
      weight_map: weightMap,
    },
    null,
    2
  );

  return { shards, indexJson };
}

export function generateHuggingFaceConfig(arch: ModelArchitecture): string {
  const kvHeads = arch.numKVHeads || arch.numHeads;
  const headDim = getEffectiveHeadDim(arch);
  const torchDtype =
    arch.exportConfig.quantization === 'F16'
      ? 'float16'
      : arch.exportConfig.quantization === 'BF16'
        ? 'bfloat16'
        : 'float32';

  if (arch.architecture === 'hybrid-deltanet') {
    return JSON.stringify(
      {
        architectures: ['HydraDeltaNetForCausalLM'],
        model_type: 'hybrid_deltanet',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        num_attention_heads: arch.numHeads,
        num_key_value_heads: kvHeads,
        head_dim: headDim,
        intermediate_size: arch.intermediateSize,
        hybrid_deltanet_ratio: arch.hybridRatio ?? 3,
        conv_kernel: arch.convKernelSize || 4,
        qk_norm: arch.useQKNorm ?? true,
        num_nextn_predict_layers: arch.mtpHeads || 0,
        recursive_depth_loops: arch.depthLoops || 1,
        ...(arch.numExperts && arch.numExperts > 1
          ? {
              num_experts: arch.numExperts,
              num_experts_per_tok: arch.expertsPerToken || 4,
              num_shared_experts: arch.numSharedExperts || 0,
            }
          : {}),
        max_position_embeddings: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        rope_theta: arch.ropeTheta ?? 1000000,
        rms_norm_eps: arch.rmsNormEps ?? 1e-6,
        hidden_act: arch.activation || 'silu',
        tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
        torch_dtype: torchDtype,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'qwen2') {
    return JSON.stringify(
      {
        architectures: ['Qwen2ForCausalLM'],
        model_type: 'qwen2',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        num_attention_heads: arch.numHeads,
        num_key_value_heads: kvHeads,
        intermediate_size: arch.intermediateSize,
        max_position_embeddings: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        rope_theta: arch.ropeTheta ?? 1000000,
        rms_norm_eps: arch.rmsNormEps ?? 1e-6,
        attention_bias: arch.attentionBias ?? true,
        sliding_window: arch.slidingWindow || null,
        hidden_act: arch.activation || 'silu',
        tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
        torch_dtype: torchDtype,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'qwen3') {
    const isMoe = (arch.numExperts || 0) > 1;
    return JSON.stringify(
      {
        architectures: [isMoe ? 'Qwen3MoeForCausalLM' : 'Qwen3ForCausalLM'],
        model_type: isMoe ? 'qwen3_moe' : 'qwen3',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        num_attention_heads: arch.numHeads,
        num_key_value_heads: kvHeads,
        head_dim: headDim,
        intermediate_size: arch.intermediateSize,
        max_position_embeddings: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        rope_theta: arch.ropeTheta ?? 1000000,
        rms_norm_eps: arch.rmsNormEps ?? 1e-6,
        qk_norm: arch.useQKNorm ?? true,
        ...(isMoe
          ? {
              num_experts: arch.numExperts,
              num_experts_per_tok: arch.expertsPerToken || 2,
              num_shared_experts: arch.numSharedExperts || 0,
            }
          : {}),
        hidden_act: arch.activation || 'silu',
        tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
        torch_dtype: torchDtype,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'deepseek-mla') {
    return JSON.stringify(
      {
        architectures: ['DeepseekV3ForCausalLM'],
        model_type: 'deepseek_v3',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        num_attention_heads: arch.numHeads,
        num_key_value_heads: kvHeads,
        kv_lora_rank: arch.kvLoraRank || 64,
        q_lora_rank: arch.qLoraRank || 96,
        intermediate_size: arch.intermediateSize,
        n_routed_experts: arch.numExperts || 6,
        n_shared_experts: arch.numSharedExperts ?? 1,
        num_experts_per_tok: arch.expertsPerToken || 2,
        max_position_embeddings: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        rope_theta: arch.ropeTheta ?? 10000,
        rms_norm_eps: arch.rmsNormEps ?? 1e-6,
        hidden_act: arch.activation || 'silu',
        torch_dtype: torchDtype,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'mamba') {
    return JSON.stringify(
      {
        architectures: ['MambaForCausalLM'],
        model_type: 'mamba',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        intermediate_size: arch.intermediateSize,
        state_size: arch.ssmStateSize || 16,
        conv_kernel: arch.convKernelSize || 4,
        vocab_size: arch.vocabSize,
        layer_norm_epsilon: arch.rmsNormEps ?? 1e-5,
        hidden_act: arch.activation || 'silu',
        tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
        torch_dtype: torchDtype,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'gpt2') {
    return JSON.stringify(
      {
        architectures: ['GPT2LMHeadModel'],
        model_type: 'gpt2',
        n_embd: arch.hiddenSize,
        n_layer: arch.numLayers,
        n_head: arch.numHeads,
        n_inner: arch.intermediateSize,
        n_positions: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        activation_function: arch.activation || 'gelu_new',
        layer_norm_epsilon: arch.rmsNormEps ?? 1e-5,
        tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
        torch_dtype: torchDtype,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'bert') {
    return JSON.stringify(
      {
        architectures: ['BertModel'],
        model_type: 'bert',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        num_attention_heads: arch.numHeads,
        intermediate_size: arch.intermediateSize,
        max_position_embeddings: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        hidden_act: arch.activation || 'gelu',
        layer_norm_eps: arch.rmsNormEps ?? 1e-12,
        type_vocab_size: 2,
      },
      null,
      2
    );
  }

  if (arch.architecture === 'moe') {
    return JSON.stringify(
      {
        architectures: ['MixtralForCausalLM'],
        model_type: 'mixtral',
        hidden_size: arch.hiddenSize,
        num_hidden_layers: arch.numLayers,
        num_attention_heads: arch.numHeads,
        num_key_value_heads: kvHeads,
        intermediate_size: arch.intermediateSize,
        max_position_embeddings: arch.maxPositionEmbeddings,
        vocab_size: arch.vocabSize,
        num_local_experts: arch.numExperts || 4,
        num_experts_per_tok: arch.expertsPerToken || 2,
        rope_theta: arch.ropeTheta ?? 10000,
        rms_norm_eps: arch.rmsNormEps ?? 1e-5,
        hidden_act: arch.activation || 'silu',
        tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
      },
      null,
      2
    );
  }

  const familyName = getEffectiveFamilyName(arch);
  const customMetaObj = Object.fromEntries(
    (arch.blueprint?.customMetadata || [])
      .filter((m) => m.key.trim())
      .map((m) => [
        m.key.trim(),
        m.type === 'number' ? Number(m.value) : m.type === 'boolean' ? m.value === 'true' : m.value,
      ])
  );

  return JSON.stringify(
    {
      architectures: [
        arch.architecture === 'custom'
          ? `${familyName.replace(/(^|[-_])(\w)/g, (_, __, c) => c.toUpperCase())}ForCausalLM`
          : 'LlamaForCausalLM',
      ],
      model_type: familyName,
      hidden_size: arch.hiddenSize,
      num_hidden_layers: arch.numLayers,
      num_attention_heads: arch.numHeads,
      num_key_value_heads: kvHeads,
      head_dim: headDim,
      intermediate_size: arch.intermediateSize,
      max_position_embeddings: arch.maxPositionEmbeddings,
      vocab_size: arch.vocabSize,
      positional_encoding: arch.positionalEncoding || 'rope',
      norm_type: arch.normType || 'rmsnorm',
      rope_theta: arch.ropeTheta ?? 10000,
      rms_norm_eps: arch.rmsNormEps ?? 1e-5,
      hidden_act: arch.activation || 'silu',
      tie_word_embeddings: Boolean(arch.tieWordEmbeddings),
      torch_dtype: torchDtype,
      ...(arch.architecture === 'custom' && arch.blueprint
        ? {
            custom_dimensions: Object.fromEntries(
              (arch.blueprint.customDimensions || []).map((d) => [d.key, d.value])
            ),
            experimental_metadata: customMetaObj,
            custom_blueprint: arch.blueprint,
          }
        : {}),
    },
    null,
    2
  );
}
