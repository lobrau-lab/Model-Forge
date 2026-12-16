import { ModelArchitecture, TensorInfo } from './types';
import { getEffectiveFamilyName, getEffectiveHeadDim } from './generator';

export enum GGUFValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

export enum GGMLType {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  Q4_K = 12,
  IQ4_NL = 20,
  BF16 = 30,
}

function mapDtypeToGGML(dtype: TensorInfo['dtype']): GGMLType {
  switch (dtype) {
    case 'F32':
      return GGMLType.F32;
    case 'F16':
      return GGMLType.F16;
    case 'BF16':
      return GGMLType.BF16;
    case 'Q8_0':
      return GGMLType.Q8_0;
    case 'Q4_0':
      return GGMLType.Q4_0;
    case 'Q4_K_M':
      return GGMLType.Q4_K;
    case 'IQ4_NL':
      return GGMLType.IQ4_NL;
    default:
      return GGMLType.F32;
  }
}

function mapQuantToFileType(quant: ModelArchitecture['exportConfig']['quantization']): number {
  switch (quant) {
    case 'F32':
      return 0;
    case 'F16':
      return 1;
    case 'Q4_0':
      return 2;
    case 'Q8_0':
      return 7;
    case 'Q4_K_M':
      return 15;
    case 'IQ4_NL':
      return 25;
    case 'BF16':
      return 32;
  }
}

function mapTokenizerModel(vocabSource?: ModelArchitecture['vocabSource']): string {
  switch (vocabSource) {
    case 'qwen-bpe':
    case 'gpt2-default':
    case 'llama3-tiktoken':
      return 'gpt2';
    case 'bert-wordpiece':
      return 'bert';
    default:
      return 'llama';
  }
}

export function exportGGUF(architecture: ModelArchitecture, tensors: TensorInfo[]): Blob {
  const headerChunks: ArrayBuffer[] = [];
  const encoder = new TextEncoder();
  const alignment = Math.max(1, architecture.exportConfig.alignment || 32);

  function pushBytes(buf: ArrayBuffer) {
    headerChunks.push(buf);
  }

  function writeString(s: string) {
    const bytes = encoder.encode(s);
    const len = new ArrayBuffer(8);
    new DataView(len).setBigUint64(0, BigInt(bytes.length), true);
    pushBytes(len);
    pushBytes(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  }

  const archPrefix =
    architecture.architecture === 'moe'
      ? 'llama'
      : architecture.architecture === 'deepseek-mla'
        ? 'deepseek2'
        : architecture.architecture === 'qwen3' && (architecture.numExperts || 0) > 1
          ? 'qwen3moe'
          : getEffectiveFamilyName(architecture);

  const kvHeads = architecture.numKVHeads || architecture.numHeads;
  const headDim = getEffectiveHeadDim(architecture);

  const metadata: Record<string, { type: GGUFValueType; value: string | number | boolean }> = {
    'general.architecture': { type: GGUFValueType.STRING, value: archPrefix },
    'general.name': { type: GGUFValueType.STRING, value: architecture.name },
    'general.quantization_version': { type: GGUFValueType.UINT32, value: 2 },
    'general.alignment': { type: GGUFValueType.UINT32, value: alignment },
    'general.file_type': {
      type: GGUFValueType.UINT32,
      value: mapQuantToFileType(architecture.exportConfig.quantization),
    },
    'general.activation': {
      type: GGUFValueType.STRING,
      value:
        architecture.blueprint?.layers.find((l) => l.activation && l.activation !== 'none')?.activation ||
        architecture.activation ||
        'swiglu',
    },
    'tokenizer.ggml.model': {
      type: GGUFValueType.STRING,
      value: mapTokenizerModel(architecture.vocabSource),
    },
    'tokenizer.ggml.tokens_source': {
      type: GGUFValueType.STRING,
      value: architecture.vocabSource || 'llama-default',
    },
    [`${archPrefix}.vocab_size`]: { type: GGUFValueType.UINT32, value: architecture.vocabSize },
    [`${archPrefix}.context_length`]: { type: GGUFValueType.UINT32, value: architecture.maxPositionEmbeddings },
    [`${archPrefix}.embedding_length`]: { type: GGUFValueType.UINT32, value: architecture.hiddenSize },
    [`${archPrefix}.block_count`]: { type: GGUFValueType.UINT32, value: architecture.numLayers },
    [`${archPrefix}.feed_forward_length`]: { type: GGUFValueType.UINT32, value: architecture.intermediateSize },
    [`${archPrefix}.attention.head_count`]: { type: GGUFValueType.UINT32, value: architecture.numHeads },
    [`${archPrefix}.attention.head_count_kv`]: { type: GGUFValueType.UINT32, value: kvHeads },
    [`${archPrefix}.attention.key_length`]: { type: GGUFValueType.UINT32, value: headDim },
    [`${archPrefix}.attention.value_length`]: { type: GGUFValueType.UINT32, value: headDim },
    [`${archPrefix}.attention.layer_norm_rms_epsilon`]: {
      type: GGUFValueType.FLOAT32,
      value: architecture.rmsNormEps ?? 1e-5,
    },
    [`${archPrefix}.rope.dimension_count`]: { type: GGUFValueType.UINT32, value: headDim },
    [`${archPrefix}.rope.freq_base`]: {
      type: GGUFValueType.FLOAT32,
      value: architecture.ropeTheta ?? 10000,
    },
  };

  if (architecture.positionalEncoding) {
    metadata[`${archPrefix}.positional_encoding`] = {
      type: GGUFValueType.STRING,
      value: architecture.positionalEncoding,
    };
  }
  if (architecture.useQKNorm || architecture.architecture === 'qwen3') {
    metadata[`${archPrefix}.attention.qk_norm`] = { type: GGUFValueType.BOOL, value: true };
  }
  if (architecture.slidingWindow && architecture.slidingWindow > 0) {
    metadata[`${archPrefix}.attention.sliding_window`] = {
      type: GGUFValueType.UINT32,
      value: architecture.slidingWindow,
    };
  }
  if (architecture.numExperts && architecture.numExperts > 1) {
    metadata[`${archPrefix}.expert_count`] = { type: GGUFValueType.UINT32, value: architecture.numExperts };
    metadata[`${archPrefix}.expert_used_count`] = {
      type: GGUFValueType.UINT32,
      value: architecture.expertsPerToken || 2,
    };
    if (architecture.numSharedExperts) {
      metadata[`${archPrefix}.expert_shared_count`] = {
        type: GGUFValueType.UINT32,
        value: architecture.numSharedExperts,
      };
    }
  }
  if (architecture.architecture === 'deepseek-mla') {
    metadata[`${archPrefix}.attention.kv_lora_rank`] = {
      type: GGUFValueType.UINT32,
      value: architecture.kvLoraRank || 64,
    };
    metadata[`${archPrefix}.attention.q_lora_rank`] = {
      type: GGUFValueType.UINT32,
      value: architecture.qLoraRank || 96,
    };
  }
  if (architecture.architecture === 'mamba' || architecture.architecture === 'hybrid-deltanet') {
    metadata[`${archPrefix}.ssm.state_size`] = {
      type: GGUFValueType.UINT32,
      value: architecture.ssmStateSize || 16,
    };
    metadata[`${archPrefix}.ssm.conv_kernel`] = {
      type: GGUFValueType.UINT32,
      value: architecture.convKernelSize || 4,
    };
  }
  if (architecture.architecture === 'hybrid-deltanet') {
    metadata[`${archPrefix}.hybrid_deltanet_ratio`] = {
      type: GGUFValueType.UINT32,
      value: architecture.hybridRatio ?? 3,
    };
  }
  if (architecture.mtpHeads && architecture.mtpHeads > 0) {
    metadata[`${archPrefix}.mtp_heads`] = {
      type: GGUFValueType.UINT32,
      value: architecture.mtpHeads,
    };
  }
  if (architecture.depthLoops && architecture.depthLoops > 1) {
    metadata[`${archPrefix}.recursive_depth_loops`] = {
      type: GGUFValueType.UINT32,
      value: architecture.depthLoops,
    };
  }

  // Inject user-authored custom experimental metadata KVs
  if (architecture.architecture === 'custom' && architecture.blueprint?.customMetadata) {
    for (const entry of architecture.blueprint.customMetadata) {
      const k = entry.key.trim();
      if (!k) continue;
      if (entry.type === 'number') {
        const num = Number(entry.value);
        metadata[k] = Number.isInteger(num) && num >= 0
          ? { type: GGUFValueType.UINT32, value: num }
          : { type: GGUFValueType.FLOAT32, value: Number.isFinite(num) ? num : 0 };
      } else if (entry.type === 'boolean') {
        metadata[k] = { type: GGUFValueType.BOOL, value: entry.value.toLowerCase() === 'true' };
      } else {
        metadata[k] = { type: GGUFValueType.STRING, value: entry.value };
      }
    }
  }

  const header = new ArrayBuffer(24);
  const headerView = new DataView(header);
  headerView.setUint32(0, 0x46554747, true); // 'GGUF'
  headerView.setUint32(4, 3, true); // Version 3
  headerView.setBigUint64(8, BigInt(tensors.length), true);
  headerView.setBigUint64(16, BigInt(Object.keys(metadata).length), true);
  pushBytes(header);

  for (const [key, item] of Object.entries(metadata)) {
    writeString(key);
    const typeBuf = new ArrayBuffer(4);
    new DataView(typeBuf).setUint32(0, item.type, true);
    pushBytes(typeBuf);

    if (item.type === GGUFValueType.STRING) {
      writeString(String(item.value));
    } else if (item.type === GGUFValueType.UINT32) {
      const valBuf = new ArrayBuffer(4);
      new DataView(valBuf).setUint32(0, Number(item.value), true);
      pushBytes(valBuf);
    } else if (item.type === GGUFValueType.FLOAT32) {
      const valBuf = new ArrayBuffer(4);
      new DataView(valBuf).setFloat32(0, Number(item.value), true);
      pushBytes(valBuf);
    } else if (item.type === GGUFValueType.BOOL) {
      const valBuf = new ArrayBuffer(1);
      new DataView(valBuf).setUint8(0, item.value ? 1 : 0);
      pushBytes(valBuf);
    }
  }

  let currentOffset = 0n;
  const tensorDataChunks: ArrayBuffer[] = [];

  for (const tensor of tensors) {
    writeString(tensor.name);

    const nDimsBuf = new ArrayBuffer(4);
    new DataView(nDimsBuf).setUint32(0, tensor.shape.length, true);
    pushBytes(nDimsBuf);

    const dimsBuf = new ArrayBuffer(tensor.shape.length * 8);
    const dimsView = new DataView(dimsBuf);
    for (let i = 0; i < tensor.shape.length; i++) {
      const dim = tensor.shape[tensor.shape.length - 1 - i];
      dimsView.setBigUint64(i * 8, BigInt(dim), true);
    }
    pushBytes(dimsBuf);

    const typeBuf = new ArrayBuffer(4);
    new DataView(typeBuf).setUint32(0, mapDtypeToGGML(tensor.dtype), true);
    pushBytes(typeBuf);

    const offsetBuf = new ArrayBuffer(8);
    new DataView(offsetBuf).setBigUint64(0, currentOffset, true);
    pushBytes(offsetBuf);

    const rawBuffer = tensor.data.buffer.slice(
      tensor.data.byteOffset,
      tensor.data.byteOffset + tensor.data.byteLength
    );
    tensorDataChunks.push(rawBuffer);
    currentOffset += BigInt(rawBuffer.byteLength);

    const padding = (alignment - (rawBuffer.byteLength % alignment)) % alignment;
    if (padding > 0) {
      tensorDataChunks.push(new ArrayBuffer(padding));
      currentOffset += BigInt(padding);
    }
  }

  const headerTotalBytes = headerChunks.reduce((acc, buf) => acc + buf.byteLength, 0);
  const headerPadding = (alignment - (headerTotalBytes % alignment)) % alignment;
  if (headerPadding > 0) {
    headerChunks.push(new ArrayBuffer(headerPadding));
  }

  return new Blob([...headerChunks, ...tensorDataChunks], { type: 'application/octet-stream' });
}
