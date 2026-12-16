import { TensorInfo, ModelArchitecture } from './types';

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

export function exportGGUF(architecture: ModelArchitecture, tensors: TensorInfo[]): Blob {
  const chunks: ArrayBuffer[] = [];
  const encoder = new TextEncoder();

  function writeString(s: string) {
    const bytes = encoder.encode(s);
    const len = new ArrayBuffer(8);
    new DataView(len).setBigUint64(0, BigInt(bytes.length), true);
    chunks.push(len);
    chunks.push(bytes.buffer);
  }

  // 1. Magic & Version
  const header = new ArrayBuffer(16);
  const headerView = new DataView(header);
  headerView.setUint32(0, 0x46554747, true); // 'GGUF'
  headerView.setUint32(4, 3, true); // Version 3
  headerView.setBigUint64(8, BigInt(tensors.length), true); // Tensor Count
  chunks.push(header);

  // 2. Metadata KV Pairs
  const metadata: Record<string, { type: GGUFValueType, value: any }> = {
    "general.architecture": { type: GGUFValueType.STRING, value: architecture.architecture },
    "general.name": { type: GGUFValueType.STRING, value: architecture.name },
    "general.quantization_version": { type: GGUFValueType.UINT32, value: 2 },
    "general.alignment": { type: GGUFValueType.UINT32, value: architecture.exportConfig.alignment },
    "tokenizer.ggml.tokens_source": { type: GGUFValueType.STRING, value: architecture.vocabSource || 'unknown' },
    "general.activation": { 
      type: GGUFValueType.STRING, 
      value: architecture.blueprint?.layers.find(l => l.activation)?.activation || 'none' 
    },
    "general.file_type": { 
      type: GGUFValueType.UINT32, 
      value: architecture.exportConfig.quantization === 'F32' ? 0 : 
             architecture.exportConfig.quantization === 'F16' ? 1 : 
             architecture.exportConfig.quantization === 'Q8_0' ? 7 : 15 
    },
    [`${architecture.architecture}.context_length`]: { type: GGUFValueType.UINT32, value: architecture.maxPositionEmbeddings },
    [`${architecture.architecture}.embedding_length`]: { type: GGUFValueType.UINT32, value: architecture.hiddenSize },
    [`${architecture.architecture}.block_count`]: { type: GGUFValueType.UINT32, value: architecture.numLayers },
    [`${architecture.architecture}.feed_forward_length`]: { type: GGUFValueType.UINT32, value: architecture.intermediateSize },
    [`${architecture.architecture}.attention.head_count`]: { type: GGUFValueType.UINT32, value: architecture.numHeads },
  };

  const kvCount = new ArrayBuffer(8);
  new DataView(kvCount).setBigUint64(0, BigInt(Object.keys(metadata).length), true);
  chunks.push(kvCount);

  for (const [key, item] of Object.entries(metadata)) {
    writeString(key);
    const typeBuf = new ArrayBuffer(4);
    new DataView(typeBuf).setUint32(0, item.type, true);
    chunks.push(typeBuf);

    if (item.type === GGUFValueType.STRING) {
      writeString(item.value);
    } else if (item.type === GGUFValueType.UINT32) {
      const valBuf = new ArrayBuffer(4);
      new DataView(valBuf).setUint32(0, item.value, true);
      chunks.push(valBuf);
    }
  }

  // 3. Tensor Infos
  let currentOffset = 0n;
  const tensorDataChunks: ArrayBuffer[] = [];

  for (const tensor of tensors) {
    writeString(tensor.name);
    
    const nDimsBuf = new ArrayBuffer(4);
    new DataView(nDimsBuf).setUint32(0, tensor.shape.length, true);
    chunks.push(nDimsBuf);

    const dimsBuf = new ArrayBuffer(tensor.shape.length * 8);
    const dimsView = new DataView(dimsBuf);
    for (let i = 0; i < tensor.shape.length; i++) {
      dimsView.setBigUint64(i * 8, BigInt(tensor.shape[i]), true);
    }
    chunks.push(dimsBuf);

    const typeBuf = new ArrayBuffer(4);
    new DataView(typeBuf).setUint32(0, 0, true); // GGML_TYPE_F32 = 0
    chunks.push(typeBuf);

    const offsetBuf = new ArrayBuffer(8);
    new DataView(offsetBuf).setBigUint64(0, currentOffset, true);
    chunks.push(offsetBuf);

    const data = tensor.data.buffer;
    tensorDataChunks.push(data);
    currentOffset += BigInt(data.byteLength);
    
    // Alignment padding based on configuration
    const alignment = architecture.exportConfig.alignment;
    const padding = (alignment - (data.byteLength % alignment)) % alignment;
    if (padding > 0) {
      const padBuf = new ArrayBuffer(padding);
      tensorDataChunks.push(padBuf);
      currentOffset += BigInt(padding);
    }
  }

  // GGUF requires data to be aligned after the header/metadata/tensor-info block
  // For simplicity, we'll just append them. Real GGUF has an alignment field.

  return new Blob([...chunks, ...tensorDataChunks], { type: 'application/octet-stream' });
}
