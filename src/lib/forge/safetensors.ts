import { TensorInfo, ModelArchitecture } from './types';

export function exportSafetensors(arch: ModelArchitecture, tensors: TensorInfo[]): Blob {
  const header: Record<string, any> = {
    "__metadata__": {
      "format": "pt",
      "architecture": arch.architecture,
      "quantization": arch.exportConfig.quantization,
      "vocab_source": arch.vocabSource || 'unknown',
      "alignment": arch.exportConfig.alignment.toString()
    }
  };

  let currentOffset = 0;
  const tensorBuffers: ArrayBuffer[] = [];
  const alignment = arch.exportConfig.alignment;

  for (const tensor of tensors) {
    const buffer = tensor.data.buffer;
    
    // Apply alignment padding before tensor data
    const paddingNeeded = (alignment - (currentOffset % alignment)) % alignment;
    if (paddingNeeded > 0) {
      tensorBuffers.push(new ArrayBuffer(paddingNeeded));
      currentOffset += paddingNeeded;
    }

    header[tensor.name] = {
      // Safetensors dtype mapping: F32, F16, I8 etc.
      // For simulation we use the actual dtype from tensorinfo
      dtype: tensor.dtype === 'Q4_K_M' ? 'I8' : tensor.dtype,
      shape: tensor.shape,
      data_offsets: [currentOffset, currentOffset + buffer.byteLength]
    };
    currentOffset += buffer.byteLength;
    tensorBuffers.push(buffer);
  }

  const headerString = JSON.stringify(header);
  const headerBytes = new TextEncoder().encode(headerString);
  
  // Header itself must be padded so that (header + 8-byte length) is aligned
  // Total header size = 8 (for length) + headerBytes.length
  // (8 + len) % 8 should be 0, so len % 8 should be 0.
  const paddingSize = (8 - (headerBytes.length % 8)) % 8;
  const paddedHeaderBytes = new Uint8Array(headerBytes.length + paddingSize);
  paddedHeaderBytes.set(headerBytes);
  // Fill padding with spaces (0x20)
  for (let i = 0; i < paddingSize; i++) {
    paddedHeaderBytes[headerBytes.length + i] = 0x20;
  }

  const headerLength = paddedHeaderBytes.length;
  const headerLengthBuffer = new ArrayBuffer(8);
  const headerLengthView = new DataView(headerLengthBuffer);
  headerLengthView.setBigUint64(0, BigInt(headerLength), true);

  return new Blob([headerLengthBuffer, paddedHeaderBytes, ...tensorBuffers], { type: 'application/octet-stream' });
}
