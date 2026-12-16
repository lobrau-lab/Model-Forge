import { InspectedFileReport } from './types';
import { GGMLType, GGUFValueType } from './gguf';

const GGML_TYPE_NAMES: Record<number, string> = {
  [GGMLType.F32]: 'F32',
  [GGMLType.F16]: 'F16',
  [GGMLType.Q4_0]: 'Q4_0',
  3: 'Q4_1',
  6: 'Q5_0',
  7: 'Q5_1',
  [GGMLType.Q8_0]: 'Q8_0',
  9: 'Q8_1',
  10: 'Q2_K',
  11: 'Q3_K',
  [GGMLType.Q4_K]: 'Q4_K',
  13: 'Q5_K',
  14: 'Q6_K',
  [GGMLType.IQ4_NL]: 'IQ4_NL',
  [GGMLType.BF16]: 'BF16',
};

export async function computeSha256(blob: Blob): Promise<string> {
  // Hash first 64MB max to avoid blocking browser on multi-GB external files
  const slice = blob.size > 64 * 1024 * 1024 ? blob.slice(0, 64 * 1024 * 1024) : blob;
  const buf = await slice.arrayBuffer();
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

/**
 * Inspects a .gguf or .safetensors Blob/File by parsing its real binary header.
 */
export async function inspectModelBinary(
  file: Blob,
  filename: string
): Promise<InspectedFileReport> {
  const issues: string[] = [];
  const headerSliceSize = Math.min(file.size, 8 * 1024 * 1024);
  const buffer = await file.slice(0, headerSliceSize).arrayBuffer();
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const decoder = new TextDecoder();

  if (buffer.byteLength < 8) {
    return {
      filename,
      format: 'UNKNOWN',
      fileSizeBytes: file.size,
      tensorCount: 0,
      totalParams: 0,
      metadata: {},
      tensors: [],
      valid: false,
      issues: ['File is smaller than 8 bytes and cannot be a valid model binary.'],
    };
  }

  const magic = view.getUint32(0, true);
  let sha256: string | undefined;
  try {
    if (file.size <= 64 * 1024 * 1024) {
      sha256 = await computeSha256(file);
    }
  } catch {
    // subtle crypto unavailable in non-secure context
  }

  // GGUF magic: 'GGUF' = 0x46554747
  if (magic === 0x46554747) {
    try {
      const version = view.getUint32(4, true);
      const tensorCount = Number(view.getBigUint64(8, true));
      const kvCount = Number(view.getBigUint64(16, true));
      let offset = 24;

      const readString = (): string => {
        const len = Number(view.getBigUint64(offset, true));
        offset += 8;
        const str = decoder.decode(bytes.subarray(offset, offset + len));
        offset += len;
        return str;
      };

      const readValue = (type: number): string | number | boolean => {
        switch (type) {
          case GGUFValueType.UINT8: {
            const v = view.getUint8(offset);
            offset += 1;
            return v;
          }
          case GGUFValueType.INT8: {
            const v = view.getInt8(offset);
            offset += 1;
            return v;
          }
          case GGUFValueType.UINT16: {
            const v = view.getUint16(offset, true);
            offset += 2;
            return v;
          }
          case GGUFValueType.INT16: {
            const v = view.getInt16(offset, true);
            offset += 2;
            return v;
          }
          case GGUFValueType.UINT32: {
            const v = view.getUint32(offset, true);
            offset += 4;
            return v;
          }
          case GGUFValueType.INT32: {
            const v = view.getInt32(offset, true);
            offset += 4;
            return v;
          }
          case GGUFValueType.FLOAT32: {
            const v = view.getFloat32(offset, true);
            offset += 4;
            return Number(v.toPrecision(6));
          }
          case GGUFValueType.BOOL: {
            const v = view.getUint8(offset) !== 0;
            offset += 1;
            return v;
          }
          case GGUFValueType.STRING:
            return readString();
          case GGUFValueType.UINT64: {
            const v = Number(view.getBigUint64(offset, true));
            offset += 8;
            return v;
          }
          case GGUFValueType.INT64: {
            const v = Number(view.getBigInt64(offset, true));
            offset += 8;
            return v;
          }
          case GGUFValueType.FLOAT64: {
            const v = view.getFloat64(offset, true);
            offset += 8;
            return v;
          }
          case GGUFValueType.ARRAY: {
            const elemType = view.getUint32(offset, true);
            offset += 4;
            const arrLen = Number(view.getBigUint64(offset, true));
            offset += 8;
            const previewLimit = Math.min(arrLen, 3);
            const sample: string[] = [];
            for (let i = 0; i < arrLen; i++) {
              const item = readValue(elemType);
              if (i < previewLimit) sample.push(String(item));
            }
            return `[Array(${arrLen}): ${sample.join(', ')}${arrLen > previewLimit ? ', ...' : ''}]`;
          }
          default:
            throw new Error(`Unsupported GGUF metadata type ${type}`);
        }
      };

      const metadata: Record<string, string | number | boolean> = {};
      for (let i = 0; i < kvCount; i++) {
        const key = readString();
        const valType = view.getUint32(offset, true);
        offset += 4;
        metadata[key] = readValue(valType);
      }

      const alignment = Number(metadata['general.alignment'] || 32);
      const tensors: InspectedFileReport['tensors'] = [];
      let totalParams = 0;

      for (let i = 0; i < tensorCount; i++) {
        const name = readString();
        const nDims = view.getUint32(offset, true);
        offset += 4;
        const dims: number[] = [];
        for (let d = 0; d < nDims; d++) {
          dims.push(Number(view.getBigUint64(offset, true)));
          offset += 8;
        }
        // Display in row-major order (reverse of GGUF ne[])
        const shape = [...dims].reverse();
        const ggmlType = view.getUint32(offset, true);
        offset += 4;
        const tensorOffset = Number(view.getBigUint64(offset, true));
        offset += 8;

        const elemCount = shape.reduce((a, b) => a * b, 1);
        totalParams += elemCount;

        const aligned = tensorOffset % alignment === 0;
        if (!aligned) {
          issues.push(`Tensor "${name}" offset (${tensorOffset}) is not aligned to ${alignment}B.`);
        }

        tensors.push({
          name,
          dtype: GGML_TYPE_NAMES[ggmlType] || `GGML_${ggmlType}`,
          shape,
          offset: tensorOffset,
          aligned,
        });
      }

      if (version !== 3 && version !== 2) {
        issues.push(`Unexpected GGUF version ${version} (expected 2 or 3).`);
      }

      return {
        filename,
        format: 'GGUF',
        fileSizeBytes: file.size,
        version,
        alignment,
        tensorCount,
        totalParams,
        metadata,
        tensors,
        sha256,
        valid: issues.length === 0,
        issues,
      };
    } catch (err) {
      return {
        filename,
        format: 'GGUF',
        fileSizeBytes: file.size,
        tensorCount: 0,
        totalParams: 0,
        metadata: {},
        tensors: [],
        sha256,
        valid: false,
        issues: [`GGUF header parse error: ${err instanceof Error ? err.message : 'Invalid binary layout'}`],
      };
    }
  }

  // Try Safetensors: 8-byte little-endian JSON header length followed by '{'
  try {
    const headerLen = Number(view.getBigUint64(0, true));
    if (headerLen > 0 && headerLen <= headerSliceSize - 8 && bytes[8] === 0x7b) {
      const headerJsonStr = decoder.decode(bytes.subarray(8, 8 + headerLen));
      const headerObj = JSON.parse(headerJsonStr) as Record<string, any>;
      const rawMeta = (headerObj.__metadata__ || {}) as Record<string, string>;
      const alignment = Number(rawMeta.alignment || 8);

      const tensors: InspectedFileReport['tensors'] = [];
      let totalParams = 0;

      for (const [name, entry] of Object.entries(headerObj)) {
        if (name === '__metadata__') continue;
        const shape: number[] = Array.isArray(entry.shape) ? entry.shape : [];
        const offsets: [number, number] = Array.isArray(entry.data_offsets)
          ? entry.data_offsets
          : [0, 0];
        const byteLength = offsets[1] - offsets[0];
        const elemCount = shape.reduce((a, b) => a * b, 1);
        totalParams += elemCount;

        const aligned = offsets[0] % alignment === 0;
        if (offsets[1] + 8 + headerLen > file.size) {
          issues.push(`Tensor "${name}" data_offsets exceed file bounds.`);
        }

        tensors.push({
          name,
          dtype: String(entry.dtype || 'UNKNOWN'),
          shape,
          offset: offsets[0],
          byteLength,
          aligned,
        });
      }

      if ((8 + headerLen) % 8 !== 0) {
        issues.push('Safetensors JSON header length is not 8-byte aligned.');
      }

      return {
        filename,
        format: 'SAFETENSORS',
        fileSizeBytes: file.size,
        alignment,
        tensorCount: tensors.length,
        totalParams,
        metadata: rawMeta,
        tensors,
        sha256,
        valid: issues.length === 0,
        issues,
      };
    }
  } catch (err) {
    issues.push(`Safetensors parse error: ${err instanceof Error ? err.message : 'Invalid JSON header'}`);
  }

  return {
    filename,
    format: 'UNKNOWN',
    fileSizeBytes: file.size,
    tensorCount: 0,
    totalParams: 0,
    metadata: {},
    tensors: [],
    sha256,
    valid: false,
    issues: issues.length > 0 ? issues : ['Unrecognized binary header. Drop a valid .gguf or .safetensors file.'],
  };
}
