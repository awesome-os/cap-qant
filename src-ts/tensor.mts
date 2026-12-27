/**
 * @file src-ts/tensor.mts
 * @description Zero-copy tensor view over `ArrayBuffer` / `SharedArrayBuffer`.
 * Replaces Python/NumPy arrays and manual DLPack C bindings (ADR-0003/ADR-0006).
 *
 * Zero npm dependencies, zero `node:*` imports, erasableSyntaxOnly (.mts).
 */

export type QantDtype = 'f32' | 'f16' | 'f64' | 'i32';

export interface QantTensorView {
  readonly buffer: ArrayBufferLike;
  readonly byteOffset: number;
  readonly dtype: QantDtype;
  readonly shape: readonly number[];
  readonly strides: readonly number[];
  readonly length: number;
}

export function dtypeByteSize(dtype: QantDtype): number {
  switch (dtype) {
    case 'f64':
      return 8;
    case 'f32':
    case 'i32':
      return 4;
    case 'f16':
      return 2;
  }
}

export function computeRowMajorStrides(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i -= 1) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

export function elementCount(shape: readonly number[]): number {
  if (shape.length === 0) return 0;
  let total = 1;
  for (const dim of shape) {
    if (!Number.isInteger(dim) || dim < 0) {
      throw new Error(`Invalid tensor dimension: ${dim}`);
    }
    total *= dim;
  }
  return total;
}

export function createTensorView(
  buffer: ArrayBufferLike,
  shape: readonly number[],
  dtype: QantDtype = 'f32',
  byteOffset = 0,
): QantTensorView {
  const length = elementCount(shape);
  const required = byteOffset + length * dtypeByteSize(dtype);
  if (required > buffer.byteLength) {
    throw new RangeError(
      `Tensor view exceeds buffer bounds (need ${required}B, have ${buffer.byteLength}B).`,
    );
  }
  return {
    buffer,
    byteOffset,
    dtype,
    shape: [...shape],
    strides: computeRowMajorStrides(shape),
    length,
  };
}

export function createFloat32Tensor(
  shape: readonly number[],
  initial?: ArrayLike<number>,
  shared = false,
): QantTensorView {
  const count = elementCount(shape);
  const byteLength = count * 4;
  const buffer: ArrayBufferLike = shared
    ? new SharedArrayBuffer(byteLength)
    : new ArrayBuffer(byteLength);
  const f32 = new Float32Array(buffer);
  if (initial) {
    if (initial.length !== count) {
      throw new Error(`Initial length ${initial.length} does not match shape count ${count}.`);
    }
    f32.set(initial);
  }
  return createTensorView(buffer, shape, 'f32', 0);
}

export function asFloat32Array(view: QantTensorView): Float32Array {
  if (view.dtype !== 'f32') {
    throw new Error(`Expected f32 tensor, got ${view.dtype}.`);
  }
  return new Float32Array(view.buffer, view.byteOffset, view.length);
}
