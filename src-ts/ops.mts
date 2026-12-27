/**
 * @file src-ts/ops.mts
 * @description Pure zero-dependency TypeScript CPU reference implementations of
 * the core Q.ANT NPU operators (`bias`, `linear`, `elementwise`, `non_linear`,
 * `norm`, `pooling`, `dft`). Operates directly over zero-copy `QantTensorView`
 * buffers — zero Python, zero NumPy, zero Torch.
 */
import {
  asFloat32Array,
  asUint16Array,
  bf16ToF32,
  createBf16Tensor,
  createFloat32Tensor,
  f32ToBf16,
  type QantTensorView,
} from './tensor.mts';

export function biasAdd(input: QantTensorView, bias: QantTensorView): QantTensorView {
  const x = asFloat32Array(input);
  const b = asFloat32Array(bias);
  const cols = input.shape[input.shape.length - 1] ?? 0;
  if (b.length !== cols) {
    throw new Error(`Bias length ${b.length} does not match last dimension ${cols}.`);
  }
  const out = createFloat32Tensor(input.shape);
  const y = asFloat32Array(out);
  for (let i = 0; i < x.length; i += 1) {
    y[i] = x[i] + b[i % cols];
  }
  return out;
}

/** Row-major matrix multiply: [m, k] x [k, n] -> [m, n]. */
export function linear(input: QantTensorView, weight: QantTensorView): QantTensorView {
  if (input.shape.length !== 2 || weight.shape.length !== 2) {
    throw new Error('linear() expects 2D tensors [m, k] and [k, n].');
  }
  const [m, k] = input.shape;
  const [wk, n] = weight.shape;
  if (k !== wk) {
    throw new Error(`Inner dimension mismatch: ${k} !== ${wk}.`);
  }
  const a = asFloat32Array(input);
  const w = asFloat32Array(weight);
  const out = createFloat32Tensor([m, n]);
  const c = asFloat32Array(out);
  for (let i = 0; i < m; i += 1) {
    for (let j = 0; j < n; j += 1) {
      let sum = 0;
      for (let p = 0; p < k; p += 1) {
        sum += a[i * k + p] * w[p * n + j];
      }
      c[i * n + j] = sum;
    }
  }
  return out;
}

export function elementwiseAdd(aView: QantTensorView, bView: QantTensorView): QantTensorView {
  const a = asFloat32Array(aView);
  const b = asFloat32Array(bView);
  if (a.length !== b.length) throw new Error('elementwiseAdd length mismatch.');
  const out = createFloat32Tensor(aView.shape);
  const y = asFloat32Array(out);
  for (let i = 0; i < a.length; i += 1) y[i] = a[i] + b[i];
  return out;
}

export function elementwiseMul(aView: QantTensorView, bView: QantTensorView): QantTensorView {
  const a = asFloat32Array(aView);
  const b = asFloat32Array(bView);
  if (a.length !== b.length) throw new Error('elementwiseMul length mismatch.');
  const out = createFloat32Tensor(aView.shape);
  const y = asFloat32Array(out);
  for (let i = 0; i < a.length; i += 1) y[i] = a[i] * b[i];
  return out;
}

export function relu(input: QantTensorView): QantTensorView {
  const x = asFloat32Array(input);
  const out = createFloat32Tensor(input.shape);
  const y = asFloat32Array(out);
  for (let i = 0; i < x.length; i += 1) y[i] = x[i] > 0 ? x[i] : 0;
  return out;
}

export function layerNorm(input: QantTensorView, eps = 1e-5): QantTensorView {
  const x = asFloat32Array(input);
  const cols = input.shape[input.shape.length - 1] ?? 0;
  if (cols === 0) return createFloat32Tensor(input.shape);
  const rows = x.length / cols;
  const out = createFloat32Tensor(input.shape);
  const y = asFloat32Array(out);
  for (let r = 0; r < rows; r += 1) {
    const base = r * cols;
    let mean = 0;
    for (let c = 0; c < cols; c += 1) mean += x[base + c];
    mean /= cols;
    let variance = 0;
    for (let c = 0; c < cols; c += 1) {
      const d = x[base + c] - mean;
      variance += d * d;
    }
    variance /= cols;
    const invStd = 1 / Math.sqrt(variance + eps);
    for (let c = 0; c < cols; c += 1) {
      y[base + c] = (x[base + c] - mean) * invStd;
    }
  }
  return out;
}

/** 2D max pool with square stride=kernel over [h, w]. */
export function maxPool2d(input: QantTensorView, kernel = 2): QantTensorView {
  if (input.shape.length !== 2) throw new Error('maxPool2d() expects 2D [h, w] tensor.');
  const [h, w] = input.shape;
  const oh = Math.floor(h / kernel);
  const ow = Math.floor(w / kernel);
  const x = asFloat32Array(input);
  const out = createFloat32Tensor([oh, ow]);
  const y = asFloat32Array(out);
  for (let r = 0; r < oh; r += 1) {
    for (let c = 0; c < ow; c += 1) {
      let best = -Infinity;
      for (let dr = 0; dr < kernel; dr += 1) {
        for (let dc = 0; dc < kernel; dc += 1) {
          const val = x[(r * kernel + dr) * w + (c * kernel + dc)];
          if (val > best) best = val;
        }
      }
      y[r * ow + c] = best;
    }
  }
  return out;
}

/** Real-input 1D DFT returning interleaved [re, im] pairs of shape [n, 2]. */
export function dft1d(input: QantTensorView): QantTensorView {
  const x = asFloat32Array(input);
  const n = x.length;
  const out = createFloat32Tensor([n, 2]);
  const y = asFloat32Array(out);
  for (let k = 0; k < n; k += 1) {
    let re = 0;
    let im = 0;
    for (let t = 0; t < n; t += 1) {
      const angle = (-2 * Math.PI * k * t) / n;
      re += x[t] * Math.cos(angle);
      im += x[t] * Math.sin(angle);
    }
    y[k * 2] = re;
    y[k * 2 + 1] = im;
  }
  return out;
}

/**
 * Exact Gen2 photonic nonlinearity mirroring `qant_driver_scaled_periodic_nl_npu`:
 *   output[i] = cos(u[i]) * v[i]
 * Supports both `bf16` (native hardware dtype) and `f32`.
 */
export function scaledPeriodicNl(uView: QantTensorView, vView: QantTensorView): QantTensorView {
  if (uView.length !== vView.length) throw new Error('scaledPeriodicNl length mismatch.');
  if (uView.dtype === 'bf16' && vView.dtype === 'bf16') {
    const u = asUint16Array(uView);
    const v = asUint16Array(vView);
    const out = createBf16Tensor(uView.shape);
    const y = asUint16Array(out);
    for (let i = 0; i < u.length; i += 1) {
      y[i] = f32ToBf16(Math.cos(bf16ToF32(u[i])) * bf16ToF32(v[i]));
    }
    return out;
  }
  const u = asFloat32Array(uView);
  const v = asFloat32Array(vView);
  const out = createFloat32Tensor(uView.shape);
  const y = asFloat32Array(out);
  for (let i = 0; i < u.length; i += 1) y[i] = Math.cos(u[i]) * v[i];
  return out;
}
