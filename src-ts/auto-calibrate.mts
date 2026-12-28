/**
 * @file src-ts/auto-calibrate.mts
 * @description Open-source auto-calibration & hardware safety-rail guard for
 * Q.ANT Gen2/Gen2p photonic NPUs (`QantSensorInfo` + linear least-squares
 * gain/offset/thermal-drift compensation).
 *
 * Zero npm dependencies, zero `node:*` imports, erasableSyntaxOnly (.mts).
 *
 * Safety note: `DEFAULT_SAFE_ENVELOPE` reflects conservative bands around the
 * simulated nominal rails in upstream `dto.rs`. Always override with official
 * vendor operating limits before driving physical silicon.
 */
import type { QantSensorInfo } from './ring-client.mts';
import type { PolicyEnvelope } from './policy-filter.mts';
import {
  asFloat32Array,
  asUint16Array,
  bf16ToF32,
  createBf16Tensor,
  createFloat32Tensor,
  f32ToBf16,
  type QantTensorView,
} from './tensor.mts';

export interface SafeRange {
  readonly min: number;
  readonly max: number;
}

export interface QantSafetyEnvelope {
  readonly maxTempC: number;
  readonly maxCurrent12vA: number;
  readonly rails: Readonly<Partial<Record<keyof QantSensorInfo, SafeRange>>>;
}

export const DEFAULT_SAFE_ENVELOPE: QantSafetyEnvelope = {
  maxTempC: 70.0,
  maxCurrent12vA: 15.0,
  rails: {
    voltage1v8: { min: 1.65, max: 1.95 },
    voltage3v3: { min: 3.05, max: 3.55 },
    voltage6v0_1: { min: 5.5, max: 6.5 },
    voltage6v0_2: { min: 5.5, max: 6.5 },
    voltage6v2: { min: 5.7, max: 6.7 },
    voltage6v5: { min: 6.0, max: 7.0 },
    voltage8v0_1: { min: 7.4, max: 8.6 },
    voltage8v0_2: { min: 7.4, max: 8.6 },
    voltage12v: { min: 11.2, max: 12.8 },
    voltage12v5: { min: 11.6, max: 13.4 },
    voltageN12v5: { min: -13.4, max: -11.6 },
  },
};

export interface SafetyCheckResult {
  readonly safe: boolean;
  readonly violations: readonly string[];
}

/**
 * Converts a `QantSafetyEnvelope` (defaulting to `DEFAULT_SAFE_ENVELOPE`) into
 * a canonical `PolicyEnvelope` for `evaluatePolicyAdmission` / `assertPolicyAdmission`.
 */
export function toPolicyEnvelope(
  envelope: QantSafetyEnvelope = DEFAULT_SAFE_ENVELOPE,
): PolicyEnvelope {
  const out: Record<string, { readonly min?: number; readonly max?: number }> = {
    tempPd1: { max: envelope.maxTempC },
    tempPd2: { max: envelope.maxTempC },
    tempPd3: { max: envelope.maxTempC },
    tempDac1: { max: envelope.maxTempC },
    tempDac2: { max: envelope.maxTempC },
    current12v: { min: 0, max: envelope.maxCurrent12vA },
  };
  for (const [rail, range] of Object.entries(envelope.rails)) {
    if (range) {
      out[rail] = { min: range.min, max: range.max };
    }
  }
  return out;
}

export function meanPhotodiodeTempC(sensors: QantSensorInfo): number {
  return (sensors.tempPd1 + sensors.tempPd2 + sensors.tempPd3) / 3;
}

export function checkSensorSafety(
  sensors: QantSensorInfo,
  envelope: QantSafetyEnvelope = DEFAULT_SAFE_ENVELOPE,
): SafetyCheckResult {
  const violations: string[] = [];

  for (const key of ['tempPd1', 'tempPd2', 'tempPd3', 'tempDac1', 'tempDac2'] as const) {
    if (sensors[key] > envelope.maxTempC) {
      violations.push(`${key}=${sensors[key].toFixed(2)}C > max ${envelope.maxTempC}C`);
    }
  }
  if (sensors.current12v > envelope.maxCurrent12vA || sensors.current12v < 0) {
    violations.push(`current12v=${sensors.current12v.toFixed(2)}A outside [0, ${envelope.maxCurrent12vA}]A`);
  }
  for (const [rail, range] of Object.entries(envelope.rails)) {
    if (!range) continue;
    const val = sensors[rail as keyof QantSensorInfo];
    if (val < range.min || val > range.max) {
      violations.push(`${rail}=${val.toFixed(3)}V outside [${range.min}, ${range.max}]V`);
    }
  }

  return { safe: violations.length === 0, violations };
}

export interface CalibrationSample {
  readonly expected: number;
  readonly measured: number;
  readonly tempC?: number;
}

export interface CalibrationProfile {
  readonly referenceTempC: number;
  readonly gain: number;
  readonly offset: number;
  readonly tempDriftPerC: number;
  readonly maxAbsResidual: number;
  readonly sampleCount: number;
}

/**
 * Fits `measured ≈ gain * expected + offset + tempDriftPerC * (tempC - referenceTempC)`
 * and returns a deterministic profile used to invert measured hardware output
 * back toward expected mathematical values.
 */
export function fitCalibrationProfile(
  samples: readonly CalibrationSample[],
  referenceTempC = 35.0,
): CalibrationProfile {
  if (samples.length < 2) {
    throw new Error('fitCalibrationProfile requires at least 2 calibration samples.');
  }

  const n = samples.length;
  const hasTempVariation = (() => {
    const temps = samples.map((s) => s.tempC ?? referenceTempC);
    return temps.some((t) => Math.abs(t - temps[0]) > 1e-9);
  })();

  let gain = 1;
  let offset = 0;
  let tempDriftPerC = 0;

  if (hasTempVariation && n >= 3) {
    // Joint 3x3 normal equations: y = gain*x + offset*1 + drift*dt
    const a: number[][] = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (const s of samples) {
      const row = [s.expected, 1, (s.tempC ?? referenceTempC) - referenceTempC];
      for (let i = 0; i < 3; i += 1) {
        for (let j = 0; j < 3; j += 1) a[i][j] += row[i] * row[j];
        a[i][3] += row[i] * s.measured;
      }
    }
    // Gaussian elimination with partial pivoting
    for (let col = 0; col < 3; col += 1) {
      let pivot = col;
      for (let r = col + 1; r < 3; r += 1) {
        if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
      }
      if (Math.abs(a[pivot][col]) < 1e-12) {
        throw new Error('Degenerate calibration samples: matrix is singular.');
      }
      if (pivot !== col) [a[col], a[pivot]] = [a[pivot], a[col]];
      const div = a[col][col];
      for (let j = col; j < 4; j += 1) a[col][j] /= div;
      for (let r = 0; r < 3; r += 1) {
        if (r === col) continue;
        const factor = a[r][col];
        for (let j = col; j < 4; j += 1) a[r][j] -= factor * a[col][j];
      }
    }
    gain = a[0][3];
    offset = a[1][3];
    tempDriftPerC = a[2][3];
  } else {
    let sumX = 0;
    let sumY = 0;
    let sumXX = 0;
    let sumXY = 0;
    for (const s of samples) {
      sumX += s.expected;
      sumY += s.measured;
      sumXX += s.expected * s.expected;
      sumXY += s.expected * s.measured;
    }
    const denom = n * sumXX - sumX * sumX;
    if (Math.abs(denom) < 1e-12) {
      throw new Error('Degenerate calibration samples: expected values must vary.');
    }
    gain = (n * sumXY - sumX * sumY) / denom;
    offset = (sumY - gain * sumX) / n;
  }

  let maxAbsResidual = 0;
  for (const s of samples) {
    const dt = (s.tempC ?? referenceTempC) - referenceTempC;
    const predicted = gain * s.expected + offset + tempDriftPerC * dt;
    const err = Math.abs(s.measured - predicted);
    if (err > maxAbsResidual) maxAbsResidual = err;
  }

  return {
    referenceTempC,
    gain,
    offset,
    tempDriftPerC,
    maxAbsResidual,
    sampleCount: n,
  };
}

/** Inverts a single measured value using the fitted calibration profile and live sensors. */
export function applyCalibration(
  measured: number,
  sensors: QantSensorInfo,
  profile: CalibrationProfile,
): number {
  if (Math.abs(profile.gain) < 1e-12) {
    throw new Error('Invalid calibration profile: gain must be non-zero.');
  }
  const dt = meanPhotodiodeTempC(sensors) - profile.referenceTempC;
  return (measured - profile.offset - profile.tempDriftPerC * dt) / profile.gain;
}

/** Applies calibration compensation across a `bf16` or `f32` tensor view after checking rail safety. */
export function calibrateTensor(
  input: QantTensorView,
  sensors: QantSensorInfo,
  profile: CalibrationProfile,
  envelope: QantSafetyEnvelope = DEFAULT_SAFE_ENVELOPE,
): QantTensorView {
  const safety = checkSensorSafety(sensors, envelope);
  if (!safety.safe) {
    throw new Error(`Unsafe sensor state before calibration: ${safety.violations.join('; ')}`);
  }

  if (input.dtype === 'bf16') {
    const src = asUint16Array(input);
    const out = createBf16Tensor(input.shape);
    const dst = asUint16Array(out);
    for (let i = 0; i < src.length; i += 1) {
      dst[i] = f32ToBf16(applyCalibration(bf16ToF32(src[i]), sensors, profile));
    }
    return out;
  }

  const src = asFloat32Array(input);
  const out = createFloat32Tensor(input.shape);
  const dst = asFloat32Array(out);
  for (let i = 0; i < src.length; i += 1) {
    dst[i] = applyCalibration(src[i], sensors, profile);
  }
  return out;
}
