/**
 * @file src-ts/bench-sim.mts
 * @description Deterministic, zero-dependency `cap-qant` `bf16` runtime simulator
 * benchmark CLI (`erasableSyntaxOnly: true`).
 *
 * Uses only real exports from `./index.mts`:
 * - `evaluatePolicyAdmission` against `toPolicyEnvelope(DEFAULT_SAFE_ENVELOPE)`
 * - `createBf16Tensor`, `createFloat32Tensor`, `asFloat32Array`, `asUint16Array`, `bf16ToF32`
 * - `linear`, `biasAdd`, `relu`, `scaledPeriodicNl`
 * - `fitCalibrationProfile`, `calibrateTensor`
 * - `createQantRingClient`, `createSimulatedSensorInfo`
 *
 * Usage:
 *   node src-ts/bench-sim.mts [--seed=<u32>] [--iters=<n>] [--size=<n>] [--temp-c=<c>] [--no-seed] [--json]
 */
import {
  DEFAULT_SAFE_ENVELOPE,
  asFloat32Array,
  asUint16Array,
  bf16ToF32,
  biasAdd,
  calibrateTensor,
  createBf16Tensor,
  createFloat32Tensor,
  createQantRingClient,
  createSimulatedSensorInfo,
  evaluatePolicyAdmission,
  fitCalibrationProfile,
  linear,
  relu,
  scaledPeriodicNl,
  toPolicyEnvelope,
  type CalibrationSample,
  type PolicyDecision,
  type QantSensorInfo,
} from './index.mts';

interface CliOptions {
  readonly seed: number | undefined;
  readonly iters: number;
  readonly size: number;
  readonly tempOverrideC: number | undefined;
  readonly jsonOnly: boolean;
}

interface BenchmarkMetric {
  readonly name: string;
  readonly iterations: number;
  readonly totalMs: number;
  readonly avgMs: number;
  readonly throughput: number;
  readonly throughputUnit: string;
  readonly rmse?: number;
}

interface CalibrationBenchSummary {
  readonly samples: number;
  readonly fitAvgMs: number;
  readonly calibrateBf16AvgMs: number;
  readonly trueGain: number;
  readonly fittedGain: number;
  readonly trueOffset: number;
  readonly fittedOffset: number;
  readonly trueTempDriftPerC: number;
  readonly fittedTempDriftPerC: number;
  readonly maxAbsResidual: number;
  readonly preCalibrationRmse: number;
  readonly postCalibrationRmse: number;
}

interface BenchmarkReport {
  readonly schema: 'cap-qant.bench-sim.v1';
  readonly backend: 'cpu-sim';
  readonly seed: number | null;
  readonly size: number;
  readonly iters: number;
  readonly policyDecision: PolicyDecision;
  readonly sensors: QantSensorInfo;
  readonly benchmarks: readonly BenchmarkMetric[];
  readonly calibration: CalibrationBenchSummary;
  readonly ringDispatch: {
    readonly iterations: number;
    readonly totalMs: number;
    readonly avgUsPerOp: number;
    readonly completedCount: number;
  };
}

/** Deterministic mulberry32 PRNG — zero `Math.random()`. */
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function nextSigned(rng: () => number, scale = 1): number {
  return (rng() * 2 - 1) * scale;
}

function computeRmse(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < n; i += 1) {
    const diff = a[i] - b[i];
    sumSq += diff * diff;
  }
  return Math.sqrt(sumSq / n);
}

function round(value: number, decimals = 6): number {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function parseArgs(argv: readonly string[]): CliOptions {
  let seed: number | undefined = 0x51414e54; // "QANT"
  let iters = 40;
  let size = 64;
  let tempOverrideC: number | undefined;
  let jsonOnly = false;

  for (const arg of argv) {
    if (arg === '--no-seed') {
      seed = undefined;
    } else if (arg === '--json') {
      jsonOnly = true;
    } else if (arg.startsWith('--seed=')) {
      const raw = arg.slice('--seed='.length);
      if (raw === '') {
        seed = undefined;
      } else {
        const parsed = Number(raw);
        if (!Number.isFinite(parsed) || !Number.isInteger(parsed)) {
          throw new Error(`Invalid --seed value: "${raw}"`);
        }
        seed = parsed >>> 0;
      }
    } else if (arg.startsWith('--iters=')) {
      const parsed = Number(arg.slice('--iters='.length));
      if (!Number.isInteger(parsed) || parsed < 1) {
        throw new Error(`Invalid --iters value: "${arg}"`);
      }
      iters = parsed;
    } else if (arg.startsWith('--size=')) {
      const parsed = Number(arg.slice('--size='.length));
      if (!Number.isInteger(parsed) || parsed < 4) {
        throw new Error(`Invalid --size value: "${arg}"`);
      }
      size = parsed;
    } else if (arg.startsWith('--temp-c=')) {
      const parsed = Number(arg.slice('--temp-c='.length));
      if (!Number.isFinite(parsed)) {
        throw new Error(`Invalid --temp-c value: "${arg}"`);
      }
      tempOverrideC = parsed;
    } else if (arg === '--help' || arg === '-h') {
      console.log(
        'Usage: node src-ts/bench-sim.mts [--seed=<u32>] [--iters=<n>] [--size=<n>] [--temp-c=<c>] [--no-seed] [--json]',
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: "${arg}"`);
    }
  }

  return { seed, iters, size, tempOverrideC, jsonOnly };
}

function buildSensorMetrics(sensors: QantSensorInfo): Record<string, number> {
  return { ...sensors };
}

function printHumanSummary(report: BenchmarkReport): void {
  console.log('=== cap-qant bf16 Runtime Simulator Benchmark ===');
  console.log(
    `Policy: ${report.policyDecision.allowed ? 'ALLOW' : 'DENY'} [${report.policyDecision.ruleId}] - ${report.policyDecision.reason}`,
  );
  console.log(
    `Backend: ${report.backend} | seed=${report.seed ?? 'NONE'} | size=${report.size} | iters=${report.iters}`,
  );
  console.log('');
  console.log('Workloads:');
  for (const b of report.benchmarks) {
    const rmsePart = b.rmse !== undefined ? ` | rmse=${b.rmse.toExponential(3)}` : '';
    console.log(
      `  - ${b.name}: avg=${b.avgMs.toFixed(4)} ms | total=${b.totalMs.toFixed(2)} ms | ${b.throughput.toFixed(2)} ${b.throughputUnit}${rmsePart}`,
    );
  }
  console.log('');
  console.log('Calibration (joint 3x3 OLS with synthetic thermal drift):');
  console.log(
    `  - gain:   true=${report.calibration.trueGain.toFixed(4)} fitted=${report.calibration.fittedGain.toFixed(4)}`,
  );
  console.log(
    `  - offset: true=${report.calibration.trueOffset.toFixed(4)} fitted=${report.calibration.fittedOffset.toFixed(4)}`,
  );
  console.log(
    `  - drift:  true=${report.calibration.trueTempDriftPerC.toFixed(5)}/C fitted=${report.calibration.fittedTempDriftPerC.toFixed(5)}/C`,
  );
  console.log(
    `  - maxAbsResidual=${report.calibration.maxAbsResidual.toExponential(3)} | preRMSE=${report.calibration.preCalibrationRmse.toExponential(3)} -> postRMSE=${report.calibration.postCalibrationRmse.toExponential(3)}`,
  );
  console.log(
    `  - fitAvg=${report.calibration.fitAvgMs.toFixed(4)} ms | calibrateBf16Avg=${report.calibration.calibrateBf16AvgMs.toFixed(4)} ms`,
  );
  console.log('');
  console.log(
    `Ring dispatch (cpu-sim): ${report.ringDispatch.iterations} ops in ${report.ringDispatch.totalMs.toFixed(3)} ms (${report.ringDispatch.avgUsPerOp.toFixed(3)} us/op, drained=${report.ringDispatch.completedCount})`,
  );
  console.log('');
  console.log('--- JSON Report ---');
}

function main(): void {
  const opts = parseArgs(process.argv.slice(2));
  const nominalSensors = createSimulatedSensorInfo();
  const sensors: QantSensorInfo =
    opts.tempOverrideC !== undefined
      ? {
          ...nominalSensors,
          tempPd1: opts.tempOverrideC,
          tempPd2: opts.tempOverrideC,
          tempPd3: opts.tempOverrideC,
        }
      : nominalSensors;

  // Fail-fast policy admission gate before running any simulator workloads.
  const policyDecision = evaluatePolicyAdmission(
    {
      requiredCaps: ['npu', 'arena', 'clock', 'telemetry'],
      grantedCaps: ['npu', 'arena', 'clock', 'telemetry'],
      deterministicRequired: true,
      seed: opts.seed,
      metrics: buildSensorMetrics(sensors),
    },
    {
      allowedCaps: ['npu', 'arena', 'clock', 'telemetry'],
      requireDeterministicSeed: true,
      envelope: toPolicyEnvelope(DEFAULT_SAFE_ENVELOPE),
    },
  );

  if (!policyDecision.allowed) {
    const denialPayload = {
      schema: 'cap-qant.bench-sim.v1',
      backend: 'cpu-sim',
      seed: opts.seed ?? null,
      policyDecision,
    };
    if (!opts.jsonOnly) {
      console.error(
        `Policy admission DENIED [${policyDecision.ruleId}]: ${policyDecision.reason}`,
      );
    }
    console.log(JSON.stringify(denialPayload, null, 2));
    process.exitCode = 1;
    return;
  }

  const rng = createSeededRng(opts.seed!);
  const n = opts.size;
  const elemCount = n * n;

  // Deterministic input arrays
  const rawU = new Float32Array(elemCount);
  const rawV = new Float32Array(elemCount);
  const rawBias = new Float32Array(n);
  for (let i = 0; i < elemCount; i += 1) {
    rawU[i] = nextSigned(rng, 2.0);
    rawV[i] = nextSigned(rng, 1.5);
  }
  for (let i = 0; i < n; i += 1) {
    rawBias[i] = nextSigned(rng, 0.25);
  }

  const uF32 = createFloat32Tensor([n, n], rawU);
  const vF32 = createFloat32Tensor([n, n], rawV);
  const bF32 = createFloat32Tensor([n], rawBias);

  const uBf16 = createBf16Tensor([n, n], rawU);
  const vBf16 = createBf16Tensor([n, n], rawV);

  const benchmarks: BenchmarkMetric[] = [];

  // 1. bf16 quantize + dequantize round-trip
  {
    let lastRmse = 0;
    const t0 = performance.now();
    for (let i = 0; i < opts.iters; i += 1) {
      const q = createBf16Tensor([n, n], rawU);
      const u16 = asUint16Array(q);
      const restored = new Float32Array(u16.length);
      for (let j = 0; j < u16.length; j += 1) {
        restored[j] = bf16ToF32(u16[j]);
      }
      if (i === opts.iters - 1) {
        lastRmse = computeRmse(rawU, restored);
      }
    }
    const totalMs = Math.max(1e-6, performance.now() - t0);
    const melemPerSec = ((elemCount * opts.iters) / 1e6) / (totalMs / 1000);
    benchmarks.push({
      name: 'bf16_roundtrip',
      iterations: opts.iters,
      totalMs: round(totalMs, 4),
      avgMs: round(totalMs / opts.iters, 6),
      throughput: round(melemPerSec, 3),
      throughputUnit: 'Melem/s',
      rmse: round(lastRmse, 8),
    });
  }

  // 2. scaledPeriodicNl (native bf16) vs f32 reference
  {
    const refArr = asFloat32Array(scaledPeriodicNl(uF32, vF32));
    let lastRmse = 0;
    const t0 = performance.now();
    for (let i = 0; i < opts.iters; i += 1) {
      const outBf16 = scaledPeriodicNl(uBf16, vBf16);
      if (i === opts.iters - 1) {
        const u16 = asUint16Array(outBf16);
        const restored = new Float32Array(u16.length);
        for (let j = 0; j < u16.length; j += 1) restored[j] = bf16ToF32(u16[j]);
        lastRmse = computeRmse(refArr, restored);
      }
    }
    const totalMs = Math.max(1e-6, performance.now() - t0);
    const melemPerSec = ((elemCount * opts.iters) / 1e6) / (totalMs / 1000);
    benchmarks.push({
      name: 'scaled_periodic_nl_bf16',
      iterations: opts.iters,
      totalMs: round(totalMs, 4),
      avgMs: round(totalMs / opts.iters, 6),
      throughput: round(melemPerSec, 3),
      throughputUnit: 'Melem/s',
      rmse: round(lastRmse, 8),
    });
  }

  // 3. linear + biasAdd + relu pipeline (f32 reference)
  {
    let sink = 0;
    const t0 = performance.now();
    for (let i = 0; i < opts.iters; i += 1) {
      const y = relu(biasAdd(linear(uF32, vF32), bF32));
      sink += asFloat32Array(y)[0];
    }
    const totalMs = Math.max(1e-6, performance.now() - t0);
    const flopsPerIter = 2 * n * n * n + 2 * n * n;
    const mflopPerSec = ((flopsPerIter * opts.iters) / 1e6) / (totalMs / 1000);
    benchmarks.push({
      name: `linear_bias_relu_${n}x${n}`,
      iterations: opts.iters,
      totalMs: round(totalMs, 4),
      avgMs: round(totalMs / opts.iters, 6),
      throughput: round(mflopPerSec + sink * 0, 3),
      throughputUnit: 'MFLOP/s',
    });
  }

  // 4. Joint 3x3 OLS auto-calibration with synthetic thermal drift
  const referenceTempC = 35.0;
  const trueGain = 1.075;
  const trueOffset = -0.042;
  const trueTempDriftPerC = 0.0028;
  const sampleCount = 128;
  const samples: CalibrationSample[] = [];
  for (let i = 0; i < sampleCount; i += 1) {
    const expected = nextSigned(rng, 2.5);
    const tempC = 30.0 + rng() * 20.0; // 30C .. 50C
    const noise = nextSigned(rng, 0.0005);
    const measured =
      trueGain * expected + trueOffset + trueTempDriftPerC * (tempC - referenceTempC) + noise;
    samples.push({ expected, measured, tempC });
  }

  let profile = fitCalibrationProfile(samples, referenceTempC);
  const fitStart = performance.now();
  for (let i = 0; i < opts.iters; i += 1) {
    profile = fitCalibrationProfile(samples, referenceTempC);
  }
  const fitTotalMs = Math.max(1e-6, performance.now() - fitStart);

  // Measure bf16 tensor calibration at an elevated (but safe) photodiode temperature.
  const driftTempC = 47.5;
  const driftSensors: QantSensorInfo = {
    ...sensors,
    tempPd1: driftTempC,
    tempPd2: driftTempC,
    tempPd3: driftTempC,
  };
  const driftedRaw = new Float32Array(elemCount);
  for (let i = 0; i < elemCount; i += 1) {
    driftedRaw[i] =
      trueGain * rawU[i] +
      trueOffset +
      trueTempDriftPerC * (driftTempC - referenceTempC);
  }
  const driftedBf16 = createBf16Tensor([n, n], driftedRaw);
  const preCalibrationRmse = computeRmse(rawU, driftedRaw);

  let calibratedOut = calibrateTensor(driftedBf16, driftSensors, profile, DEFAULT_SAFE_ENVELOPE);
  const calStart = performance.now();
  for (let i = 0; i < opts.iters; i += 1) {
    calibratedOut = calibrateTensor(driftedBf16, driftSensors, profile, DEFAULT_SAFE_ENVELOPE);
  }
  const calTotalMs = Math.max(1e-6, performance.now() - calStart);
  const calU16 = asUint16Array(calibratedOut);
  const calF32 = new Float32Array(calU16.length);
  for (let i = 0; i < calU16.length; i += 1) calF32[i] = bf16ToF32(calU16[i]);
  const postCalibrationRmse = computeRmse(rawU, calF32);

  // 5. B8G ring client submit/drain dispatch benchmark
  const ringOps = Math.max(opts.iters * 10, 500);
  const ring = createQantRingClient({
    backend: 'cpu-sim',
    capabilities: ['npu', 'arena', 'clock', 'telemetry'],
    capacity: 64,
  });
  let completedCount = 0;
  const ringStart = performance.now();
  for (let i = 0; i < ringOps; i += 1) {
    ring.submit(0x01, BigInt(i));
    if ((i + 1) % 16 === 0) {
      completedCount += ring.drain().length;
    }
  }
  completedCount += ring.drain().length;
  const ringTotalMs = Math.max(1e-6, performance.now() - ringStart);

  const report: BenchmarkReport = {
    schema: 'cap-qant.bench-sim.v1',
    backend: 'cpu-sim',
    seed: opts.seed!,
    size: n,
    iters: opts.iters,
    policyDecision,
    sensors,
    benchmarks,
    calibration: {
      samples: sampleCount,
      fitAvgMs: round(fitTotalMs / opts.iters, 6),
      calibrateBf16AvgMs: round(calTotalMs / opts.iters, 6),
      trueGain,
      fittedGain: round(profile.gain, 6),
      trueOffset,
      fittedOffset: round(profile.offset, 6),
      trueTempDriftPerC,
      fittedTempDriftPerC: round(profile.tempDriftPerC, 6),
      maxAbsResidual: round(profile.maxAbsResidual, 8),
      preCalibrationRmse: round(preCalibrationRmse, 8),
      postCalibrationRmse: round(postCalibrationRmse, 8),
    },
    ringDispatch: {
      iterations: ringOps,
      totalMs: round(ringTotalMs, 4),
      avgUsPerOp: round((ringTotalMs * 1000) / ringOps, 4),
      completedCount,
    },
  };

  if (!opts.jsonOnly) {
    printHumanSummary(report);
  }
  console.log(JSON.stringify(report, null, 2));
}

main();
