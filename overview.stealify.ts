/**
 * @file overview.stealify.ts
 * @description Self-contained, zero-dependency sovereign notebook for `@awesome-os/cap-qant`.
 *
 * URN:     urn:b8g:nb:awesome-os/cap-qant
 * Version: 2.5.1-b8g.0
 * Commit:  2336095
 * Branch:  latest
 *
 * Run directly with:
 *   node overview.stealify.ts
 */

export const NOTEBOOK_META = {
  urn: 'urn:b8g:nb:awesome-os/cap-qant',
  package: '@awesome-os/cap-qant',
  capabilityId: 'io.github.awesome-os.cap-qant',
  version: '2.5.1-b8g.0',
  commit: '2336095',
  branch: 'latest',
  abiMagic: 0x31473842, // 'B8G1' little-endian
  abiVersion: 1,
  ringGeometry: {
    headerBytes: 64,
    sqEntryBytes: 64,
    cqEntryBytes: 32,
  },
  isolation: 'leaf-driver',
  defaultProfile: 'node(v24-sab-ring)-host-universal',
  dtypes: ['F32', 'F16', 'F64', 'I32', 'BF16'],
} as const;

export const QANT_CAPABILITY_BITS = {
  npu: 1 << 0,
  arena: 1 << 1,
  clock: 1 << 2,
  telemetry: 1 << 3,
} as const;

export const DEFAULT_SAFE_ENVELOPE = {
  maxTempC: 70.0,
  maxCurrent12vA: 15.0,
  voltage12v: { min: 11.2, max: 12.8 },
  voltage3v3: { min: 3.05, max: 3.55 },
} as const;

export const CPU_REFERENCE_OPS = [
  'biasAdd',
  'linear',
  'elementwiseAdd',
  'elementwiseMul',
  'relu',
  'layerNorm',
  'maxPool2d',
  'dft1d',
] as const;

export interface NotebookSummary {
  urn: string;
  version: string;
  commit: string;
  branch: string;
  abiMagicHex: string;
  headerValid: boolean;
  ringGeometry: typeof NOTEBOOK_META.ringGeometry;
  reluSample: number[];
  safetyCheckAllowed: boolean;
  policyDecisionRuleId: string;
  cpuOps: readonly string[];
  exports: readonly string[];
}

function evaluateDemoAdmission(tempPd1: number, voltage12v: number, seed: number): {
  allowed: boolean;
  ruleId: string;
} {
  if (!Number.isFinite(seed)) return { allowed: false, ruleId: 'seed-required' };
  if (tempPd1 > DEFAULT_SAFE_ENVELOPE.maxTempC) return { allowed: false, ruleId: 'envelope-exceeded' };
  if (voltage12v < DEFAULT_SAFE_ENVELOPE.voltage12v.min || voltage12v > DEFAULT_SAFE_ENVELOPE.voltage12v.max) {
    return { allowed: false, ruleId: 'envelope-exceeded' };
  }
  return { allowed: true, ruleId: 'allow' };
}

export function runNotebook(): NotebookSummary {
  const { headerBytes, sqEntryBytes, cqEntryBytes } = NOTEBOOK_META.ringGeometry;
  const sab = new SharedArrayBuffer(headerBytes + 4 * sqEntryBytes + 4 * cqEntryBytes);
  const header = new DataView(sab, 0, headerBytes);
  header.setUint32(32, NOTEBOOK_META.abiMagic, true);
  header.setUint32(36, NOTEBOOK_META.abiVersion, true);
  const headerValid =
    header.getUint32(32, true) === NOTEBOOK_META.abiMagic &&
    header.getUint32(36, true) === NOTEBOOK_META.abiVersion;

  const input = new Float32Array([-2.5, 0, 1.25, 4.0]);
  const reluSample = Array.from(input, (v) => (v > 0 ? v : 0));

  const decision = evaluateDemoAdmission(42.0, 12.0, 42);

  return {
    urn: NOTEBOOK_META.urn,
    version: NOTEBOOK_META.version,
    commit: NOTEBOOK_META.commit,
    branch: NOTEBOOK_META.branch,
    abiMagicHex: `0x${NOTEBOOK_META.abiMagic.toString(16).toUpperCase()}`,
    headerValid,
    ringGeometry: NOTEBOOK_META.ringGeometry,
    reluSample,
    safetyCheckAllowed: decision.allowed,
    policyDecisionRuleId: decision.ruleId,
    cpuOps: CPU_REFERENCE_OPS,
    exports: ['.', './capability', './tensor', './ops', './ring-client', './policy-filter'],
  };
}

const summary = runNotebook();
console.log(JSON.stringify(summary, null, 2));
