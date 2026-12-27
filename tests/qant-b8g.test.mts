import assert from 'node:assert/strict';
import test from 'node:test';
import {
  QANT_B8G_ABI_MAGIC_V1,
  QANT_CQ_ENTRY_BYTES,
  QANT_RING_HEADER_BYTES,
  QANT_SQ_ENTRY_BYTES,
  QantCapabilityDeniedError,
  asFloat32Array,
  asUint16Array,
  bf16ToF32,
  biasAdd,
  createBf16Tensor,
  createFloat32Tensor,
  createQantRingClient,
  createTensorView,
  dft1d,
  elementwiseAdd,
  elementwiseMul,
  f32ToBf16,
  fitCalibrationProfile,
  layerNorm,
  linear,
  maxPool2d,
  relu,
  scaledPeriodicNl,
  applyCalibration,
  calibrateTensor,
  checkSensorSafety,
} from '../src-ts/index.mts';
import { capabilityManifest, createQantCapability } from '../src-ts/capability.mts';

test('B8G ABI magic and ring layout match 0x31473842 (64/64/32)', () => {
  const cap = createQantCapability();
  assert.equal(cap['qant.abiMagic'](), QANT_B8G_ABI_MAGIC_V1);
  assert.deepEqual(cap['qant.ringLayout'](), {
    headerBytes: QANT_RING_HEADER_BYTES,
    sqEntryBytes: QANT_SQ_ENTRY_BYTES,
    cqEntryBytes: QANT_CQ_ENTRY_BYTES,
  });
  assert.equal(capabilityManifest.id, 'io.github.awesome-os.cap-qant');
  assert.equal(capabilityManifest.license, 'Apache-2.0');
});

test('zero-copy QantTensorView works over SharedArrayBuffer without NumPy/DLPack', () => {
  const t = createFloat32Tensor([2, 3], [1, 2, 3, 4, 5, 6], true);
  assert.deepEqual(t.strides, [3, 1]);
  assert.equal(t.buffer instanceof SharedArrayBuffer, true);
  const view2 = createTensorView(t.buffer, [6], 'f32', 0);
  asFloat32Array(view2)[0] = 42;
  assert.equal(asFloat32Array(t)[0], 42);
});

test('core NPU reference ops match expected math', () => {
  const a = createFloat32Tensor([2, 2], [1, -2, 3, -4]);
  const b = createFloat32Tensor([2], [10, 20]);
  assert.deepEqual(Array.from(asFloat32Array(biasAdd(a, b))), [11, 18, 13, 16]);
  assert.deepEqual(Array.from(asFloat32Array(relu(a))), [1, 0, 3, 0]);

  const w = createFloat32Tensor([2, 2], [1, 0, 0, 1]);
  assert.deepEqual(Array.from(asFloat32Array(linear(a, w))), [1, -2, 3, -4]);

  const sum = elementwiseAdd(a, a);
  assert.deepEqual(Array.from(asFloat32Array(sum)), [2, -4, 6, -8]);
  assert.deepEqual(Array.from(asFloat32Array(elementwiseMul(a, a))), [1, 4, 9, 16]);

  const ln = asFloat32Array(layerNorm(createFloat32Tensor([1, 2], [0, 2])));
  assert.ok(Math.abs(ln[0] + 1) < 1e-4);
  assert.ok(Math.abs(ln[1] - 1) < 1e-4);

  const pooled = maxPool2d(createFloat32Tensor([2, 2], [1, 5, 3, 2]), 2);
  assert.deepEqual(Array.from(asFloat32Array(pooled)), [5]);

  const dft = asFloat32Array(dft1d(createFloat32Tensor([2], [1, 1])));
  assert.ok(Math.abs(dft[0] - 2) < 1e-4); // DC bin real
  assert.ok(Math.abs(dft[2]) < 1e-4); // Nyquist real
});

test('ring client enforces capability gating and reports cpu-sim vs gen2/gen2p', () => {
  const sim = createQantRingClient({ backend: 'cpu-sim', capabilities: ['npu', 'arena'] });
  assert.equal(sim.info().isSimulated, true);
  assert.equal(sim.info().abiMagic, QANT_B8G_ABI_MAGIC_V1);
  assert.equal(sim.submit(0x0102, 77n), 1n);
  assert.deepEqual(sim.drain(), [{ userData: 77n, result: 0 }]);

  const denied = createQantRingClient({ backend: 'gen2p', capabilities: ['clock'] });
  assert.equal(denied.info().isSimulated, false);
  assert.deepEqual(denied.info().deviceCapabilities, ['dft']);
  assert.equal(sim.info().sensors.tempPd1, 35.0);
  assert.equal(sim.info().sensors.voltage12v, 12.0);
  sim.resetPerfCounter();
  assert.ok(sim.getPerfCounter().timebasedCounter >= 0);
  assert.throws(
    () => denied.submit(0x0102, 1n),
    (err: unknown) => err instanceof QantCapabilityDeniedError && err.capability === 'npu',
  );
});

test('bf16 conversion and scaledPeriodicNl match Gen2 hardware contract', () => {
  const encoded = f32ToBf16(1.5);
  assert.equal(bf16ToF32(encoded), 1.5);

  const u = createBf16Tensor([2], [0, Math.PI]);
  const v = createBf16Tensor([2], [3, 2]);
  const out = asUint16Array(scaledPeriodicNl(u, v));
  assert.ok(Math.abs(bf16ToF32(out[0]) - 3) < 0.05); // cos(0) * 3 = 3
  assert.ok(Math.abs(bf16ToF32(out[1]) + 2) < 0.05); // cos(pi) * 2 = -2
});

test('auto-calibrate fits gain/offset/thermal drift and enforces safe rail envelope', () => {
  const baseSensors = createQantRingClient({ backend: 'cpu-sim', capabilities: ['npu'] }).info().sensors;
  assert.equal(checkSensorSafety(baseSensors).safe, true);

  const overTemp = { ...baseSensors, tempPd1: 85.0, voltage12v: 14.0 };
  const unsafe = checkSensorSafety(overTemp);
  assert.equal(unsafe.safe, false);
  assert.equal(unsafe.violations.length, 2);

  // Synthetic channel: measured = 1.1 * expected + 0.2 + 0.01 * (temp - 35)
  const samples = [
    { expected: 0, measured: 0.2, tempC: 35 },
    { expected: 1, measured: 1.3, tempC: 35 },
    { expected: 2, measured: 2.4, tempC: 35 },
    { expected: 1, measured: 1.4, tempC: 45 },
    { expected: 2, measured: 2.5, tempC: 45 },
  ];
  const profile = fitCalibrationProfile(samples, 35);
  assert.ok(Math.abs(profile.gain - 1.1) < 0.02);
  assert.ok(Math.abs(profile.offset - 0.2) < 0.02);
  assert.ok(Math.abs(profile.tempDriftPerC - 0.01) < 0.005);

  const corrected = applyCalibration(1.3, baseSensors, profile);
  assert.ok(Math.abs(corrected - 1.0) < 0.02);

  const t = createFloat32Tensor([2], [0.2, 1.3]);
  const cal = asFloat32Array(calibrateTensor(t, baseSensors, profile));
  assert.ok(Math.abs(cal[0] - 0.0) < 0.02);
  assert.ok(Math.abs(cal[1] - 1.0) < 0.02);

  assert.throws(() => calibrateTensor(t, overTemp, profile), /Unsafe sensor state/);
});
