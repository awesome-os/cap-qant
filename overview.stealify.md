# Sovereign Notebook: `@awesome-os/cap-qant`

| Field | Value |
| --- | --- |
| **URN** | `urn:b8g:nb:awesome-os/cap-qant` |
| **Package** | `@awesome-os/cap-qant` |
| **Capability ID** | `io.github.awesome-os.cap-qant` |
| **Version** | `2.5.1-b8g.0` |
| **Commit** | `2336095` |
| **Branch** | `latest` |
| **Default Profile** | `node(v24-sab-ring)-host-universal` |
| **Companion Script** | [`overview.stealify.ts`](./overview.stealify.ts) |

This notebook is **100% standalone** (zero external imports from `infra`, zero npm dependencies). Run the executable counterpart directly:

```sh
node overview.stealify.ts
```

## 1. B8G Leaf-Driver ABI (`abi/qant_b8g_abi.h`)

- Replaces the upstream ADR-0002 Rust→C `cdylib`→Rust detour, DLPack, Python, NumPy, and PyO3 stack.
- Fixed ring geometry: Magic `0x31473842` (`'B8G1'`), `64`B header / `64`B SQ / `32`B CQ.
- Capability bits: `QANT_CAP_NPU`, `QANT_CAP_ARENA`, `QANT_CAP_CLOCK`, `QANT_CAP_TELEMETRY`.
- Supported dtypes: `F32`, `F16`, `F64`, `I32`, `BF16` (native Gen2/Gen2+ hardware dtype).
- Backends: `QANT_BACKEND_CPU_SIM`, `QANT_BACKEND_GEN2`, `QANT_BACKEND_GEN2P`.

## 2. Auto-Calibration & Unified Runtime Policy Filter

- [`src-ts/auto-calibrate.mts`](./src-ts/auto-calibrate.mts) — zero-dependency, zero-`node:*` calibration & safety-rail guard with `DEFAULT_SAFE_ENVELOPE`, `checkSensorSafety`, and `toPolicyEnvelope` (conservative bands around upstream nominal rails; override with vendor limits for real silicon).
- [`src-ts/policy-filter.mts`](./src-ts/policy-filter.mts) — deterministic admission predicate (`evaluatePolicyAdmission`) checking in order: `trust-revoked`, `policy-denied`, `cap-missing`, `seed-required`, `envelope-exceeded`, `allow`.

## 3. Zero-Copy Tensors & Reference Operators

- [`src-ts/tensor.mts`](./src-ts/tensor.mts) — `QantTensorView` over `ArrayBuffer` / `SharedArrayBuffer`.
- [`src-ts/ops.mts`](./src-ts/ops.mts) — 8 pure TS CPU reference ops: `biasAdd`, `linear`, `elementwiseAdd`, `elementwiseMul`, `relu`, `layerNorm`, `maxPool2d`, `dft1d`.
- [`src-ts/ring-client.mts`](./src-ts/ring-client.mts) — capability-gated `SharedArrayBuffer` ring client (`cpu-sim`).

## 4. Public Exports

- `.` — `./src-ts/index.mts`
- `./capability` — `./src-ts/capability.mts`
- `./tensor` — `./src-ts/tensor.mts`
- `./ops` — `./src-ts/ops.mts`
- `./ring-client` — `./src-ts/ring-client.mts`
- `./policy-filter` — `./src-ts/policy-filter.mts`

## 5. Verification

```sh
npm test
```

Runs `node --test tests/*.test.mts` (`policy-filter.test.mts`, `qant-b8g.test.mts`).
