# Awesome-OS `cap-qant` (B8G Microkernel ABI & Zero-Dependency TypeScript)

> **Apache-2.0 Modification Notice:** Forked from [`Q-ANT-GmbH/qant_native_computing_toolkit`](https://github.com/Q-ANT-GmbH/qant_native_computing_toolkit) (`latest` @ v2.5.1). Preserves `LICENSE` and `THIRD_PARTY_LICENSES.md` per Apache-2.0 §4. Modified by Awesome-OS to replace the upstream Python/NumPy/PyO3/DLPack/Rust→C→Rust `cdylib` architecture with a single C11 B8G ring ABI (`abi/qant_b8g_abi.h`) and zero-dependency TypeScript (`src-ts/`).

## Why This Rewrite Exists

Upstream **ADR-0002** routed drivers through **Rust → C `cdylib` → Rust** to avoid leaking closed-source IP into CI and to dodge duplicate Rust symbols, while dragging in Python, NumPy, `ml-dtypes`, PyO3, maturin, manual DLPack bindings, and PyTorch for tests.

Awesome-OS collapses that entire stack into **one canonical contract**:

| Layer | File | Purpose |
| :--- | :--- | :--- |
| **Leaf Driver ABI (C11)** | [`abi/qant_b8g_abi.h`](abi/qant_b8g_abi.h) | Fixed `0x31473842` (`B8G1`) ring layout: 64B header / 64B SQ / 32B CQ, capability bits, `QANT_OP_*`, `QANT_BACKEND_{CPU_SIM,GEN2,GEN2P}` |
| **Zero-Copy Tensors** | [`src-ts/tensor.mts`](src-ts/tensor.mts) | `QantTensorView` over `ArrayBuffer` / `SharedArrayBuffer` (replaces NumPy & DLPack) |
| **Reference Operators** | [`src-ts/ops.mts`](src-ts/ops.mts) | Pure TS CPU ops: `biasAdd`, `linear`, `elementwiseAdd`, `elementwiseMul`, `relu`, `layerNorm`, `maxPool2d`, `dft1d` |
| **Capability Ring Client** | [`src-ts/ring-client.mts`](src-ts/ring-client.mts) | Capability-gated `SharedArrayBuffer` ring client (`npu`, `arena`, `clock`, `telemetry`) |
| **Capability Facade** | [`src-ts/capability.mts`](src-ts/capability.mts) | `io.github.awesome-os.cap-qant` entrypoint |
| **Architecture Decision** | [`doc/adr/0007-b8g-microkernel-abi-and-typescript.md`](doc/adr/0007-b8g-microkernel-abi-and-typescript.md) | Full rationale replacing ADR-0002/0003/0004/0006 |

## Do You Need Python or NumPy?

**No.** `Float32Array` / `Float64Array` / `Uint16Array` over `SharedArrayBuffer` provide direct zero-copy linear memory views in Node 24+, browsers, and WASI — no Python interpreter, no NumPy C extensions, no PyO3/maturin wheel matrix, and no GB-sized PyTorch test dependency.

## Quick Start

```bash
npm test
```

## Honest Scope Note

- **Real & verified today:** C11 `abi/qant_b8g_abi.h` layout (`_Static_assert` verified), zero-copy `QantTensorView`, all 8 CPU reference operators in `src-ts/ops.mts`, and capability-gated `SharedArrayBuffer` ring client (`cpu-sim`).
- **Pending vendor hardware plugin:** Connecting real `gen2`/`gen2p` photonic hardware requires a closed-source leaf plugin implementing `abi/qant_b8g_abi.h`. Upstream Rust files under `src/` are retained for reference.
