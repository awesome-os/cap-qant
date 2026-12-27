# 7. Replace Rust→C→Rust cdylib, DLPack, and Python/NumPy with B8G Microkernel ABI & TypeScript

Date: 2026-12-27

## Status

Accepted (Awesome-OS `cap-qant` fork)

## Context

Upstream ADR-0002 routed proprietary hardware drivers through a **Rust → C `cdylib` → Rust** detour solely to keep closed-source driver code out of public CI and avoid duplicate Rust stdlib symbols. ADR-0003/0006 added manual DLPack bindings and `bindgen`, while ADR-0004 split Python and C APIs with divergent semantics, pulling in Python, PyO3, maturin, NumPy, `ml-dtypes`, PyTorch (test-only, GBs), Sphinx, and Doxygen.

## Decision

1. **Single C11 Leaf Driver ABI (`abi/qant_b8g_abi.h`):**
   - Uses the canonical Awesome-OS B8G ring layout (`0x31473842`, 64B header / 64B SQ / 32B CQ) with explicit capability bits (`QANT_CAP_NPU`, `QANT_CAP_ARENA`, `QANT_CAP_CLOCK`, `QANT_CAP_TELEMETRY`).
   - Proprietary `gen2` and `gen2p` drivers implement only this leaf ring contract as isolated plugins — zero source leakage into CI, zero duplicate runtime symbols, zero Rust→C→Rust detour.
2. **Zero-Copy Tensor Views (`src-ts/tensor.mts`):**
   - `QantTensorView` over `ArrayBuffer` / `SharedArrayBuffer` with explicit `shape`, row-major `strides`, and `dtype` (`f32`, `f16`, `f64`, `i32`) replaces both NumPy arrays and manual DLPack structs.
3. **One Canonical Zero-Dependency TypeScript API (`src-ts/`):**
   - Pure `erasableSyntaxOnly` `.mts` modules runnable in Node 24+, browsers, and `cap-b8g-wasi-web` without Python, NumPy, PyO3, maturin, or PyTorch.

## Consequences

- Zero Python/NumPy/Torch dependency surface in CI and deployment.
- One uniform ABI and API shape across CPU simulation (`cpu-sim`), `gen2`, and `gen2p` hardware backends.
- Upstream Rust source (`src/`) and Apache-2.0 legal notices (`LICENSE`, `THIRD_PARTY_LICENSES.md`) remain preserved for reference and license compliance.
- **Honest scope note:** `cpu-sim` executes real TypeScript reference math over zero-copy TypedArrays; real `gen2`/`gen2p` optical hardware submission requires the vendor's private hardware plugin implementing `abi/qant_b8g_abi.h`.
