# Q.ANT × Awesome-OS Collaboration Notes (`cap-qant`)

Technical questions and alignment points for integrating Q.ANT Gen2 / Gen2+ photonic NPUs directly onto the **Awesome-OS B8G microkernel ABI** (`abi/qant_b8g_abi.h`, zero Python/NumPy/PyO3, zero Rust→C `cdylib`→Rust detour).

## 1. Open-Source Driver & Wire Protocol
1. **Host ↔ Board Transport:** What physical transport and framing does the closed host `.so` speak to the board's **Zephyr RTOS** firmware (`zephyr_version` in `QantVersionInfo`)? (PCIe BAR/DMA rings, USB bulk, Ethernet/UDP, or UART/SPI control plane?)
2. **Direct Leaf ABI Adoption:** Would Q.ANT be open to exposing a single thin leaf plugin implementing [`abi/qant_b8g_abi.h`](abi/qant_b8g_abi.h) (`0x31473842`, 64B header / 64B SQ / 32B CQ) so CI never needs private driver source and users get one uniform ABI across CPU simulation, Gen2, and Gen2+?
3. **Device Enumeration & Multi-Board Addressing:** What are the exact limits on NPU count per host, hot-plug behavior, and firmware/Zephyr version compatibility guarantees?

## 2. Calibration, Telemetry & Hardware Safety
4. **Official Safe Operating Envelope:** What are the exact safe min/max bounds for all 17 sensors in `QantSensorInfo` (`temp_pd1..3`, `temp_dac_1..2`, `voltage_1v8..12v5`/`voltage_n12v5`, `current_12v`)? Our [`DEFAULT_SAFE_ENVELOPE`](src-ts/auto-calibrate.mts) currently uses conservative bands around the nominal simulated values from upstream `dto.rs`.
5. **Auto-Calibration Loop:** How often do Mach-Zehnder/photonic channels need recalibration under sustained load, and what is the measured thermal drift curve across `temp_pd1..3` / `temp_dac_1..2`? Is a linear gain/offset/thermal-drift fit (`fitCalibrationProfile`) sufficient, or do channels require per-channel lookup tables / periodic reference sweeps?
6. **Hardware Fault Recovery:** What error codes can `QantDriverError.code` return, and which faults are recoverable via soft reset vs requiring power cycle?

## 3. Compute Scope & Dynamic Hyperscaler Architecture
7. **Precision & Dynamic Range:** Beyond `bf16` elementwise multiply, batched mat-vec, `cos(u) * v` (`scaled_periodic_nl`), and batched 1D DFT — what are the real SNR/ENOB limits, latency per op (including DAC/ADC settling + Zephyr IPC round-trip), and throughput scaling across multiple Gen2/Gen2+ cards?
8. **Beyond Fixed Ops (Programmability / General Compute):** Our long-term goal is dynamic hyperscaler orchestration across heterogeneous compute units (CPU/GPU/photonic NPU). To evaluate what belongs on photonic hardware vs silicon:
   - What is the minimum gate/state-switching latency and fan-out budget on current and next-gen chips?
   - Is photonic hardware strictly analog/matrix/nonlinear/DFT acceleration (where silicon handles branching, integer logic, and control plane), or is any reconfigurable optical logic/routing fabric planned?
   - What inter-chip interconnect is planned for multi-card scale-out (PCIe Gen5/CXL, optical link, Ethernet/RDMA)?

## 4. Packaging, CI & Joint Maintenance
9. **Signed Multi-OS Artifacts:** Can vendor driver binaries (if kept closed) be published as checksummed, version-pinned release artifacts (`SHA256SUMS.txt` + `*.oci.json` with SemVer-Triplets) for Linux/Windows/macOS so CI stays reproducible without manual `.so` placement?
10. **Reference Simulator Alignment:** Should we keep `src-ts/ops.mts` + `src-ts/auto-calibrate.mts` aligned against real hardware tolerance envelopes (e.g., golden `bf16` test vectors from a live Gen2/Gen2+ board)?

## 5. Practical Recommendations for the CI / ABI Pain Points in ADR-0002–0004
Constructive patterns that eliminate the friction described in the upstream ADRs:

- **Keeping private driver source out of public CI (ADR-0002):** You do not need a Rust → C `cdylib` → Rust detour to avoid secret leakage. Instead:
  1. Keep the **ABI header pure C11** (`abi/qant_b8g_abi.h`, fixed-size structs with `_Static_assert`), versioned by magic + SemVer-Triplet.
  2. Build the private driver in its own **separate private repo** with zero shared secrets in the public repo.
  3. Publish **only compiled, signed release artifacts** (`SHA256SUMS.txt` + `*.oci.json`) to a release channel or private registry; public CI fetches the pinned artifact only for optional hardware-in-the-loop jobs (never exposing source or credentials to PR forks).
  4. Use a **reusable workflow gate** (like `baseline-gate.yml`) with `permissions: contents: read`, `actions/checkout@v7`, `timeout-minutes: 15`, and step timings so public PRs stay fast and safe.
- **Avoiding duplicate runtime symbols & manual `.so` placement (ADR-0002):** Expose a single flat C11 ring ABI (`init`, `submit`, `drain`, `close`) rather than linking two Rust `cdylib`/`staticlib` runtimes together. That removes symbol collisions and lets the host load the driver dynamically as a leaf plugin across Linux, Windows, and macOS.
- **Replacing manual DLPack & divergent APIs (ADR-0003 / ADR-0004):** Define one canonical zero-copy buffer view (`buffer`, `byteOffset`, `dtype`, `shape`, `strides`) over shared memory. Every language binding (C, TS, Rust, or Python if still needed by a customer) becomes a thin wrapper over that exact contract — zero drift between APIs and zero manual struct mirroring bugs.
- **Preventing silent C struct mismatch bugs (`dto.rs` comment):** Always pair every shared struct with compile-time `_Static_assert(sizeof(...) == ...)` checks (as in `abi/qant_b8g_abi.h`) and run a cross-OS build + `--selftest` matrix on every commit.

