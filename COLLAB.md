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
