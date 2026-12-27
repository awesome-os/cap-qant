/**
 * @file abi/qant_b8g_abi.h
 * @brief Awesome-OS B8G microkernel ABI for Q.ANT NPU workloads (replaces ADR-0002
 *        Rust -> C cdylib -> Rust detour and ADR-0003 manual DLPack bindings).
 *
 * Frame layout matches `stealify_b8g_abi.h`:
 *   - Magic:   0x31473842 ('B8G1')
 *   - Header:  64 bytes
 *   - SQE:     64 bytes
 *   - CQE:     32 bytes
 *
 * Proprietary hardware drivers (`gen2`, `gen2p`) implement ONLY this leaf
 * ring contract as an isolated driver plugin — zero source leakage into CI,
 * zero duplicate Rust stdlib symbols, zero Python/NumPy/PyO3 overhead.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef QANT_B8G_ABI_H
#define QANT_B8G_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QANT_B8G_ABI_MAGIC_V1   0x31473842u /* 'B8G1' */
#define QANT_B8G_ABI_VERSION_V1 1u

#define QANT_RING_HEADER_BYTES  64u
#define QANT_SQ_ENTRY_BYTES     64u
#define QANT_CQ_ENTRY_BYTES     32u

/* Capability bits */
#define QANT_CAP_NPU            (1u << 0)
#define QANT_CAP_ARENA          (1u << 1)
#define QANT_CAP_CLOCK          (1u << 2)
#define QANT_CAP_TELEMETRY      (1u << 3)

/* Hardware generation / backend IDs */
#define QANT_BACKEND_CPU_SIM    0u
#define QANT_BACKEND_GEN2       2u
#define QANT_BACKEND_GEN2P      3u

/* NPU opcodes (Plane 2 data-plane contract) */
#define QANT_OP_NOP             0x0000u
#define QANT_OP_DEVICE_INFO     0x0001u
#define QANT_OP_BIAS_ADD        0x0101u
#define QANT_OP_LINEAR          0x0102u
#define QANT_OP_CONV2D          0x0103u
#define QANT_OP_ELEMENTWISE     0x0104u
#define QANT_OP_NON_LINEAR      0x0105u
#define QANT_OP_NORM            0x0106u
#define QANT_OP_POOLING         0x0107u
#define QANT_OP_DFT             0x0108u
#define QANT_OP_SCALED_PERIODIC_NL 0x0109u

/* Device capability enum mirroring upstream QantDeviceCapability (dto.rs) */
#define QANT_DEV_CAP_MUL          (1u << 0)
#define QANT_DEV_CAP_NON_LIN      (1u << 1)
#define QANT_DEV_CAP_DFT          (1u << 2)
#define QANT_DEV_CAP_MEM_HANDLING (1u << 3)

/* Tensor element dtypes (replaces DLPack DLDataType + NumPy dtype) */
#define QANT_DTYPE_F32          1u
#define QANT_DTYPE_F16          2u
#define QANT_DTYPE_F64          3u
#define QANT_DTYPE_I32          4u
#define QANT_DTYPE_BF16         5u /* Real Gen2 / Gen2+ hardware dtype */

/* Telemetry structs mirroring upstream dto.rs (#[repr(C)]) */
typedef struct QantPerformanceCounterInfo {
  double timebased_counter; /* seconds since last reset */
  double stalling_counter;  /* idle/stalling seconds */
} QantPerformanceCounterInfo;

typedef struct QantSensorInfo {
  double temp_pd1;
  double temp_pd2;
  double temp_pd3;
  double temp_dac_1;
  double temp_dac_2;
  double voltage_1v8;
  double voltage_3v3;
  double voltage_6v0_1;
  double voltage_6v0_2;
  double voltage_6v2;
  double voltage_6v5;
  double voltage_8v0_1;
  double voltage_8v0_2;
  double voltage_12v;
  double voltage_12v5;
  double voltage_n12v5;
  double current_12v;
} QantSensorInfo;

typedef struct QantRingHeader {
  uint32_t abi_magic;
  uint32_t abi_version;
  uint32_t ring_capacity;
  uint32_t ring_mask;
  uint32_t sq_head;
  uint32_t sq_tail;
  uint32_t cq_head;
  uint32_t cq_tail;
  uint32_t capability_mask;
  uint32_t backend_kind;
  uint32_t dropped_cq;
  uint32_t flags;
  uint32_t epoch;
  uint32_t reserved[3];
} QantRingHeader;

typedef struct QantSqEntry {
  uint16_t opcode;
  uint16_t dtype;
  uint32_t capability;
  uint64_t user_data;
  uint64_t src_offset;
  uint64_t dst_offset;
  uint64_t aux_offset;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags;
  uint64_t reserved;
} QantSqEntry;

typedef struct QantCqEntry {
  uint64_t user_data;
  int32_t  result;
  uint32_t flags;
  uint32_t backend_kind;
  uint32_t reserved;
  uint64_t completed_at_ns;
} QantCqEntry;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(QantRingHeader) == QANT_RING_HEADER_BYTES, "QantRingHeader must be 64B");
_Static_assert(sizeof(QantSqEntry) == QANT_SQ_ENTRY_BYTES, "QantSqEntry must be 64B");
_Static_assert(sizeof(QantCqEntry) == QANT_CQ_ENTRY_BYTES, "QantCqEntry must be 32B");
_Static_assert(sizeof(QantPerformanceCounterInfo) == 16u, "QantPerformanceCounterInfo must be 16B");
_Static_assert(sizeof(QantSensorInfo) == 136u, "QantSensorInfo must be 136B (17 doubles)");
#endif

#ifdef __cplusplus
}
#endif

#endif /* QANT_B8G_ABI_H */
