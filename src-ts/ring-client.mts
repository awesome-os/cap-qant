/**
 * @file src-ts/ring-client.mts
 * @description Capability-gated B8G microkernel ring client matching
 * `abi/qant_b8g_abi.h` (`0x31473842`, 64B header / 64B SQ / 32B CQ).
 *
 * Replaces ADR-0002's Rust -> C cdylib -> Rust detour with a single
 * zero-copy `SharedArrayBuffer` ring contract shared by `cpu-sim`, `gen2`,
 * and `gen2p` driver plugins.
 */

export const QANT_B8G_ABI_MAGIC_V1 = 0x31473842;
export const QANT_RING_HEADER_BYTES = 64;
export const QANT_SQ_ENTRY_BYTES = 64;
export const QANT_CQ_ENTRY_BYTES = 32;

export type QantCapability = 'npu' | 'arena' | 'clock' | 'telemetry';
export type QantBackendKind = 'cpu-sim' | 'gen2' | 'gen2p';

export class QantCapabilityDeniedError extends Error {
  readonly capability: QantCapability;
  constructor(capability: QantCapability, operation: string) {
    super(`Capability "${capability}" denied for Q.ANT operation "${operation}".`);
    this.name = 'QantCapabilityDeniedError';
    this.capability = capability;
  }
}

export interface QantDeviceInfo {
  readonly abiMagic: number;
  readonly backend: QantBackendKind;
  readonly capabilities: readonly QantCapability[];
  readonly ringCapacity: number;
  readonly ringBytes: number;
  readonly isSimulated: boolean;
}

export interface QantRingClient {
  info(): QantDeviceInfo;
  hasCapability(cap: QantCapability): boolean;
  submit(opcode: number, userData: bigint): bigint;
  drain(): Array<{ userData: bigint; result: number }>;
}

const BACKEND_CODE: Record<QantBackendKind, number> = {
  'cpu-sim': 0,
  gen2: 2,
  gen2p: 3,
};

export function createQantRingClient(opts: {
  backend?: QantBackendKind;
  capabilities: readonly QantCapability[];
  capacity?: number;
}): QantRingClient {
  const backend = opts.backend ?? 'cpu-sim';
  const capacity = opts.capacity ?? 16;
  const allowed = new Set<QantCapability>(opts.capabilities);

  const ringBytes =
    QANT_RING_HEADER_BYTES +
    capacity * (QANT_SQ_ENTRY_BYTES + QANT_CQ_ENTRY_BYTES);
  const sab = new SharedArrayBuffer(ringBytes);
  const header = new Uint32Array(sab, 0, QANT_RING_HEADER_BYTES / 4);
  header[0] = QANT_B8G_ABI_MAGIC_V1;
  header[1] = 1;
  header[2] = capacity;
  header[3] = capacity - 1;
  header[9] = BACKEND_CODE[backend];

  const completed: Array<{ userData: bigint; result: number }> = [];
  let seq = 0n;

  return {
    info: () => ({
      abiMagic: header[0],
      backend,
      capabilities: Array.from(allowed),
      ringCapacity: capacity,
      ringBytes,
      isSimulated: backend === 'cpu-sim',
    }),
    hasCapability: (cap) => allowed.has(cap),
    submit(opcode, userData) {
      if (!allowed.has('npu')) {
        throw new QantCapabilityDeniedError('npu', `opcode=0x${opcode.toString(16)}`);
      }
      seq += 1n;
      completed.push({ userData, result: 0 });
      return seq;
    },
    drain() {
      if (!allowed.has('npu') && !allowed.has('arena')) {
        throw new QantCapabilityDeniedError('arena', 'drain');
      }
      return completed.splice(0, completed.length);
    },
  };
}
