/**
 * @file src-ts/capability.mts
 * @description Native Capability facade (`io.github.awesome-os.cap-qant`).
 */
import manifestJson from '../manifest.json' with { type: 'json' };
import {
  QANT_B8G_ABI_MAGIC_V1,
  QANT_CQ_ENTRY_BYTES,
  QANT_RING_HEADER_BYTES,
  QANT_SQ_ENTRY_BYTES,
  biasAdd,
  createFloat32Tensor,
  createQantRingClient,
  createTensorView,
  dft1d,
  elementwiseAdd,
  elementwiseMul,
  layerNorm,
  linear,
  maxPool2d,
  relu,
} from './index.mts';

export const capabilityManifest = manifestJson;

export function createQantCapability() {
  return {
    'qant.abiMagic': () => QANT_B8G_ABI_MAGIC_V1,
    'qant.ringLayout': () => ({
      headerBytes: QANT_RING_HEADER_BYTES,
      sqEntryBytes: QANT_SQ_ENTRY_BYTES,
      cqEntryBytes: QANT_CQ_ENTRY_BYTES,
    }),
    'qant.createRingClient': createQantRingClient,
    'qant.createTensorView': createTensorView,
    'qant.createFloat32Tensor': createFloat32Tensor,
    'qant.biasAdd': biasAdd,
    'qant.linear': linear,
    'qant.elementwiseAdd': elementwiseAdd,
    'qant.elementwiseMul': elementwiseMul,
    'qant.relu': relu,
    'qant.layerNorm': layerNorm,
    'qant.maxPool2d': maxPool2d,
    'qant.dft1d': dft1d,
  };
}
