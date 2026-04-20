import { BACTERIA_STRIDE_F32, GENOME_WORDS, SIM_WIDTH, SIM_HEIGHT } from './constants'

const INITIAL_ENERGY = 100.0

function mulberry32(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), 1 | s)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0
    return (t ^ (t >>> 14)) >>> 0
  }
}

export function buildSeedData(count: number, seed: number): Float32Array {
  const data = new Float32Array(count * BACTERIA_STRIDE_F32)
  const rng = mulberry32(seed)

  for (let i = 0; i < count; i++) {
    const base = i * BACTERIA_STRIDE_F32
    data[base + 0] = (rng() / 0xFFFFFFFF) * SIM_WIDTH
    data[base + 1] = (rng() / 0xFFFFFFFF) * SIM_HEIGHT
    data[base + 2] = INITIAL_ENERGY
    data[base + 3] = 1
    for (let g = 0; g < GENOME_WORDS; g++) {
      data[base + 6 + g] = rng()
    }
  }
  return data
}

export function seedBacteria(
  device: GPUDevice,
  buffer: GPUBuffer,
  count: number,
  seed: number,
): void {
  const data = buildSeedData(count, seed)
  device.queue.writeBuffer(buffer, 0, data)
}
