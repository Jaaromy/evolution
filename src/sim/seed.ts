import { BACTERIA_STRIDE_F32, GENOME_WORDS, SIM_WIDTH, SIM_HEIGHT } from './constants'

const INITIAL_ENERGY = 100.0
const INITIAL_FOOD   = 200.0  // food reserve per bacterium (slot 22)

// Mulberry32 — fast deterministic 32-bit PRNG
function mulberry32(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), 1 | s)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0
    return (t ^ (t >>> 14)) >>> 0
  }
}

/** Returns a Float32Array of `count` live bacteria laid out by BACTERIA_STRIDE_F32. */
export function buildSeedData(count: number, seed: number): Float32Array {
  const data = new Float32Array(count * BACTERIA_STRIDE_F32)
  const rng = mulberry32(seed)

  for (let i = 0; i < count; i++) {
    const base = i * BACTERIA_STRIDE_F32
    data[base + 0] = (rng() / 0xFFFFFFFF) * SIM_WIDTH   // x
    data[base + 1] = (rng() / 0xFFFFFFFF) * SIM_HEIGHT  // y
    data[base + 2] = INITIAL_ENERGY                       // energy
    data[base + 3] = 1                                    // alive
    data[base + 22] = INITIAL_FOOD                        // food_reserve
    // genome words [6..21]: random initial genomes
    for (let g = 0; g < GENOME_WORDS; g++) {
      data[base + 6 + g] = rng()
    }
  }
  return data
}

/** Upload seed data to a GPU buffer. */
export function seedBacteria(
  device: GPUDevice,
  buffer: GPUBuffer,
  count: number,
  seed: number,
): void {
  const data = buildSeedData(count, seed)
  device.queue.writeBuffer(buffer, 0, data)
}
