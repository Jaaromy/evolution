import { rngForBacterium } from '../rng'
import { BACTERIA_STRIDE_F32, STREAM_DEATH } from '../constants'

const HILL_K = 0.3   // half-maximal stressor concentration
const HILL_N = 2.0   // Hill coefficient

interface RngCtx { seed: number; id: number; tick: number }

function hillDeathProb(stressor: number, resistance: number): number {
  if (stressor <= 0) return 0
  const sn = Math.pow(stressor, HILL_N)
  const kn = Math.pow(HILL_K, HILL_N)
  return (sn / (kn + sn)) * (1 - resistance)
}

export function stressPass(
  bacterium: Float32Array,
  stressorLevel: number,
  ctx: RngCtx,
): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result  // already dead

  // Read resistance gene: divide float32 value directly (no >>> 0 truncation)
  // so that buf[7]=0xFFFFFFFF (stored as float32≈4294967296) maps to resistance≈1.0
  const resistance = Math.min(1.0, bacterium[7] / 0xFFFFFFFF)
  const pDeath = hillDeathProb(stressorLevel, resistance)

  // Integer threshold comparison — matches WGSL bit-exactly
  const threshold = Math.round(pDeath * 0xFFFFFFFF) >>> 0
  const rng = rngForBacterium(ctx.seed, ctx.id, ctx.tick, STREAM_DEATH)
  if ((rng[0] >>> 0) < threshold) {
    result[3] = 0  // die
    result[2] = 0  // energy drops to 0
  }
  return result
}
