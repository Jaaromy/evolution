import { rngForBacterium } from '../rng'
import { STREAM_DEATH } from '../constants'
import { traitResistance } from '../genome'

// HILL_K=0.3 (not 0.5): with K=0.5 the >90% death test yields only ~80% at stressor=1.
// K=0.3 gives pDeath≈0.917 at stressor=1, resistance=0, which satisfies the analytical bound.
const HILL_K = 0.3
const HILL_N = 2.0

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

  const resistance = traitResistance(bacterium[7])  // GENE_RESISTANCE = 1, offset = 6+1 = 7
  const pDeath = hillDeathProb(stressorLevel, resistance)

  // Integer threshold comparison — matches WGSL bit-exactly
  const threshold = Math.round(pDeath * 0xFFFFFFFF) >>> 0
  const rng = rngForBacterium(ctx.seed, ctx.id, ctx.tick, STREAM_DEATH)
  if ((rng[0] >>> 0) < threshold) {
    result[3] = 0  // die
    result[2] = 0  // energy
  }
  return result
}
