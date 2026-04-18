import { rngForBacterium } from '../rng'
import { BACTERIA_STRIDE_F32, SIM_WIDTH, SIM_HEIGHT, STREAM_MOVE } from '../constants'
import { traitSpeed } from '../genome'

const MAX_SPEED = 2.0  // pixels per tick at speed trait = 1.0

interface RngCtx { seed: number; id: number; tick: number }

export function movePass(bacterium: Float32Array, ctx: RngCtx): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result  // dead — no movement

  const speedGene = bacterium[6]  // GENE_SPEED = 0, offset 6+0
  const speed = traitSpeed(speedGene) * MAX_SPEED

  if (speed === 0) return result

  const rng = rngForBacterium(ctx.seed, ctx.id, ctx.tick, STREAM_MOVE)
  // Map rng[0] to angle [0, 2π)
  const angle = (rng[0] / 0xFFFFFFFF) * 2 * Math.PI

  result[0] = Math.max(0, Math.min(SIM_WIDTH,  bacterium[0] + Math.cos(angle) * speed))
  result[1] = Math.max(0, Math.min(SIM_HEIGHT, bacterium[1] + Math.sin(angle) * speed))
  return result
}
