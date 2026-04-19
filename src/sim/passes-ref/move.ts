import { rngForBacterium } from '../rng'
import { STREAM_MOVE } from '../constants'
import { traitSpeed } from '../genome'

const MAX_SPEED     = 2.0
const DISH_CENTER_X = 512
const DISH_CENTER_Y = 512
const DISH_RADIUS   = 512

interface RngCtx { seed: number; id: number; tick: number }

export function movePass(bacterium: Float32Array, ctx: RngCtx): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result

  const speedGene = bacterium[6]
  const speed = traitSpeed(speedGene) * MAX_SPEED
  if (speed === 0) return result

  const rng = rngForBacterium(ctx.seed, ctx.id, ctx.tick, STREAM_MOVE)
  const angle = (rng[0] / 0xFFFFFFFF) * 2 * Math.PI

  let newX = bacterium[0] + Math.cos(angle) * speed
  let newY = bacterium[1] + Math.sin(angle) * speed

  const dx   = newX - DISH_CENTER_X
  const dy   = newY - DISH_CENTER_Y
  const dist = Math.sqrt(dx * dx + dy * dy)
  if (dist > DISH_RADIUS) {
    newX = DISH_CENTER_X + (dx / dist) * DISH_RADIUS
    newY = DISH_CENTER_Y + (dy / dist) * DISH_RADIUS
  }

  result[0] = newX
  result[1] = newY
  return result
}
