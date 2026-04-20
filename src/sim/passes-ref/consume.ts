import { traitMetabolism } from '../genome'
import { FOOD_SCALE } from '../constants'

const BASE_CONSUME_RATE = 1.0
const ENERGY_PER_FOOD   = 10.0
const METABOLIC_COST    = 5.0

export function consumePass(
  bacterium: Float32Array,
  foodGrid: Uint32Array,
  metabolicCost = METABOLIC_COST,
): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result

  const metabolismGene = bacterium[8]
  const metabolism = traitMetabolism(metabolismGene)
  const desiredRaw = Math.round(BASE_CONSUME_RATE * metabolism * FOOD_SCALE)

  const x = Math.max(0, Math.min(1023, Math.floor(bacterium[0])))
  const y = Math.max(0, Math.min(1023, Math.floor(bacterium[1])))
  const cell = y * 1024 + x

  const available = foodGrid[cell]
  const consumedRaw = Math.min(desiredRaw, available)
  foodGrid[cell] -= consumedRaw

  const consumed = consumedRaw / FOOD_SCALE
  const newEnergy = bacterium[2] + consumed * ENERGY_PER_FOOD - metabolicCost
  if (newEnergy <= 0) {
    result[2] = 0
    result[3] = 0
  } else {
    result[2] = newEnergy
  }
  return result
}
