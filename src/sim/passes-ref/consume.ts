import { BACTERIA_STRIDE_F32 } from '../constants'
import { traitMetabolism } from '../genome'

const BASE_CONSUME_RATE = 1.0   // food units per tick at metabolism = 1.0
const ENERGY_PER_FOOD   = 10.0  // energy gained per food unit consumed

/** Returns [updatedBacterium, remainingFoodInCell] */
export function consumePass(
  bacterium: Float32Array,
  foodAtCell: number,
): [Float32Array, number] {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return [result, foodAtCell]  // dead

  const metabolismGene = bacterium[8]  // 6 + GENE_METABOLISM(2)
  const metabolism = traitMetabolism(metabolismGene)
  const desired = BASE_CONSUME_RATE * metabolism
  const consumed = Math.min(desired, Math.max(0, foodAtCell))

  result[2] = bacterium[2] + consumed * ENERGY_PER_FOOD
  return [result, foodAtCell - consumed]
}
