import { traitMetabolism } from '../genome'

const BASE_CONSUME_RATE = 1.0   // food units per tick at metabolism = 1.0
const ENERGY_PER_FOOD   = 10.0  // energy gained per food unit consumed
const METABOLIC_COST    = 5.0   // energy drained per tick regardless of food

/** Returns updatedBacterium (food_reserve at slot 22 is decremented in-place). */
export function consumePass(bacterium: Float32Array, metabolicCost = METABOLIC_COST): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result  // dead

  const metabolismGene = bacterium[8]  // 6 + GENE_METABOLISM(2)
  const metabolism = traitMetabolism(metabolismGene)
  const food = bacterium[22]
  const desired = BASE_CONSUME_RATE * metabolism
  const consumed = Math.min(desired, Math.max(0, food))

  result[22] = Math.max(0, food - consumed)

  const newEnergy = bacterium[2] + consumed * ENERGY_PER_FOOD - metabolicCost
  if (newEnergy <= 0) {
    result[2] = 0
    result[3] = 0  // starved — mark dead
  } else {
    result[2] = newEnergy
  }
  return result
}
