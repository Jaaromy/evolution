import { rngForBacterium } from '../rng'
import { BACTERIA_STRIDE_F32, GENOME_WORDS, STREAM_MUTATE } from '../constants'
import { GENE_REPRODUCTION, traitReproduction, mutateGenome } from '../genome'

const BASE_THRESHOLD = 200

interface RngCtx { seed: number; id: number; tick: number }

/** Returns [updatedParent, child | null]. child gets id=nextId. */
export function reproducePass(
  bacterium: Float32Array,
  ctx: RngCtx,
  nextId: number,
  baseThreshold = BASE_THRESHOLD,
  mutationRate = 0,
): [Float32Array, Float32Array | null] {
  const parent = new Float32Array(bacterium)
  if (parent[3] === 0) return [parent, null]  // dead

  const reproGene = bacterium[6 + GENE_REPRODUCTION]
  const threshold = traitReproduction(reproGene) * baseThreshold
  if (parent[2] < threshold) return [parent, null]

  // Reproduce: split energy and food
  parent[2] = parent[2] / 2
  parent[22] = parent[22] / 2

  const child = new Float32Array(BACTERIA_STRIDE_F32)
  child[0] = parent[0]   // same position as parent
  child[1] = parent[1]
  child[2] = parent[2]   // half energy
  child[3] = 1           // alive
  child[4] = nextId
  child[5] = bacterium[4]  // parent_id = parent's id field
  child[22] = parent[22]   // child gets same food as parent after split

  // Copy genome words from Float32Array → Uint32Array.
  // Genome words are integer-valued floats (written as u32, stored in f32 buffer);
  // ToUint32 conversion is lossless for values that are exactly float32-representable.
  const rng = rngForBacterium(ctx.seed, ctx.id, ctx.tick, STREAM_MUTATE)
  const parentGenome = new Uint32Array(GENOME_WORDS)
  for (let i = 0; i < GENOME_WORDS; i++) {
    parentGenome[i] = bacterium[6 + i]
  }
  const mutated = mutateGenome(parentGenome, rng, mutationRate)
  for (let i = 0; i < GENOME_WORDS; i++) {
    child[6 + i] = mutated[i]
  }

  return [parent, child]
}
