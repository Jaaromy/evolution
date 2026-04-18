import { describe, it, expect } from 'vitest'
import {
  GENOME_SIZE,
  GENE_SPEED, GENE_RESISTANCE, GENE_METABOLISM, GENE_REPRODUCTION,
  traitSpeed, traitResistance, traitMetabolism, traitReproduction,
  mutateGenome,
} from '../../src/sim/genome'
import { rngForBacterium } from '../../src/sim/rng'

describe('genome constants', () => {
  it('GENOME_SIZE is 16', () => expect(GENOME_SIZE).toBe(16))
})

describe('trait decoders', () => {
  it('traitSpeed: gene=0 → 0.0, gene=0xFFFFFFFF → 1.0', () => {
    expect(traitSpeed(0)).toBeCloseTo(0.0)
    expect(traitSpeed(0xFFFFFFFF)).toBeCloseTo(1.0)
  })

  it('traitResistance: gene=0 → 0.0, gene=0x80000000 → ~0.5', () => {
    expect(traitResistance(0)).toBeCloseTo(0.0)
    expect(traitResistance(0x80000000)).toBeCloseTo(0.5, 2)
  })

  it('traitMetabolism: gene=0 → min (0.5), gene=0xFFFFFFFF → max (2.0)', () => {
    expect(traitMetabolism(0)).toBeCloseTo(0.5)
    expect(traitMetabolism(0xFFFFFFFF)).toBeCloseTo(2.0)
  })
})

describe('mutateGenome', () => {
  it('with mutation_rate=0 genome unchanged', () => {
    const genome = new Uint32Array(GENOME_SIZE).fill(0xABCDEF12)
    const rng: [number, number, number, number] = [0, 0, 0, 0]
    const mutated = mutateGenome(genome, rng, 0)
    expect(Array.from(mutated)).toEqual(Array.from(genome))
  })

  it('with mutation_rate=1 at least some genes mutated', () => {
    const genome = new Uint32Array(GENOME_SIZE).fill(0)
    const rng = rngForBacterium(99, 0, 0, 2)
    const mutated = mutateGenome(genome, rng, 1.0)
    let diffCount = 0
    for (let i = 0; i < GENOME_SIZE; i++) {
      if (mutated[i] !== genome[i]) diffCount++
    }
    expect(diffCount).toBeGreaterThan(0)
  })

  it('is deterministic given same rng', () => {
    const genome = new Uint32Array(GENOME_SIZE).fill(0x12345678)
    const rng1 = rngForBacterium(7, 3, 5, 2)
    const rng2 = rngForBacterium(7, 3, 5, 2)
    expect(Array.from(mutateGenome(genome, rng1, 0.01))).toEqual(
      Array.from(mutateGenome(genome, rng2, 0.01))
    )
  })
})
