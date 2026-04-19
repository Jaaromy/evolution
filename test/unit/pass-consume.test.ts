import { describe, it, expect } from 'vitest'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'
import { traitMetabolism } from '../../src/sim/genome'

const ENERGY_PER_FOOD  = 10.0
const BASE_CONSUME_RATE = 1.0
const METABOLIC_COST   = 5.0

function makeBacterium(energy: number, metabolismGene: number, food = 200): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = 0; buf[1] = 0; buf[2] = energy; buf[3] = 1  // alive
  buf[8]  = metabolismGene  // index 6 + GENE_METABOLISM(2) = 8
  buf[22] = food            // food_reserve
  return buf
}

describe('consumePass — analytical', () => {
  it('dead bacterium gains no energy, food unchanged', () => {
    const bac = makeBacterium(50, 0x80000000, 100)
    bac[3] = 0  // dead
    const result = consumePass(bac)
    expect(result[2]).toBe(50)
    expect(result[22]).toBe(100)
  })

  it('energy gain = min(metabolism * BASE_RATE, food) * ENERGY_PER_FOOD - METABOLIC_COST', () => {
    const metabolismGene = 0x80000000  // mid-range metabolism ~1.25
    const food = 5.0
    const bac = makeBacterium(100, metabolismGene, food)
    const metabolism = traitMetabolism(metabolismGene)
    const result = consumePass(bac)
    const expectedConsumed = Math.min(food, BASE_CONSUME_RATE * metabolism)
    const expectedEnergy = 100 + expectedConsumed * ENERGY_PER_FOOD - METABOLIC_COST
    expect(result[2]).toBeCloseTo(expectedEnergy, 4)
    expect(result[22]).toBeCloseTo(food - expectedConsumed, 4)
  })

  it('food_reserve cannot go negative', () => {
    const bac = makeBacterium(100, 0x80000000, 0.1)
    const result = consumePass(bac)
    expect(result[22]).toBeGreaterThanOrEqual(0)
  })

  it('bacterium starves when energy reaches 0', () => {
    const bac = makeBacterium(1, 0, 0)  // energy=1, no food, slow metabolism
    const result = consumePass(bac)
    expect(result[3]).toBe(0)   // dead
    expect(result[2]).toBe(0)
  })

  it('fast metabolism consumes more food than slow', () => {
    const bac_fast = makeBacterium(100, 0x80000000, 100)
    const bac_slow = makeBacterium(100, 0, 100)
    const res_fast = consumePass(bac_fast)
    const res_slow = consumePass(bac_slow)
    expect(res_fast[22]).toBeLessThan(res_slow[22])
  })

  it('returns new Float32Array (does not mutate input)', () => {
    const bac = makeBacterium(100, 0x80000000, 10)
    const result = consumePass(bac)
    expect(result).not.toBe(bac)
    expect(bac[2]).toBe(100)  // original energy unchanged
  })
})
