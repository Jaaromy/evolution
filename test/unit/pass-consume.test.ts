import { describe, it, expect } from 'vitest'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'
import { traitMetabolism } from '../../src/sim/genome'

const ENERGY_PER_FOOD = 10.0
const BASE_CONSUME_RATE = 1.0

function makeBacterium(energy: number, metabolismGene: number): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = 0; buf[1] = 0; buf[2] = energy; buf[3] = 1  // alive
  buf[8] = metabolismGene  // index 6 + GENE_METABOLISM(2) = 8
  return buf
}

describe('consumePass — analytical', () => {
  it('dead bacterium gains no energy, food unchanged', () => {
    const bac = makeBacterium(50, 0x80000000)
    bac[3] = 0  // dead
    const [result, remaining] = consumePass(bac, 100)
    expect(result[2]).toBe(50)
    expect(remaining).toBe(100)
  })

  it('energy gain = min(metabolism * BASE_RATE, food) * ENERGY_PER_FOOD', () => {
    const metabolismGene = 0x80000000  // mid-range metabolism ~1.25
    const bac = makeBacterium(0, metabolismGene)
    const metabolism = traitMetabolism(metabolismGene)
    const food = 5.0
    const [result, remainingFood] = consumePass(bac, food)
    const expectedConsumed = Math.min(food, BASE_CONSUME_RATE * metabolism)
    expect(result[2]).toBeCloseTo(expectedConsumed * ENERGY_PER_FOOD, 4)
    expect(remainingFood).toBeCloseTo(food - expectedConsumed, 4)
  })

  it('food cell cannot go negative', () => {
    const bac = makeBacterium(0, 0x80000000)
    const [, remaining] = consumePass(bac, 0.1)
    expect(remaining).toBeGreaterThanOrEqual(0)
  })

  it('fast metabolism consumes more food than slow', () => {
    const bac_fast = makeBacterium(0, 0x80000000)
    const bac_slow = makeBacterium(0, 0)
    const food = 100
    const [res_fast] = consumePass(bac_fast, food)
    const [res_slow] = consumePass(bac_slow, food)
    expect(res_fast[2]).toBeGreaterThan(res_slow[2])
  })

  it('returns new Float32Array (does not mutate input)', () => {
    const bac = makeBacterium(0, 0x80000000)
    const [result] = consumePass(bac, 10)
    expect(result).not.toBe(bac)
    expect(bac[2]).toBe(0)  // original energy unchanged
  })
})
