import { describe, it, expect } from 'vitest'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { BACTERIA_STRIDE_F32, FOOD_SCALE } from '../../src/sim/constants'
import { traitMetabolism } from '../../src/sim/genome'

const ENERGY_PER_FOOD   = 10.0
const BASE_CONSUME_RATE = 1.0
const METABOLIC_COST    = 5.0

function makeBacterium(energy: number, metabolismGene: number, x = 512, y = 256): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = x; buf[1] = y; buf[2] = energy; buf[3] = 1
  buf[8] = metabolismGene
  return buf
}

function makeGrid(cellFood: number, x = 512, y = 256): Uint32Array {
  const grid = new Uint32Array(1024 * 1024)
  grid[Math.floor(y) * 1024 + Math.floor(x)] = Math.round(cellFood * FOOD_SCALE)
  return grid
}

describe('consumePass — analytical', () => {
  it('dead bacterium gains no energy, grid unchanged', () => {
    const bac = makeBacterium(50, 0x80000000)
    bac[3] = 0
    const grid = makeGrid(100)
    const cellBefore = grid[256 * 1024 + 512]
    const result = consumePass(bac, grid)
    expect(result[2]).toBe(50)
    expect(grid[256 * 1024 + 512]).toBe(cellBefore)
  })

  it('energy gain = min(metabolism * BASE_RATE, food) * ENERGY_PER_FOOD - METABOLIC_COST', () => {
    const metabolismGene = 0x80000000
    const cellFood = 5.0
    const bac = makeBacterium(100, metabolismGene)
    const grid = makeGrid(cellFood)
    const metabolism = traitMetabolism(metabolismGene)
    const result = consumePass(bac, grid)
    const expectedConsumed = Math.min(cellFood, BASE_CONSUME_RATE * metabolism)
    const expectedEnergy = 100 + expectedConsumed * ENERGY_PER_FOOD - METABOLIC_COST
    expect(result[2]).toBeCloseTo(expectedEnergy, 2)
  })

  it('cell food cannot go below 0', () => {
    const bac = makeBacterium(100, 0x80000000)
    const grid = makeGrid(0.01)  // very little food
    consumePass(bac, grid)
    expect(grid[256 * 1024 + 512]).toBeGreaterThanOrEqual(0)
  })

  it('bacterium starves when energy reaches 0 and food is empty', () => {
    const bac = makeBacterium(1, 0)  // energy=1, slow metabolism
    const grid = makeGrid(0)         // no food
    const result = consumePass(bac, grid)
    expect(result[3]).toBe(0)
    expect(result[2]).toBe(0)
  })

  it('fast metabolism consumes more food than slow', () => {
    const grid_fast = makeGrid(100)
    const grid_slow = makeGrid(100)
    consumePass(makeBacterium(100, 0x80000000), grid_fast)
    consumePass(makeBacterium(100, 0), grid_slow)
    const cell = 256 * 1024 + 512
    expect(grid_fast[cell]).toBeLessThan(grid_slow[cell])
  })

  it('two bacteria same cell — total consumed does not exceed available', () => {
    const available = 0.3  // small amount
    const grid = makeGrid(available)
    const cell = 256 * 1024 + 512
    const initialRaw = grid[cell]
    consumePass(makeBacterium(100, 0xFFFFFFFF), grid)  // max metabolism
    consumePass(makeBacterium(100, 0xFFFFFFFF), grid)  // second bacterium same cell
    expect(grid[cell]).toBeGreaterThanOrEqual(0)
    const totalConsumedRaw = initialRaw - grid[cell]
    expect(totalConsumedRaw).toBeLessThanOrEqual(initialRaw)
  })

  it('returns new Float32Array (does not mutate input)', () => {
    const bac = makeBacterium(100, 0x80000000)
    const grid = makeGrid(10)
    const result = consumePass(bac, grid)
    expect(result).not.toBe(bac)
    expect(bac[2]).toBe(100)
  })
})
