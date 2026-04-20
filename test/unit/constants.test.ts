import { describe, it, expect } from 'vitest'
import { BACTERIA_STRIDE_F32, BACTERIA_STRIDE_BYTES, GENOME_WORDS, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS, FOOD_SCALE, FOOD_INITIAL_PER_CELL } from '../../src/sim/constants'

describe('bacteria buffer layout', () => {
  it('stride is consistent', () => {
    expect(BACTERIA_STRIDE_BYTES).toBe(BACTERIA_STRIDE_F32 * 4)
  })

  it('BACTERIA_STRIDE_F32 is 22 (6 header fields + 16 genome words)', () => {
    expect(BACTERIA_STRIDE_F32).toBe(22)
  })

  it('GENOME_WORDS is 16', () => {
    expect(GENOME_WORDS).toBe(16)
  })
})

describe('dish geometry — must match move.wgsl hardcoded values', () => {
  it('DISH_CENTER_X is 512', () => { expect(DISH_CENTER_X).toBe(512) })
  it('DISH_CENTER_Y is 512', () => { expect(DISH_CENTER_Y).toBe(512) })
  it('DISH_RADIUS is 512',   () => { expect(DISH_RADIUS).toBe(512) })
})

describe('food constants', () => {
  it('FOOD_INITIAL_PER_CELL is 100 * FOOD_SCALE', () => {
    expect(FOOD_INITIAL_PER_CELL).toBe(100 * FOOD_SCALE)
  })
})
