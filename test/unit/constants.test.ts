import { describe, it, expect } from 'vitest'
import { BACTERIA_STRIDE_F32, BACTERIA_STRIDE_BYTES, GENOME_WORDS, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS } from '../../src/sim/constants'

describe('bacteria buffer layout', () => {
  it('stride is consistent', () => {
    expect(BACTERIA_STRIDE_BYTES).toBe(BACTERIA_STRIDE_F32 * 4)
  })

  it('BACTERIA_STRIDE_F32 is 23 (6 header fields + 16 genome words + 1 food_reserve)', () => {
    expect(BACTERIA_STRIDE_F32).toBe(23)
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
