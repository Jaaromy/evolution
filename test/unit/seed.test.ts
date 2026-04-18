import { describe, it, expect } from 'vitest'
import { buildSeedData } from '../../src/sim/seed'
import { BACTERIA_STRIDE_F32, SIM_WIDTH, SIM_HEIGHT } from '../../src/sim/constants'

describe('buildSeedData', () => {
  it('returns correct buffer length for requested count', () => {
    const data = buildSeedData(64, 42)
    expect(data.length).toBe(64 * BACTERIA_STRIDE_F32)
  })

  it('all bacteria are alive', () => {
    const data = buildSeedData(8, 0)
    for (let i = 0; i < 8; i++) {
      expect(data[i * BACTERIA_STRIDE_F32 + 3]).toBe(1)
    }
  })

  it('positions are within simulation bounds', () => {
    const data = buildSeedData(16, 1)
    for (let i = 0; i < 16; i++) {
      const base = i * BACTERIA_STRIDE_F32
      expect(data[base + 0]).toBeGreaterThanOrEqual(0)
      expect(data[base + 0]).toBeLessThanOrEqual(SIM_WIDTH)
      expect(data[base + 1]).toBeGreaterThanOrEqual(0)
      expect(data[base + 1]).toBeLessThanOrEqual(SIM_HEIGHT)
    }
  })

  it('bacteria start with positive energy', () => {
    const data = buildSeedData(4, 0)
    for (let i = 0; i < 4; i++) {
      expect(data[i * BACTERIA_STRIDE_F32 + 2]).toBeGreaterThan(0)
    }
  })

  it('same seed produces identical output', () => {
    const a = buildSeedData(32, 0xDEADBEEF)
    const b = buildSeedData(32, 0xDEADBEEF)
    expect(Array.from(a)).toEqual(Array.from(b))
  })

  it('different seeds produce different output', () => {
    const a = buildSeedData(32, 1)
    const b = buildSeedData(32, 2)
    expect(Array.from(a)).not.toEqual(Array.from(b))
  })
})
