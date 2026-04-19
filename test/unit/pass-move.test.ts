import { describe, it, expect } from 'vitest'
import { movePass } from '../../src/sim/passes-ref/move'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'

const MAX_SPEED = 2.0  // pixels per tick at speed trait = 1.0

function makeBacterium(x: number, y: number, speedGene: number): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = x; buf[1] = y; buf[2] = 100; buf[3] = 1  // alive
  buf[6] = speedGene  // genome[0] = GENE_SPEED
  return buf
}

describe('movePass — analytical', () => {
  it('dead bacterium does not move', () => {
    const bac = makeBacterium(100, 100, 0xFFFFFFFF)
    bac[3] = 0  // dead
    const result = movePass(bac, { seed: 1, id: 0, tick: 0 })
    expect(result[0]).toBe(100)
    expect(result[1]).toBe(100)
  })

  it('stationary bacterium (speed gene=0) does not move', () => {
    const bac = makeBacterium(100, 100, 0)
    const result = movePass(bac, { seed: 1, id: 0, tick: 0 })
    expect(result[0]).toBeCloseTo(100)
    expect(result[1]).toBeCloseTo(100)
  })

  it('fast bacterium moves at most MAX_SPEED per tick', () => {
    const bac = makeBacterium(200, 512, 0xFFFFFFFF)  // inside circle (dist from center = 312)
    for (let id = 0; id < 100; id++) {
      const result = movePass(bac, { seed: 42, id, tick: 0 })
      const dx = result[0] - 200
      const dy = result[1] - 512
      const dist = Math.sqrt(dx*dx + dy*dy)
      expect(dist).toBeLessThanOrEqual(MAX_SPEED + 1e-4)  // cos²+sin² FP imprecision
    }
  })

  it('position is clamped to circular boundary', () => {
    const bac = makeBacterium(510, 510, 0xFFFFFFFF)
    for (let id = 0; id < 50; id++) {
      const result = movePass(bac, { seed: 7, id, tick: 0 })
      const dx = result[0] - 512
      const dy = result[1] - 512
      const dist = Math.sqrt(dx * dx + dy * dy)
      expect(dist).toBeLessThanOrEqual(512 + 1e-4)
    }
  })

  it('bacterium outside circle is projected onto circle boundary', () => {
    const bac = makeBacterium(1100, 512, 0xFFFFFFFF)
    const result = movePass(bac, { seed: 1, id: 0, tick: 0 })
    const dx = result[0] - 512
    const dy = result[1] - 512
    const dist = Math.sqrt(dx * dx + dy * dy)
    expect(dist).toBeLessThanOrEqual(512 + 1e-4)
  })

  it('all positions stay within circular boundary', () => {
    const bac = makeBacterium(512, 512, 0xFFFFFFFF)
    for (let id = 0; id < 100; id++) {
      const result = movePass(bac, { seed: 42, id, tick: 0 })
      const dx = result[0] - 512
      const dy = result[1] - 512
      const dist = Math.sqrt(dx * dx + dy * dy)
      expect(dist).toBeLessThanOrEqual(512 + 1e-4)
    }
  })

  it('is deterministic for same seed+id+tick', () => {
    const bac = makeBacterium(512, 512, 0x80000000)
    const r1 = movePass(bac, { seed: 1, id: 5, tick: 3 })
    const r2 = movePass(bac, { seed: 1, id: 5, tick: 3 })
    expect(r1[0]).toBe(r2[0])
    expect(r1[1]).toBe(r2[1])
  })

  it('returns a new Float32Array (does not mutate input)', () => {
    const bac = makeBacterium(512, 512, 0xFFFFFFFF)
    const result = movePass(bac, { seed: 1, id: 0, tick: 0 })
    expect(result).not.toBe(bac)
    expect(bac[0]).toBe(512)  // original unchanged
  })
})
