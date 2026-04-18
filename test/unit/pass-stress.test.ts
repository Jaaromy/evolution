import { describe, it, expect } from 'vitest'
import { stressPass } from '../../src/sim/passes-ref/stress'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'

function makeBacterium(resistanceGene: number): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0]=0; buf[1]=0; buf[2]=100; buf[3]=1  // alive
  buf[7] = resistanceGene  // index 6 + GENE_RESISTANCE(1) = 7
  return buf
}

describe('stressPass — Hill equation', () => {
  it('full resistance (gene=0xFFFFFFFF) → always survives high stressor', () => {
    const bac = makeBacterium(0xFFFFFFFF)
    let deaths = 0
    for (let id = 0; id < 1000; id++) {
      const r = stressPass(bac, 1.0, { seed: 42, id, tick: 0 })
      if (r[3] === 0) deaths++
    }
    expect(deaths).toBe(0)
  })

  it('zero stressor → no deaths regardless of resistance', () => {
    const bac = makeBacterium(0)
    for (let id = 0; id < 100; id++) {
      const r = stressPass(bac, 0.0, { seed: 1, id, tick: 0 })
      expect(r[3]).toBe(1)  // still alive
    }
  })

  it('zero resistance + max stressor → >90% death rate in 1000 trials', () => {
    const bac = makeBacterium(0)
    let deaths = 0
    for (let id = 0; id < 1000; id++) {
      const r = stressPass(bac, 1.0, { seed: 99, id, tick: 0 })
      if (r[3] === 0) deaths++
    }
    expect(deaths / 1000).toBeGreaterThan(0.90)
  })

  it('dead bacterium stays dead', () => {
    const bac = makeBacterium(0)
    bac[3] = 0
    const r = stressPass(bac, 1.0, { seed: 1, id: 0, tick: 0 })
    expect(r[3]).toBe(0)
  })

  it('is deterministic for same seed+id+tick', () => {
    const bac = makeBacterium(0x80000000)
    const r1 = stressPass(bac, 0.7, { seed: 5, id: 3, tick: 10 })
    const r2 = stressPass(bac, 0.7, { seed: 5, id: 3, tick: 10 })
    expect(r1[3]).toBe(r2[3])
  })

  it('returns new Float32Array (does not mutate input)', () => {
    const bac = makeBacterium(0)
    const r = stressPass(bac, 1.0, { seed: 1, id: 0, tick: 0 })
    expect(r).not.toBe(bac)
  })
})
