import { describe, it, expect } from 'vitest'
import { reproducePass } from '../../src/sim/passes-ref/reproduce'
import { BACTERIA_STRIDE_F32, GENOME_WORDS } from '../../src/sim/constants'

const BASE_THRESHOLD = 200

function makeBacterium(energy: number, reproductionGene: number, id: number): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0]=512; buf[1]=512; buf[2]=energy; buf[3]=1  // alive
  buf[4]=id
  buf[9] = reproductionGene  // 6 + GENE_REPRODUCTION(3) = 9
  return buf
}

describe('reproducePass', () => {
  it('below threshold: no child, parent unchanged', () => {
    const bac = makeBacterium(10, 0, 1)
    const [parent, child] = reproducePass(bac, { seed: 1, id: 1, tick: 0 }, 99, BASE_THRESHOLD)
    expect(child).toBeNull()
    expect(parent[2]).toBe(10)  // energy unchanged
  })

  it('above threshold: child created, parent energy halved', () => {
    const bac = makeBacterium(500, 0, 1)
    const [parent, child] = reproducePass(bac, { seed: 1, id: 1, tick: 5 }, 99, BASE_THRESHOLD)
    expect(child).not.toBeNull()
    expect(parent[2]).toBeCloseTo(250)
    expect(child![2]).toBeCloseTo(250)
  })

  it('dead bacterium does not reproduce', () => {
    const bac = makeBacterium(500, 0, 1)
    bac[3] = 0  // dead
    const [, child] = reproducePass(bac, { seed: 1, id: 1, tick: 0 }, 99, BASE_THRESHOLD)
    expect(child).toBeNull()
  })

  it('child has correct parent_id and nextId', () => {
    const bac = makeBacterium(500, 0, 42)
    const [, child] = reproducePass(bac, { seed: 1, id: 42, tick: 0 }, 999, BASE_THRESHOLD)
    expect(child).not.toBeNull()
    expect(child![4]).toBe(999)   // child id = nextId
    expect(child![5]).toBe(42)    // parent_id = parent id
  })

  it('child inherits parent genome (mutation_rate=0 means identical)', () => {
    const bac = makeBacterium(500, 0, 1)
    bac[6] = 0xABCDEF00  // distinctive genome[0] (must be f32-representable: last bit zero)
    const [, child] = reproducePass(bac, { seed: 42, id: 1, tick: 0 }, 99, BASE_THRESHOLD, 0)
    expect(child).not.toBeNull()
    expect(child![6]).toBe(0xABCDEF00)  // genome[0] preserved
  })

  it('is deterministic for same inputs', () => {
    const bac = makeBacterium(500, 0, 1)
    const [p1, c1] = reproducePass(bac, { seed: 7, id: 1, tick: 3 }, 99, BASE_THRESHOLD, 0.001)
    const [p2, c2] = reproducePass(bac, { seed: 7, id: 1, tick: 3 }, 99, BASE_THRESHOLD, 0.001)
    expect(p1[2]).toBe(p2[2])
    if (c1 && c2) expect(Array.from(c1)).toEqual(Array.from(c2))
  })
})
