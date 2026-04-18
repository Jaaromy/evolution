import { describe, it, expect } from 'vitest'
import { applyBrush, diffuseStep, EnvField } from '../../src/sim/environment'

function makeField(w: number, h: number, fill = 0): EnvField {
  return { data: new Float32Array(w * h).fill(fill), width: w, height: h }
}

describe('applyBrush', () => {
  it('paints circular region', () => {
    const field = makeField(64, 64)
    applyBrush(field, 32, 32, 5, 1.0)
    expect(field.data[32 * 64 + 32]).toBeCloseTo(1.0)  // center
    expect(field.data[0]).toBeCloseTo(0)                 // far corner untouched
  })

  it('clamps values to [0, 1]', () => {
    const field = makeField(16, 16, 0.9)
    applyBrush(field, 8, 8, 3, 0.5)
    for (const v of field.data) expect(v).toBeLessThanOrEqual(1.0)
  })
})

describe('diffuseStep', () => {
  it('point source spreads outward over time', () => {
    const field = makeField(64, 64)
    field.data[32 * 64 + 32] = 1.0
    const after = diffuseStep(field, 0.25)
    expect(after.data[31 * 64 + 32]).toBeGreaterThan(0)
    expect(after.data[33 * 64 + 32]).toBeGreaterThan(0)
  })

  it('total nutrient is conserved (no-flux boundary)', () => {
    const field = makeField(32, 32)
    field.data[16 * 32 + 16] = 1.0
    const total = field.data.reduce((a, b) => a + b, 0)
    const after = diffuseStep(field, 0.25)
    const afterTotal = after.data.reduce((a, b) => a + b, 0)
    expect(afterTotal).toBeCloseTo(total, 3)
  })
})
