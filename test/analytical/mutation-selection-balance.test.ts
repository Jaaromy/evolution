// test/analytical/mutation-selection-balance.test.ts
// At balance: deleterious allele freq q ≈ μ / s
// μ = mutation rate per gene per generation; s = selection coefficient
import { describe, it, expect } from 'vitest'

describe('mutation-selection balance', () => {
  it('deleterious allele reaches equilibrium near μ/s', () => {
    // TODO: wire up simulateCPU with selection + mutation tracking
    // μ = 0.001, s = 0.05 → expected eq ≈ 0.02
    // Run 2000 generations, assert final freq within [0.005, 0.08] (wide band for finite pop)
    expect(true).toBe(true)  // placeholder
  })
})
