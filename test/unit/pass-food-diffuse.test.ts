import { describe, it, expect } from 'vitest'
import { foodDiffusePass } from '../../src/sim/passes-ref/food-diffuse'

const W = 1024
const DISH_CX = 512, DISH_CY = 512, DISH_R2 = 512 * 512

function makeGrid(fillValue: number): Uint32Array {
  const g = new Uint32Array(W * W)
  for (let y = 0; y < W; y++) {
    for (let x = 0; x < W; x++) {
      const dx = x - DISH_CX, dy = y - DISH_CY
      if (dx*dx + dy*dy <= DISH_R2) g[y*W+x] = fillValue
    }
  }
  return g
}

describe('foodDiffusePass', () => {
  it('uniform grid stays uniform inside dish', () => {
    const grid = makeGrid(100_000)
    const out = foodDiffusePass(grid, 0.1)
    // Center cell (512,512) should be unchanged
    expect(out[512 * W + 512]).toBe(100_000)
    // Spot near center
    expect(out[510 * W + 510]).toBe(100_000)
  })

  it('total food inside dish is conserved (within rounding)', () => {
    const grid = makeGrid(100_000)
    const before = grid.reduce((s, v) => s + v, 0)
    const out = foodDiffusePass(grid, 0.1)
    const after = out.reduce((s, v) => s + v, 0)
    // Allow small rounding loss from integer math
    expect(Math.abs(after - before)).toBeLessThan(W * W)
  })

  it('corner cells (outside dish) are always 0', () => {
    const grid = new Uint32Array(W * W).fill(100_000) // fill including corners
    const out = foodDiffusePass(grid, 0.1)
    // Top-left corner (0,0) is outside dish
    expect(out[0]).toBe(0)
    // Top-right corner
    expect(out[W - 1]).toBe(0)
  })

  it('food spreads from a single high cell to neighbors', () => {
    const grid = makeGrid(0)
    grid[512 * W + 512] = 10_000  // single hot cell at center
    const out = foodDiffusePass(grid, 0.1)
    // Center should decrease
    expect(out[512 * W + 512]).toBeLessThan(10_000)
    // Neighbors should gain food
    expect(out[511 * W + 512]).toBeGreaterThan(0)
    expect(out[513 * W + 512]).toBeGreaterThan(0)
  })
})
