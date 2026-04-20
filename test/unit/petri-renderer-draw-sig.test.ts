import { describe, it, expect } from 'vitest'
import { PetriRenderer } from '../../src/render/petri-renderer'

describe('PetriRenderer.draw', () => {
  it('accepts two arguments (count, foodBuf)', () => {
    expect(PetriRenderer.prototype.draw.length).toBe(2)
  })
})
