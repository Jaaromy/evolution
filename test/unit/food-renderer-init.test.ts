import { describe, it, expect } from 'vitest'
import { FoodRenderer } from '../../src/render/food-renderer'

describe('FoodRenderer', () => {
  it('has init and encode methods', () => {
    expect(typeof FoodRenderer.prototype.init).toBe('function')
    expect(typeof FoodRenderer.prototype.encode).toBe('function')
  })
})
