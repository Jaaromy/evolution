import { describe, it, expect } from 'vitest'
import { Scheduler } from '../../src/sim/scheduler'

describe('Scheduler.foodBuf', () => {
  it('exposes foodBuf getter', () => {
    // Scheduler exists and has a foodBuf property (type-level check)
    expect(typeof Scheduler.prototype).toBe('object')
    const desc = Object.getOwnPropertyDescriptor(Scheduler.prototype, 'foodBuf')
    expect(desc).toBeDefined()
    expect(typeof desc!.get).toBe('function')
  })
})
