import { describe, it, expect } from 'vitest'
import { isWebGpuAvailable } from '../../src/ui/WebGpuGate'

describe('webgpu detection', () => {
  it('returns false when navigator.gpu is undefined', () => {
    const nav = {} as Navigator
    expect(isWebGpuAvailable(nav)).toBe(false)
  })

  it('returns true when navigator.gpu is defined', () => {
    const nav = { gpu: {} } as unknown as Navigator
    expect(isWebGpuAvailable(nav)).toBe(true)
  })
})
