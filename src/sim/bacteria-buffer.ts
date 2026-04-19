import type { GpuContext } from './gpu-context'
import { MAX_BACTERIA, BACTERIA_STRIDE_BYTES } from './constants'

export interface BacteriaBuffers {
  a: GPUBuffer
  b: GPUBuffer
  countBuffer: GPUBuffer
  read: GPUBuffer
  swap(): void
}

export function createBacteriaBuffers(ctx: GpuContext, capacity = MAX_BACTERIA): BacteriaBuffers {
  const size = capacity * BACTERIA_STRIDE_BYTES
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  let current = ctx.device.createBuffer({ size, usage, label: 'bacteria-a' })
  let next    = ctx.device.createBuffer({ size, usage, label: 'bacteria-b' })
  const countBuffer = ctx.device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    label: 'bacteria-count',
  })
  const read = ctx.device.createBuffer({
    size: 64 * BACTERIA_STRIDE_BYTES,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    label: 'bacteria-read',
  })
  return {
    get a() { return current },
    get b() { return next },
    countBuffer,
    read,
    swap() { [current, next] = [next, current] },
  }
}
