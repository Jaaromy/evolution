import type { GpuContext } from './gpu-context'
import { MAX_BACTERIA, BACTERIA_STRIDE_BYTES } from './constants'

export interface BacteriaBuffers {
  a: GPUBuffer
  b: GPUBuffer
  birthEvents: GPUBuffer
  countBuffer: GPUBuffer  // [currentCount: u32]
  swap(): void
  read: GPUBuffer  // mappable copy of a for CPU readback
}

export function createBacteriaBuffers(ctx: GpuContext, capacity = MAX_BACTERIA): BacteriaBuffers {
  const size = capacity * BACTERIA_STRIDE_BYTES
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  let current = ctx.device.createBuffer({ size, usage, label: 'bacteria-a' })
  let next    = ctx.device.createBuffer({ size, usage, label: 'bacteria-b' })
  const birthEvents = ctx.device.createBuffer({
    size: 1024 * 16,  // up to 1024 birth events × 16 bytes each
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    label: 'birth-events',
  })
  const countBuffer = ctx.device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    label: 'bacteria-count',
  })
  const read = ctx.device.createBuffer({
    size: Math.min(size, 64 * BACTERIA_STRIDE_BYTES),  // sample for CPU readback
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    label: 'bacteria-read',
  })
  return {
    get a() { return current },
    get b() { return next },
    birthEvents, countBuffer, read,
    swap() { [current, next] = [next, current] },
  }
}
