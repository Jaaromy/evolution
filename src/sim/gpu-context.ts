export interface GpuContext {
  device: GPUDevice
  queue: GPUQueue
  format: GPUTextureFormat
}

export async function createGpuContext(): Promise<GpuContext> {
  const adapter = await navigator.gpu.requestAdapter()
  if (!adapter) throw new Error('No WebGPU adapter found')
  const device = await adapter.requestDevice()
  return { device, queue: device.queue, format: navigator.gpu.getPreferredCanvasFormat() }
}

export function createBuffer(
  device: GPUDevice,
  size: number,
  usage: GPUBufferUsageFlags,
  label?: string,
): GPUBuffer {
  return device.createBuffer({ size, usage, label })
}
