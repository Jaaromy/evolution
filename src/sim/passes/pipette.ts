import pipetteWgslSrc from './pipette.wgsl?raw'

export class PipettePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null
  private uniformsBuf!: GPUBuffer

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    this.uniformsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    const module = device.createShaderModule({ code: pipetteWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(
    enc: GPUCommandEncoder,
    foodBuf: GPUBuffer,
    cx: number,
    cy: number,
    radius: number,
    amountRaw: number,
  ): void {
    const buf = new ArrayBuffer(16)
    const f32 = new Float32Array(buf)
    const u32 = new Uint32Array(buf)
    f32[0] = cx
    f32[1] = cy
    f32[2] = radius
    u32[3] = amountRaw
    this.device!.queue.writeBuffer(this.uniformsBuf, 0, buf)

    const r    = Math.ceil(radius)
    const xMin = Math.max(0, Math.floor(cx - r))
    const xMax = Math.min(1023, Math.ceil(cx + r))
    const yMin = Math.max(0, Math.floor(cy - r))
    const yMax = Math.min(1023, Math.ceil(cy + r))
    const wgX  = Math.ceil((xMax - xMin + 1) / 8)
    const wgY  = Math.ceil((yMax - yMin + 1) / 8)

    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: foodBuf } },
        { binding: 1, resource: { buffer: this.uniformsBuf } },
      ],
    })
    const pass = enc.beginComputePass()
    pass.setPipeline(this.pipeline!)
    pass.setBindGroup(0, bg)
    pass.dispatchWorkgroups(wgX, wgY)
    pass.end()
  }
}
