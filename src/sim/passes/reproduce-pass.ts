import reproduceWgslSrc from './reproduce.wgsl?raw'

export class ReproducePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: reproduceWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(
    enc: GPUCommandEncoder,
    from: GPUBuffer,
    to: GPUBuffer,
    uniformsBuf: GPUBuffer,
    counterBuf: GPUBuffer,
    birthEventsBuf: GPUBuffer,
    count: number,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
        { binding: 3, resource: { buffer: counterBuf } },
        { binding: 4, resource: { buffer: birthEventsBuf } },
      ],
    })
    const pass = enc.beginComputePass()
    pass.setPipeline(this.pipeline!)
    pass.setBindGroup(0, bg)
    pass.dispatchWorkgroups(Math.ceil(count / 64))
    pass.end()
  }
}
