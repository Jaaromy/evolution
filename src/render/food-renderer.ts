import type { GpuContext } from '../sim/gpu-context'
import foodWgsl from './shaders/food.wgsl?raw'

export class FoodRenderer {
  private pipeline: GPURenderPipeline | null = null

  constructor(private ctx: GpuContext) {}

  async init(): Promise<void> {
    const module = this.ctx.device.createShaderModule({ code: foodWgsl })
    this.pipeline = await this.ctx.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex:   { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format: this.ctx.format }] },
      primitive: { topology: 'triangle-list' },
    })
  }

  encode(enc: GPUCommandEncoder, foodBuf: GPUBuffer, view: GPUTextureView): void {
    if (!this.pipeline) return
    const bindGroup = this.ctx.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: foodBuf } }],
    })
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    })
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.draw(6)
    pass.end()
  }
}
