import type { GpuContext } from '../sim/gpu-context'
import type { BacteriaBuffers } from '../sim/bacteria-buffer'
import pointsWgsl from './shaders/points.wgsl?raw'

const POINT_MODE_THRESHOLD = 200_000

export class PetriRenderer {
  private pointsPipeline: GPURenderPipeline | null = null
  private uniformBuf: GPUBuffer

  constructor(
    private ctx: GpuContext,
    private bacteria: BacteriaBuffers,
    private canvas: HTMLCanvasElement,
  ) {
    this.uniformBuf = ctx.device.createBuffer({
      size: 80,  // mat4 + point_size + pad
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }

  async init(): Promise<void> {
    const module = this.ctx.device.createShaderModule({ code: pointsWgsl })
    this.pointsPipeline = await this.ctx.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format: this.ctx.format }] },
      primitive: { topology: 'point-list' },
    })
  }

  draw(count: number): void {
    if (!this.pointsPipeline || count === 0) return
    const bindGroup = this.ctx.device.createBindGroup({
      layout: this.pointsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bacteria.a } },
        { binding: 1, resource: { buffer: this.uniformBuf } },
      ],
    })
    const gpuCtx = this.canvas.getContext('webgpu')!
    const view = gpuCtx.getCurrentTexture().createView()
    const enc = this.ctx.device.createCommandEncoder()
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0.04, 0.04, 0.04, 1] }],
    })
    pass.setPipeline(this.pointsPipeline)
    pass.setBindGroup(0, bindGroup)
    pass.draw(count)
    pass.end()
    this.ctx.device.queue.submit([enc.finish()])
  }
}
