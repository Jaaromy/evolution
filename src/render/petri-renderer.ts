import type { GpuContext } from '../sim/gpu-context'
import type { BacteriaBuffers } from '../sim/bacteria-buffer'
import { FoodRenderer } from './food-renderer'
import pointsWgsl from './shaders/points.wgsl?raw'

export class PetriRenderer {
  private pointsPipeline: GPURenderPipeline | null = null
  private uniformBuf: GPUBuffer
  private foodRenderer: FoodRenderer

  constructor(
    private ctx: GpuContext,
    private bacteria: BacteriaBuffers,
    private canvas: HTMLCanvasElement,
  ) {
    this.uniformBuf = ctx.device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.foodRenderer = new FoodRenderer(ctx)
  }

  async init(): Promise<void> {
    const module = this.ctx.device.createShaderModule({ code: pointsWgsl })
    this.pointsPipeline = await this.ctx.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex:   { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format: this.ctx.format }] },
      primitive: { topology: 'point-list' },
    })
    await this.foodRenderer.init()
  }

  draw(count: number, foodBuf: GPUBuffer): void {
    if (!this.pointsPipeline) return
    const gpuCtx = this.canvas.getContext('webgpu')!
    const view = gpuCtx.getCurrentTexture().createView()
    const enc = this.ctx.device.createCommandEncoder()

    this.foodRenderer.encode(enc, foodBuf, view)

    if (count > 0) {
      const bindGroup = this.ctx.device.createBindGroup({
        layout: this.pointsPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.bacteria.a } }],
      })
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }],
      })
      pass.setPipeline(this.pointsPipeline)
      pass.setBindGroup(0, bindGroup)
      pass.draw(count)
      pass.end()
    }

    this.ctx.device.queue.submit([enc.finish()])
  }
}
