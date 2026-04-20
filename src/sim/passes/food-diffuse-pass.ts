import foodDiffuseWgslSrc from './food-diffuse.wgsl?raw'
import { FOOD_DIFFUSE_ALPHA } from '../constants'

const ALPHA_SCALED = Math.round(FOOD_DIFFUSE_ALPHA * 1024)

export class FoodDiffusePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: foodDiffuseWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(
    enc: GPUCommandEncoder,
    foodIn: GPUBuffer,
    foodOut: GPUBuffer,
    uniformsBuf: GPUBuffer,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: foodIn } },
        { binding: 1, resource: { buffer: foodOut } },
        { binding: 2, resource: { buffer: uniformsBuf } },
      ],
    })
    const pass = enc.beginComputePass()
    pass.setPipeline(this.pipeline!)
    pass.setBindGroup(0, bg)
    pass.dispatchWorkgroups(Math.ceil(1024 * 1024 / 64))
    pass.end()
  }

  static alphaScaled(): number { return ALPHA_SCALED }
}
