import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'
import { traitMetabolism } from '../../src/sim/genome'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const CONSUME_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/consume.wgsl'), 'utf8')

// Parity test note: food is passed as a per-bacterium value in a separate storage buffer
// (food_in[idx]). In the real simulation food comes from a shared cell grid with atomic
// contention; for the single-bacterium parity test there is no contention, so no atomics
// are needed and we can directly compare GPU vs CPU outputs.

function makeBacterium(opts: {
  x?: number
  y?: number
  energy?: number
  alive?: number
  id?: number
  parentId?: number
  metabolismGene?: number
}): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = opts.x ?? 512.0
  buf[1] = opts.y ?? 256.0
  buf[2] = opts.energy ?? 50.0
  buf[3] = opts.alive ?? 1
  buf[4] = opts.id ?? 0
  buf[5] = opts.parentId ?? 0
  // genome slot 2 (GENE_METABOLISM=2) → buffer index 6+2=8
  buf[8] = opts.metabolismGene ?? 0
  return buf
}

test('consume pass: GPU energy gain matches CPU reference', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED  = 42
  const TICK  = 1
  // 0x40000000 = 1073741824 — exactly f32-representable, produces metabolism ~1.25
  const METABOLISM_GENE = 0x40000000
  const FOOD_AT_CELL    = 5.0
  const INITIAL_ENERGY  = 20.0

  const bacterium = makeBacterium({ energy: INITIAL_ENERGY, alive: 1, metabolismGene: METABOLISM_GENE })

  // CPU reference (authoritative oracle)
  const [cpuOut] = consumePass(bacterium, FOOD_AT_CELL)

  // Uniforms: seed, tick, count, _pad (all u32)
  const uniforms = new Uint32Array([SEED, TICK, 1, 0])
  const bacArray  = Array.from(bacterium)
  const uniArray  = Array.from(uniforms)
  const foodArray = [FOOD_AT_CELL]
  const wgslSrc   = CONSUME_WGSL

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr, foodArr]: [string, number[], number[], number[]]) => {
      const STRIDE   = 22
      const adapter  = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device   = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint32Array(uniArr)
      const foodData = new Float32Array(foodArr)
      const byteSize = bacData.byteLength

      const inputBuf = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)

      const outputBuf = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })

      const readBuf = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      const foodBuf = device.createBuffer({ size: foodData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(foodBuf, 0, foodData)

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: foodBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return result
    },
    [wgslSrc, bacArray, uniArray, foodArray] as [string, number[], number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)

  // Energy should match CPU reference
  expect(gpuOut[2]).toBeCloseTo(cpuOut[2], 3)

  // All other fields unchanged
  for (let i = 0; i < BACTERIA_STRIDE_F32; i++) {
    if (i === 2) continue
    expect(gpuOut[i]).toBe(bacterium[i])
  }
})

test('consume pass: dead bacterium is skipped', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const bacterium = makeBacterium({ energy: 10.0, alive: 0, metabolismGene: 0x40000000 })
  const uniforms  = new Uint32Array([1, 1, 1, 0])
  const bacArray  = Array.from(bacterium)
  const uniArray  = Array.from(uniforms)
  const foodArray = [100.0]
  const wgslSrc   = CONSUME_WGSL

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr, foodArr]: [string, number[], number[], number[]]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint32Array(uniArr)
      const foodData = new Float32Array(foodArr)
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const foodBuf    = device.createBuffer({ size: foodData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(foodBuf, 0, foodData)

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: foodBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return result
    },
    [wgslSrc, bacArray, uniArray, foodArray] as [string, number[], number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)
  // Dead — energy must not change
  expect(gpuOut[2]).toBe(bacterium[2])
})
