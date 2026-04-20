import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32, FOOD_SCALE } from '../../src/sim/constants'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const CONSUME_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/consume.wgsl'), 'utf8')

function makeBacterium(opts: {
  x?: number; y?: number; energy?: number; alive?: number; metabolismGene?: number
}): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = opts.x ?? 512.0; buf[1] = opts.y ?? 256.0
  buf[2] = opts.energy ?? 50.0; buf[3] = opts.alive ?? 1
  buf[8] = opts.metabolismGene ?? 0
  return buf
}

async function runConsumeGpu(
  page: import('@playwright/test').Page,
  wgsl: string,
  bacterium: Float32Array,
  uniforms: Uint32Array,
  foodCellIdx: number,
  foodCellVal: number,
): Promise<Float32Array | null> {
  const result = await page.evaluate(
    async ([wgsl, bacArr, uniArr, cellIdx, cellVal]: [string, number[], number[], number, number]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint32Array(uniArr)
      // Reconstruct sparse food grid inside browser — avoids serialising 4MB
      const foodData = new Uint32Array(1024 * 1024)
      foodData[cellIdx] = cellVal
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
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
      pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1); pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize)
      device.queue.submit([enc.finish()])
      await readBuf.mapAsync(GPUMapMode.READ)
      const out = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return out
    },
    [wgsl, Array.from(bacterium), Array.from(uniforms), foodCellIdx, foodCellVal] as [string, number[], number[], number, number],
  )
  return result ? new Float32Array(result) : null
}

test('consume pass: GPU energy gain matches CPU reference', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const BAC_X = 512, BAC_Y = 256
  const FOOD_UNITS = 5.0
  const cellIdx = Math.floor(BAC_Y) * 1024 + Math.floor(BAC_X)
  const cellVal = Math.round(FOOD_UNITS * FOOD_SCALE)

  const bacterium = makeBacterium({ x: BAC_X, y: BAC_Y, energy: 20.0, metabolismGene: 0x40000000 })
  const cpuGrid   = new Uint32Array(1024 * 1024); cpuGrid[cellIdx] = cellVal
  const cpuOut    = consumePass(new Float32Array(bacterium), cpuGrid)

  const gpuOut = await runConsumeGpu(page, CONSUME_WGSL, bacterium, new Uint32Array([42, 1, 1, 0]), cellIdx, cellVal)
  if (!gpuOut) { test.skip(true, 'WebGPU not available'); return }

  expect(gpuOut[2]).toBeCloseTo(cpuOut[2], 2)
  for (let i = 0; i < BACTERIA_STRIDE_F32; i++) {
    if (i === 2 || i === 3) continue
    expect(gpuOut[i]).toBe(bacterium[i])
  }
})

test('consume pass: dead bacterium is skipped', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const bacterium = makeBacterium({ energy: 10.0, alive: 0, metabolismGene: 0x40000000 })
  const cellIdx   = Math.floor(256) * 1024 + Math.floor(512)
  const cellVal   = Math.round(100.0 * FOOD_SCALE)

  const gpuOut = await runConsumeGpu(page, CONSUME_WGSL, bacterium, new Uint32Array([1, 1, 1, 0]), cellIdx, cellVal)
  if (!gpuOut) { test.skip(true, 'WebGPU not available'); return }

  expect(gpuOut[2]).toBe(bacterium[2])  // energy unchanged — dead
})
