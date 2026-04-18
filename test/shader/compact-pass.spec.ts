import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'
import { compactPass } from '../../src/sim/passes-ref/compact'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const COMPACT_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/compact.wgsl'), 'utf8')

// Build a test buffer of N bacteria with given alive flags
function makeBacteriaBuffer(
  aliveFlags: number[],
  energyValues?: number[],
): Float32Array {
  const n   = aliveFlags.length
  const buf = new Float32Array(n * BACTERIA_STRIDE_F32)
  for (let i = 0; i < n; i++) {
    const base = i * BACTERIA_STRIDE_F32
    buf[base + 0] = i * 10.0    // unique x per bacterium
    buf[base + 1] = i * 5.0     // unique y per bacterium
    buf[base + 2] = energyValues ? energyValues[i] : i * 3.0
    buf[base + 3] = aliveFlags[i]
    buf[base + 4] = i           // id
  }
  return buf
}

test('compact pass: 5 bacteria (3 alive) → 3 alive output in order', async ({ page }) => {
  await page.goto('http://localhost:5173')

  // alive flags: dead, alive, dead, alive, alive → output slots 0,1,2 = original 1,3,4
  const ALIVE_FLAGS = [0, 1, 0, 1, 1]
  const N           = ALIVE_FLAGS.length

  const input = makeBacteriaBuffer(ALIVE_FLAGS)

  // CPU reference (authoritative oracle)
  const cpuResult = compactPass(input, N)

  const wgslSrc  = COMPACT_WGSL
  const bacArray = Array.from(input)
  const uniforms = new Uint32Array([0, 0, N, 0])
  const uniArray = Array.from(uniforms)

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr]: [string, number[], number[]]) => {
      const STRIDE  = 22
      const N       = uniArr[2]
      const inBytes = bacArr.length * 4  // Float32Array byte length

      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData = new Float32Array(bacArr)
      const uniData = new Uint32Array(uniArr)

      const inputBuf  = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)

      const outputBuf = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf   = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      // out_count buffer (1 u32)
      const countBuf     = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const countReadBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: countBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, inBytes)
      enc.copyBufferToBuffer(countBuf, 0, countReadBuf, 0, 4)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const outData = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()

      await countReadBuf.mapAsync(GPUMapMode.READ)
      const countData = Array.from(new Uint32Array(countReadBuf.getMappedRange().slice(0)))
      countReadBuf.unmap()

      return { out: outData, count: countData[0] }
    },
    [wgslSrc, bacArray, uniArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const { out: gpuOut, count: gpuCount } = gpuResult
  const gpuBuf = new Float32Array(gpuOut)

  // Output count must match CPU
  expect(gpuCount).toBe(cpuResult.count)  // 3
  expect(cpuResult.count).toBe(3)

  // Each alive bacterium in output must match CPU reference (alive flag, x, y, id)
  for (let i = 0; i < cpuResult.count; i++) {
    const cpuBase = i * BACTERIA_STRIDE_F32
    const gpuBase = i * BACTERIA_STRIDE_F32
    expect(gpuBuf[gpuBase + 3]).toBe(1.0)  // alive
    expect(gpuBuf[gpuBase + 0]).toBeCloseTo(cpuResult.output[cpuBase + 0], 3)  // x
    expect(gpuBuf[gpuBase + 1]).toBeCloseTo(cpuResult.output[cpuBase + 1], 3)  // y
    expect(gpuBuf[gpuBase + 4]).toBeCloseTo(cpuResult.output[cpuBase + 4], 3)  // id
  }
})

test('compact pass: all alive → no change in count or order', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const ALIVE_FLAGS = [1, 1, 1]
  const N           = ALIVE_FLAGS.length
  const input       = makeBacteriaBuffer(ALIVE_FLAGS)

  const wgslSrc  = COMPACT_WGSL
  const bacArray = Array.from(input)
  const uniArray = Array.from(new Uint32Array([0, 0, N, 0]))

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr]: [string, number[], number[]]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData = new Float32Array(bacArr)
      const uniData = new Uint32Array(uniArr)
      const inBytes = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const countBuf     = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const countReadBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: countBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, inBytes)
      enc.copyBufferToBuffer(countBuf, 0, countReadBuf, 0, 4)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const outData = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()

      await countReadBuf.mapAsync(GPUMapMode.READ)
      const count = new Uint32Array(countReadBuf.getMappedRange().slice(0))[0]
      countReadBuf.unmap()

      return { out: outData, count }
    },
    [wgslSrc, bacArray, uniArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  expect(gpuResult.count).toBe(3)

  const gpuBuf = new Float32Array(gpuResult.out)
  for (let i = 0; i < N; i++) {
    const gpuBase = i * BACTERIA_STRIDE_F32
    expect(gpuBuf[gpuBase + 3]).toBe(1.0)
    expect(gpuBuf[gpuBase + 4]).toBeCloseTo(input[gpuBase + 4], 3)  // id preserved in order
  }
})

test('compact pass: all dead → count = 0', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const ALIVE_FLAGS = [0, 0, 0, 0]
  const N           = ALIVE_FLAGS.length
  const input       = makeBacteriaBuffer(ALIVE_FLAGS)

  const wgslSrc  = COMPACT_WGSL
  const bacArray = Array.from(input)
  const uniArray = Array.from(new Uint32Array([0, 0, N, 0]))

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr]: [string, number[], number[]]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData = new Float32Array(bacArr)
      const uniData = new Uint32Array(uniArr)
      const inBytes = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: inBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const countBuf     = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const countReadBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: countBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(countBuf, 0, countReadBuf, 0, 4)
      device.queue.submit([enc.finish()])

      await countReadBuf.mapAsync(GPUMapMode.READ)
      const count = new Uint32Array(countReadBuf.getMappedRange().slice(0))[0]
      countReadBuf.unmap()

      return count
    },
    [wgslSrc, bacArray, uniArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  expect(gpuResult).toBe(0)
})
