import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'
import { rngForBacterium } from '../../src/sim/rng'
import { traitSpeed } from '../../src/sim/genome'
import { movePass } from '../../src/sim/passes-ref/move'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const MOVE_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/move.wgsl'), 'utf8')

// Build a minimal bacterium buffer with known values
// Layout: [x, y, vx, vy, alive, energy, genome[0..15]]  (22 f32 total)
// Actually: constants says BACTERIA_STRIDE_F32 = 6 + 16 = 22
// From move.ts: base+0=x, base+1=y, base+3=alive, base+6=speedGene (GENE_SPEED=0, offset 6+0)
function makeBacterium(opts: {
  x: number
  y: number
  alive: number
  speedGene: number
}): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = opts.x
  buf[1] = opts.y
  buf[3] = opts.alive
  buf[6] = opts.speedGene  // genome word 0 = GENE_SPEED
  return buf
}

test('move pass GPU output matches CPU reference', async ({ page }) => {
  await page.goto('http://localhost:5173')

  // Craft a live bacterium with non-zero speed gene
  const SEED = 12345
  const TICK = 7
  const BAC_ID = 0
  // Use a gene value that is exactly representable as f32 and unambiguous
  // for both JS (>>> 0) and WGSL (u32()) conversion paths.
  // 0x40000000 = 1073741824 — well within f32 exact integer range.
  const SPEED_GENE = 0x40000000

  const bacterium = makeBacterium({
    x: 512.0,
    y: 256.0,
    alive: 1,
    speedGene: SPEED_GENE,
  })

  // CPU reference
  const cpuResult = movePass(bacterium, { seed: SEED, id: BAC_ID, tick: TICK })

  // Uniforms: seed, tick, count, _pad (all u32)
  const uniforms = new Uint32Array([SEED, TICK, 1, 0])

  // Pass data to the page — must be serialisable (ArrayBuffer via Array)
  const bacArray = Array.from(bacterium)
  const uniformsArray = Array.from(uniforms)
  const wgslSrc = MOVE_WGSL

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr]: [string, number[], number[]]) => {
      const STRIDE = 22

      // WebGPU init
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device = await adapter.requestDevice()

      const bacData = new Float32Array(bacArr)
      const uniData = new Uint32Array(uniArr)

      const byteSize = bacData.byteLength  // 22 * 4 = 88

      // Input buffer (bac_in)
      const inputBuf = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(inputBuf, 0, bacData)

      // Output buffer (bac_out)
      const outputBuf = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })

      // Read-back buffer
      const readBuf = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      })

      // Uniform buffer (16 bytes: seed, tick, count, _pad)
      const uniformBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      const module = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      })

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
        ],
      })

      const enc = device.createCommandEncoder()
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
    [wgslSrc, bacArray, uniformsArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)

  // Compare x and y positions: toBeCloseTo(_, 3) = |diff| < 5e-4, adequate for f32 trig
  expect(gpuOut[0]).toBeCloseTo(cpuResult[0], 3)
  expect(gpuOut[1]).toBeCloseTo(cpuResult[1], 3)

  // Remaining fields should be unchanged (copy pass)
  for (let i = 2; i < BACTERIA_STRIDE_F32; i++) {
    expect(gpuOut[i]).toBe(bacterium[i])
  }
})

test('move pass skips dead bacteria', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED = 99
  const TICK = 3

  const bacterium = makeBacterium({ x: 100.0, y: 200.0, alive: 0, speedGene: 0xFFFFFFFF })
  const uniforms = new Uint32Array([SEED, TICK, 1, 0])
  const bacArray = Array.from(bacterium)
  const uniformsArray = Array.from(uniforms)
  const wgslSrc = MOVE_WGSL

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr]: [string, number[], number[]]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device = await adapter.requestDevice()

      const bacData = new Float32Array(bacArr)
      const uniData = new Uint32Array(uniArr)
      const byteSize = bacData.byteLength

      const inputBuf = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(inputBuf, 0, bacData)

      const outputBuf = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })

      const readBuf = device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      })

      const uniformBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      const module = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      })

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
        ],
      })

      const enc = device.createCommandEncoder()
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
    [wgslSrc, bacArray, uniformsArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)
  // Dead bacterium — position must be unchanged
  expect(gpuOut[0]).toBe(bacterium[0])
  expect(gpuOut[1]).toBe(bacterium[1])
})
