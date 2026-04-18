import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'
import { traitResistance } from '../../src/sim/genome'
import { stressPass } from '../../src/sim/passes-ref/stress'
import { rngForBacterium } from '../../src/sim/rng'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const STRESS_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/stress.wgsl'), 'utf8')

// Uniforms layout:
//   u32: seed, tick, count, _pad
//   f32: stressor, _pad2(u32), _pad3(u32), _pad4(u32)
// Total = 32 bytes

function makeUniformsBuffer(seed: number, tick: number, count: number, stressor: number): ArrayBuffer {
  const buf = new ArrayBuffer(32)
  const u32 = new Uint32Array(buf)
  const f32 = new Float32Array(buf)
  u32[0] = seed
  u32[1] = tick
  u32[2] = count
  u32[3] = 0
  f32[4] = stressor   // bytes 16-19
  u32[5] = 0
  u32[6] = 0
  u32[7] = 0
  return buf
}

function makeBacterium(opts: {
  energy?: number
  alive?: number
  id?: number
  resistanceGene?: number
}): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = 512.0
  buf[1] = 256.0
  buf[2] = opts.energy ?? 50.0
  buf[3] = opts.alive ?? 1
  buf[4] = opts.id ?? 0
  buf[5] = 0
  // genome slot 1 (GENE_RESISTANCE=1) → buffer index 6+1=7
  buf[7] = opts.resistanceGene ?? 0
  return buf
}

async function runStressGPU(
  page: any,
  bacterium: Float32Array,
  seed: number,
  tick: number,
  stressor: number,
): Promise<Float32Array | null> {
  const wgslSrc  = STRESS_WGSL
  const bacArray = Array.from(bacterium)
  const unifBuf  = makeUniformsBuffer(seed, tick, 1, stressor)
  const unifArray = Array.from(new Uint8Array(unifBuf))

  return page.evaluate(
    async ([wgsl, bacArr, unifBytes]: [string, number[], number[]]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint8Array(unifBytes)
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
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
    [wgslSrc, bacArray, unifArray] as [string, number[], number[]],
  )
}

test('stress pass: bacterium survives when stressor=0', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED = 100
  const TICK = 5
  const bacterium = makeBacterium({ energy: 50.0, alive: 1, resistanceGene: 0 })

  const cpuOut = stressPass(bacterium, 0.0, { seed: SEED, id: 0, tick: TICK })

  const result = await runStressGPU(page, bacterium, SEED, TICK, 0.0)

  if (result === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(result)

  // No stressor → must survive (alive=1, energy unchanged)
  // CPU reference is authoritative; GPU must agree exactly (integer comparison path)
  expect(gpuOut[3]).toBe(cpuOut[3])  // alive
  expect(gpuOut[2]).toBe(cpuOut[2])  // energy
})

test('stress pass: death roll is bit-exact with CPU reference', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED = 77
  const TICK = 3
  // Zero resistance → maximum vulnerability
  const bacterium = makeBacterium({ energy: 40.0, alive: 1, resistanceGene: 0 })
  // Stressor=1.0 → pDeath ≈ 0.917 — very likely to die
  const STRESSOR = 1.0

  const cpuOut = stressPass(bacterium, STRESSOR, { seed: SEED, id: 0, tick: TICK })

  const result = await runStressGPU(page, bacterium, SEED, TICK, STRESSOR)

  if (result === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(result)

  // alive field must match CPU exactly (integer threshold comparison)
  expect(gpuOut[3]).toBe(cpuOut[3])
  // energy must match (0 if dead, unchanged if alive)
  expect(gpuOut[2]).toBe(cpuOut[2])
})

test('stress pass: full resistance prevents death', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED = 55
  const TICK = 2
  // Max resistance gene → resistance = 1.0 → pDeath = 0 → always survives
  // 0xFFFFFFFF would wrap in JS, use 0xFFFFFFFE which is safely below the wrap boundary
  const MAX_RESIST_GENE = 0xFFFFFFFE
  const bacterium = makeBacterium({ energy: 30.0, alive: 1, resistanceGene: MAX_RESIST_GENE })

  const cpuOut = stressPass(bacterium, 1.0, { seed: SEED, id: 0, tick: TICK })

  const result = await runStressGPU(page, bacterium, SEED, TICK, 1.0)

  if (result === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(result)

  // Both CPU and GPU: high resistance → survives even at stressor=1
  expect(gpuOut[3]).toBe(cpuOut[3])
  expect(gpuOut[2]).toBe(cpuOut[2])
})

test('stress pass: dead bacterium is skipped', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const bacterium = makeBacterium({ energy: 0.0, alive: 0, resistanceGene: 0 })

  const result = await runStressGPU(page, bacterium, 1, 1, 1.0)

  if (result === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(result)
  expect(gpuOut[3]).toBe(0.0)  // still dead
  expect(gpuOut[2]).toBe(0.0)  // energy still 0
})
