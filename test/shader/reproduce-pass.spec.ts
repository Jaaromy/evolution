import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32, GENOME_WORDS } from '../../src/sim/constants'
import { GENE_REPRODUCTION, traitReproduction, mutateGenome } from '../../src/sim/genome'
import { reproducePass } from '../../src/sim/passes-ref/reproduce'
import { rngForBacterium } from '../../src/sim/rng'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const REPRODUCE_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/reproduce.wgsl'), 'utf8')

// Uniforms layout (32 bytes):
//   u32: seed, tick, count, nextId
//   f32: mutationRate
//   u32: _pad1, _pad2, _pad3

function makeUniformsBuffer(
  seed: number, tick: number, count: number, nextId: number, mutationRate: number,
): ArrayBuffer {
  const buf = new ArrayBuffer(32)
  const u32 = new Uint32Array(buf)
  const f32 = new Float32Array(buf)
  u32[0] = seed
  u32[1] = tick
  u32[2] = count
  u32[3] = nextId
  f32[4] = mutationRate  // bytes 16-19
  u32[5] = 0
  u32[6] = 0
  u32[7] = 0
  return buf
}

function makeBacterium(opts: {
  x?: number
  y?: number
  energy?: number
  alive?: number
  id?: number
  parentId?: number
  reproGene?: number
}): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = opts.x ?? 100.0
  buf[1] = opts.y ?? 200.0
  buf[2] = opts.energy ?? 0.0
  buf[3] = opts.alive ?? 1
  buf[4] = opts.id ?? 42
  buf[5] = opts.parentId ?? 0
  // genome slot 3 (GENE_REPRODUCTION=3) → buffer index 6+3=9
  buf[9] = opts.reproGene ?? 0
  return buf
}

test('reproduce pass: parent energy halved when threshold met', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED    = 10
  const TICK    = 1
  const NEXT_ID = 1000
  // 0x40000000 = 1073741824 → traitReproduction = 1 + (1073741824/4294967295)*2 ≈ 1.5
  // threshold ≈ 1.5 * 200 = 300 → need energy >= 300
  const REPRO_GENE = 0x40000000
  const ENERGY     = 400.0   // well above threshold
  const MUTATION_RATE = 0.0  // no mutation for simple parity

  const bacterium = makeBacterium({ energy: ENERGY, alive: 1, id: 42, reproGene: REPRO_GENE })

  // CPU reference
  const [cpuParent, cpuChild] = reproducePass(bacterium, { seed: SEED, id: 0, tick: TICK }, NEXT_ID, 200, MUTATION_RATE)

  // bac_out needs space for parent (slot 0) + potential child (slot via counter)
  // counter starts at 1 (parent occupies slot 0), child goes to slot atomicAdd returns
  const wgslSrc   = REPRODUCE_WGSL
  const bacArray  = Array.from(bacterium)
  const unifBuf   = makeUniformsBuffer(SEED, TICK, 1, NEXT_ID, MUTATION_RATE)
  const unifArray = Array.from(new Uint8Array(unifBuf))

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, unifBytes]: [string, number[], number[]]) => {
      // Output has space for 2 bacteria: parent (slot 0) + child (slot 1)
      const MAX_SLOTS = 2

      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint8Array(unifBytes)
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)

      // Output large enough for parent + child
      const outputBuf = device.createBuffer({
        size: byteSize * MAX_SLOTS,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
      const readBuf = device.createBuffer({
        size: byteSize * MAX_SLOTS,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      })

      const uniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      // Atomic counter — starts at 1 (slot 0 = parent, child gets slot 1)
      const counterBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      const counterInit = new Uint32Array([1])
      device.queue.writeBuffer(counterBuf, 0, counterInit)

      const birthEventsBuf = device.createBuffer({
        size: 6 * 4,  // 1 event slot = 6 u32s
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: counterBuf } },
          { binding: 4, resource: { buffer: birthEventsBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize * MAX_SLOTS)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return result
    },
    [wgslSrc, bacArray, unifArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)

  // Parent at slot 0: energy should be halved
  expect(gpuOut[2]).toBeCloseTo(cpuParent[2], 3)
  // Parent alive unchanged
  expect(gpuOut[3]).toBe(1.0)

  // Child at slot 1 (counter started at 1)
  const childBase = BACTERIA_STRIDE_F32
  expect(gpuOut[childBase + 2]).toBeCloseTo(cpuParent[2], 3)  // half energy
  expect(gpuOut[childBase + 3]).toBe(1.0)                      // alive
  // Child position same as parent
  expect(gpuOut[childBase + 0]).toBe(bacterium[0])
  expect(gpuOut[childBase + 1]).toBe(bacterium[1])
})

test('reproduce pass: no reproduction when below threshold', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED    = 10
  const TICK    = 1
  const NEXT_ID = 1000
  const REPRO_GENE = 0x40000000  // threshold ≈ 300
  const ENERGY     = 100.0       // below threshold

  const bacterium = makeBacterium({ energy: ENERGY, alive: 1, id: 42, reproGene: REPRO_GENE })

  const wgslSrc   = REPRODUCE_WGSL
  const bacArray  = Array.from(bacterium)
  const unifBuf   = makeUniformsBuffer(SEED, TICK, 1, NEXT_ID, 0.0)
  const unifArray = Array.from(new Uint8Array(unifBuf))

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, unifBytes]: [string, number[], number[]]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint8Array(unifBytes)
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: byteSize * 2, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const counterBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      const counterInit = new Uint32Array([1])
      device.queue.writeBuffer(counterBuf, 0, counterInit)

      const birthEventsBuf = device.createBuffer({
        size: 6 * 4,  // 1 event slot = 6 u32s
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: counterBuf } },
          { binding: 4, resource: { buffer: birthEventsBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize * 2)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return result
    },
    [wgslSrc, bacArray, unifArray] as [string, number[], number[]],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)

  // Energy unchanged (no reproduction)
  expect(gpuOut[2]).toBeCloseTo(ENERGY, 3)
})

test('reproduce pass: reproduction does not corrupt adjacent bacterium x position', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED       = 10
  const TICK       = 1
  const COUNT      = 2
  const NEXT_ID    = 1000
  const REPRO_GENE = 0x40000000  // threshold ≈ 300

  // Bacterium 0: energy 400, will reproduce
  const bac0 = makeBacterium({ x: 100.0, y: 200.0, energy: 400.0, alive: 1, id: 1, reproGene: REPRO_GENE })
  // Bacterium 1: energy 10, won't reproduce; sentinel x=777
  const bac1 = makeBacterium({ x: 777.0, y: 888.0, energy: 10.0, alive: 1, id: 2 })

  const inputData = new Float32Array(COUNT * BACTERIA_STRIDE_F32)
  inputData.set(bac0, 0)
  inputData.set(bac1, BACTERIA_STRIDE_F32)

  const wgslSrc    = REPRODUCE_WGSL
  const inputArray = Array.from(inputData)
  const unifBuf    = makeUniformsBuffer(SEED, TICK, COUNT, NEXT_ID, 0.0)
  const unifArray  = Array.from(new Uint8Array(unifBuf))

  const gpuResult = await page.evaluate(
    async ([wgsl, inputArr, unifBytes, count, stride]: [string, number[], number[], number, number]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const inputData  = new Float32Array(inputArr)
      const uniData    = new Uint8Array(unifBytes)
      const outSlots   = count * 2
      const byteSize   = stride * 4

      const inputBuf   = device.createBuffer({ size: count * byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, inputData)
      const outputBuf  = device.createBuffer({ size: outSlots * byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: outSlots * byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const counterBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(counterBuf, 0, new Uint32Array([count]))
      const birthEventsBuf = device.createBuffer({
        size: count * 6 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: counterBuf } },
          { binding: 4, resource: { buffer: birthEventsBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, outSlots * byteSize)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return result
    },
    [wgslSrc, inputArray, unifArray, COUNT, BACTERIA_STRIDE_F32] as [string, number[], number[], number, number],
  )

  if (gpuResult === null) {
    test.skip(true, 'WebGPU not available in this environment')
    return
  }

  const gpuOut = new Float32Array(gpuResult)

  // Verify bac0 reproduced (energy halved)
  expect(gpuOut[2]).toBeCloseTo(200.0, 3)

  // Bacterium 1's x/y must NOT be corrupted by bac0's reproduction
  const bac1Base = BACTERIA_STRIDE_F32
  expect(gpuOut[bac1Base + 0]).toBe(777.0)
  expect(gpuOut[bac1Base + 1]).toBe(888.0)
})

test('reproduce pass: birth events buffer populated on reproduction', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED        = 10
  const TICK        = 1
  const NEXT_ID     = 1000
  const REPRO_GENE  = 0x40000000  // threshold ≈ 300
  const ENERGY      = 400.0
  const SPEED_GENE  = 0x01000000  // 2^24 — exactly representable as f32, survives loadGene round-trip

  const bacterium = makeBacterium({ energy: ENERGY, alive: 1, id: 42, reproGene: REPRO_GENE })
  bacterium[6] = SPEED_GENE  // gene slot 0 = speed

  const wgslSrc  = REPRODUCE_WGSL
  const bacArray = Array.from(bacterium)
  const unifBuf  = makeUniformsBuffer(SEED, TICK, 1, NEXT_ID, 0.0)  // mutation_rate=0: genes unchanged
  const unifArray = Array.from(new Uint8Array(unifBuf))

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, unifBytes]: [string, number[], number[]]) => {
      const STRIDE    = 23  // = BACTERIA_STRIDE_F32; hardcoded because browser context cannot import Node modules
      const MAX_SLOTS = 2

      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint8Array(unifBytes)
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize * MAX_SLOTS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const uniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const counterBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(counterBuf, 0, new Uint32Array([1]))  // counter starts at count=1

      // Birth events buffer: 1 event = 6 u32s = 24 bytes
      const birthEventsBuf = device.createBuffer({
        size: 6 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
      const birthEventsRead = device.createBuffer({
        size: 6 * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: counterBuf } },
          { binding: 4, resource: { buffer: birthEventsBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(birthEventsBuf, 0, birthEventsRead, 0, 6 * 4)
      device.queue.submit([enc.finish()])

      await birthEventsRead.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Uint32Array(birthEventsRead.getMappedRange().slice(0)))
      birthEventsRead.unmap()
      return result
    },
    [wgslSrc, bacArray, unifArray] as [string, number[], number[]],
  )

  if (gpuResult === null) { test.skip(true, 'WebGPU not available'); return }

  // Event at index 0: [parentId=42, childId=NEXT_ID, speedGene=SPEED_GENE, ...]
  expect(gpuResult[0]).toBe(42)         // parentId = parent's id field
  expect(gpuResult[1]).toBe(NEXT_ID)    // childId = next_id + (slot - count) = 1000 + 0
  expect(gpuResult[2]).toBe(SPEED_GENE) // speedGene (mutation_rate=0 → unchanged)
})
