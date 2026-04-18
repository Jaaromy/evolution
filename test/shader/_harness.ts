export async function getGpuDevice(): Promise<GPUDevice | null> {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) return null
  return adapter.requestDevice()
}

export async function runComputePass(
  device: GPUDevice,
  shaderSrc: string,
  bindings: { inputData: ArrayBuffer; outputByteSize: number }[],
): Promise<Float32Array[]> {
  const bufs = bindings.map(({ inputData, outputByteSize }) => {
    const inputBuf = device.createBuffer({
      size: inputData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(inputBuf, 0, inputData)

    const outputBuf = device.createBuffer({
      size: outputByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    const readBuf = device.createBuffer({
      size: outputByteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    return { inputBuf, outputBuf, readBuf, outputByteSize }
  })

  const module = device.createShaderModule({ code: shaderSrc })
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  })
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: bufs.flatMap(({ inputBuf, outputBuf }, i) => [
      { binding: i * 2,     resource: { buffer: inputBuf } },
      { binding: i * 2 + 1, resource: { buffer: outputBuf } },
    ]),
  })

  const enc = device.createCommandEncoder()
  const pass = enc.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bindGroup)
  pass.dispatchWorkgroups(1)
  pass.end()
  bufs.forEach(({ outputBuf, readBuf, outputByteSize }) => {
    enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, outputByteSize)
  })
  device.queue.submit([enc.finish()])

  return Promise.all(bufs.map(async ({ readBuf, outputByteSize }) => {
    await readBuf.mapAsync(GPUMapMode.READ)
    const data = new Float32Array(readBuf.getMappedRange().slice(0))
    readBuf.unmap()
    return data
  }))
}
