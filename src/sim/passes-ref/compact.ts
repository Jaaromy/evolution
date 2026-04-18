import { BACTERIA_STRIDE_F32 } from '../constants'

export function compactPass(
  buffer: Float32Array,
  count: number,
): { output: Float32Array; count: number } {
  const alive: Float32Array[] = []
  for (let i = 0; i < count; i++) {
    const base = i * BACTERIA_STRIDE_F32
    if (buffer[base + 3] === 1) {
      alive.push(buffer.slice(base, base + BACTERIA_STRIDE_F32))
    }
  }
  const output = new Float32Array(alive.length * BACTERIA_STRIDE_F32)
  alive.forEach((slice, i) => output.set(slice, i * BACTERIA_STRIDE_F32))
  return { output, count: alive.length }
}
