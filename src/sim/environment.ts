export interface EnvField {
  data: Float32Array
  width: number
  height: number
}

/** Paint a circular brush (additive, clamped to [0,1]) onto a CPU EnvField. */
export function applyBrush(
  field: EnvField,
  cx: number, cy: number,
  radius: number,
  value: number,
): void {
  const r2 = radius * radius
  for (let y = 0; y < field.height; y++) {
    for (let x = 0; x < field.width; x++) {
      const dx = x - cx, dy = y - cy
      if (dx*dx + dy*dy <= r2) {
        const i = y * field.width + x
        field.data[i] = Math.min(1, Math.max(0, field.data[i] + value))
      }
    }
  }
}

/** One step of discrete diffusion (5-point stencil, no-flux boundary). */
export function diffuseStep(field: EnvField, alpha: number): EnvField {
  const { data, width: w, height: h } = field
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      const n    = y > 0   ? data[(y-1)*w + x] : data[i]
      const s    = y < h-1 ? data[(y+1)*w + x] : data[i]
      const e    = x < w-1 ? data[y*w + x+1]   : data[i]
      const west = x > 0   ? data[y*w + x-1]   : data[i]
      out[i] = data[i] + alpha * (n + s + e + west - 4*data[i])
    }
  }
  return { data: out, width: w, height: h }
}

import type { GpuContext } from './gpu-context'

/** Upload a CPU EnvField to a RGBA32Float GPUTexture (r channel = field value). */
export function uploadEnvTexture(
  ctx: GpuContext,
  field: EnvField,
  texture: GPUTexture,
): void {
  const rgba = new Float32Array(field.width * field.height * 4)
  for (let i = 0; i < field.data.length; i++) {
    rgba[i * 4] = field.data[i]  // r = value, g/b/a = 0
  }
  ctx.device.queue.writeTexture(
    { texture },
    rgba,
    { bytesPerRow: field.width * 16, rowsPerImage: field.height },
    { width: field.width, height: field.height },
  )
}

/** Create a GPU texture for an environment field. */
export function createEnvTexture(ctx: GpuContext, width: number, height: number): GPUTexture {
  return ctx.device.createTexture({
    size: { width, height },
    format: 'rgba32float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.STORAGE_BINDING,
  })
}
