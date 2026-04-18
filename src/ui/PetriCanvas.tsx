import { useEffect, useRef } from 'react'
import { createGpuContext } from '../sim/gpu-context'
import { createBacteriaBuffers } from '../sim/bacteria-buffer'
import { Scheduler } from '../sim/scheduler'
import { PetriRenderer } from '../render/petri-renderer'
import { useSimStore } from '../state/store'

export function PetriCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const { setTick } = useSimStore()

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    let animId: number

    async function init() {
      const ctx = await createGpuContext()
      const bacteria = createBacteriaBuffers(ctx)

      // Configure the WebGPU context before renderer init so the canvas is ready
      const gpuCtx = canvas!.getContext('webgpu')!
      gpuCtx.configure({ device: ctx.device, format: ctx.format })

      const renderer = new PetriRenderer(ctx, bacteria, canvas!)
      await renderer.init()

      const scheduler = new Scheduler(ctx, bacteria, { seed: 42, speed: 1, paused: false })

      let last = performance.now()
      function frame(now: number) {
        const dt = now - last; last = now
        const state = useSimStore.getState()
        scheduler.config.speed = state.speed
        scheduler.config.paused = state.paused
        scheduler.step(dt)
        setTick(scheduler.getTick())
        renderer.draw(0)  // count=0 until GPU compute passes are wired
        animId = requestAnimationFrame(frame)
      }
      animId = requestAnimationFrame(frame)
    }

    init().catch(console.error)
    return () => cancelAnimationFrame(animId)
  }, [])

  return <canvas ref={canvasRef} style={{ width: '100%', height: '100%' }} />
}
