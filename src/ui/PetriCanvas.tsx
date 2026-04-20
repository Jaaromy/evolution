import { useEffect, useRef } from 'react'
import { createGpuContext } from '../sim/gpu-context'
import { createBacteriaBuffers } from '../sim/bacteria-buffer'
import { seedBacteria } from '../sim/seed'
import { Scheduler } from '../sim/scheduler'
import { PetriRenderer } from '../render/petri-renderer'
import { useSimStore } from '../state/store'
import { INITIAL_BACTERIA_COUNT } from '../sim/constants'

export function PetriCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const { setTick, restartKey, restartSeed } = useSimStore()

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    let animId: number
    let destroyed = false

    async function init() {
      const ctx = await createGpuContext()
      if (destroyed) { ctx.device.destroy(); return }

      const bacteria = createBacteriaBuffers(ctx)
      seedBacteria(ctx.device, bacteria.a, INITIAL_BACTERIA_COUNT, restartSeed)

      const gpuCtx = canvas!.getContext('webgpu')!
      gpuCtx.configure({ device: ctx.device, format: ctx.format })

      const renderer = new PetriRenderer(ctx, bacteria, canvas!)
      await renderer.init()
      if (destroyed) { ctx.device.destroy(); return }

      const scheduler = new Scheduler(ctx, bacteria, { seed: restartSeed, speed: 1, paused: false })
      await scheduler.init(INITIAL_BACTERIA_COUNT)
      if (destroyed) { ctx.device.destroy(); return }

      let last = performance.now()
      function frame(now: number) {
        if (destroyed) return
        const dt = now - last; last = now
        const state = useSimStore.getState()
        scheduler.config.speed        = state.speed
        scheduler.config.paused       = state.paused
        scheduler.config.stressor     = state.params.stressorStrength
        scheduler.config.mutationRate = state.params.mutationRate
        scheduler.step(dt)
        setTick(scheduler.getTick())
        renderer.draw(scheduler.getCount() || INITIAL_BACTERIA_COUNT, scheduler.foodBuf)
        animId = requestAnimationFrame(frame)
      }
      animId = requestAnimationFrame(frame)
    }

    init().catch(console.error)
    return () => { destroyed = true; cancelAnimationFrame(animId) }
  }, [restartKey, restartSeed])

  return (
    <div style={{ flex: 1, minWidth: 0, alignSelf: 'flex-start', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
      <div style={{
        width: 'min(100%, 100vh, 1024px)',
        aspectRatio: '1',
        borderRadius: '50%',
        overflow: 'hidden',
        boxShadow: '0 0 0 2px #2a3a4a, 0 0 40px rgba(0,0,0,0.6)',
      }}>
        <canvas ref={canvasRef} style={{ width: '100%', height: '100%', display: 'block' }} />
      </div>
    </div>
  )
}
