import { useEffect, useRef } from 'react'
import { createGpuContext } from '../sim/gpu-context'
import { createBacteriaBuffers } from '../sim/bacteria-buffer'
import { seedBacteria } from '../sim/seed'
import { Scheduler } from '../sim/scheduler'
import { PetriRenderer } from '../render/petri-renderer'
import { useSimStore } from '../state/store'
import { INITIAL_BACTERIA_COUNT, SIM_WIDTH, SIM_HEIGHT, FOOD_INITIAL_PER_CELL } from '../sim/constants'

export function PetriCanvas() {
  const canvasRef  = useRef<HTMLCanvasElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const schedulerRef = useRef<Scheduler | null>(null)
  const { setTick, restartKey, restartSeed } = useSimStore()

  // Overlay drawing + pointer logic
  useEffect(() => {
    const overlay = overlayRef.current
    if (!overlay) return
    const ctx2d = overlay.getContext('2d')!

    let pointerDown = false
    let lastDeposit = 0
    let rafPending = false
    let lastMoveEvent: PointerEvent | null = null

    function getSimCoords(e: PointerEvent): { simX: number; simY: number } {
      const rect = overlay.getBoundingClientRect()
      const simX = ((e.clientX - rect.left) / rect.width) * SIM_WIDTH
      const simY = ((e.clientY - rect.top) / rect.height) * SIM_HEIGHT
      return { simX, simY }
    }

    function drawCircle(e: PointerEvent) {
      const state = useSimStore.getState()
      if (!state.params.pipetteActive) { ctx2d.clearRect(0, 0, overlay.width, overlay.height); return }
      const rect = overlay.getBoundingClientRect()
      const scaleX = overlay.width / rect.width
      const scaleY = overlay.height / rect.height
      const px = (e.clientX - rect.left) * scaleX
      const py = (e.clientY - rect.top) * scaleY
      const radiusPx = (state.params.pipetteRadius / SIM_WIDTH) * overlay.width
      ctx2d.clearRect(0, 0, overlay.width, overlay.height)
      ctx2d.beginPath()
      ctx2d.arc(px, py, radiusPx, 0, Math.PI * 2)
      ctx2d.strokeStyle = 'rgba(0,0,0,0.5)'
      ctx2d.lineWidth = 4
      ctx2d.stroke()
      const hue = Math.round((1 - state.params.pipetteAmount) * 240)
      ctx2d.beginPath()
      ctx2d.arc(px, py, radiusPx, 0, Math.PI * 2)
      ctx2d.strokeStyle = `hsla(${hue}, 100%, 60%, 0.9)`
      ctx2d.lineWidth = 2
      ctx2d.stroke()
    }

    function tryDeposit(e: PointerEvent) {
      const scheduler = schedulerRef.current
      if (!scheduler) return
      const state = useSimStore.getState()
      if (!state.params.pipetteActive) return
      const now = performance.now()
      if (now - lastDeposit < 16) return
      lastDeposit = now
      const { simX, simY } = getSimCoords(e)
      const amountRaw = Math.round(state.params.pipetteAmount * FOOD_INITIAL_PER_CELL)
      scheduler.addFood(simX, simY, state.params.pipetteRadius, amountRaw)
    }

    function onPointerMove(e: PointerEvent) {
      lastMoveEvent = e
      if (!rafPending) {
        rafPending = true
        requestAnimationFrame(() => {
          rafPending = false
          if (lastMoveEvent) drawCircle(lastMoveEvent)
        })
      }
      if (pointerDown) tryDeposit(e)
    }

    function onPointerDown(e: PointerEvent) {
      const state = useSimStore.getState()
      if (!state.params.pipetteActive) return
      pointerDown = true
      overlay.setPointerCapture(e.pointerId)
      tryDeposit(e)
    }

    function onPointerUp(e: PointerEvent) {
      pointerDown = false
      overlay.releasePointerCapture(e.pointerId)
    }

    function onPointerLeave() {
      if (!pointerDown) ctx2d.clearRect(0, 0, overlay.width, overlay.height)
    }

    overlay.addEventListener('pointermove', onPointerMove)
    overlay.addEventListener('pointerdown', onPointerDown)
    overlay.addEventListener('pointerup', onPointerUp)
    overlay.addEventListener('pointercancel', onPointerUp)
    overlay.addEventListener('pointerleave', onPointerLeave)

    return () => {
      overlay.removeEventListener('pointermove', onPointerMove)
      overlay.removeEventListener('pointerdown', onPointerDown)
      overlay.removeEventListener('pointerup', onPointerUp)
      overlay.removeEventListener('pointercancel', onPointerUp)
      overlay.removeEventListener('pointerleave', onPointerLeave)
    }
  }, [])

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

      schedulerRef.current = scheduler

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
    return () => {
      destroyed = true
      cancelAnimationFrame(animId)
      schedulerRef.current = null
    }
  }, [restartKey, restartSeed])

  const pipetteActive = useSimStore(s => s.params.pipetteActive)

  return (
    <div style={{ flex: 1, minWidth: 0, alignSelf: 'flex-start', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
      <div style={{
        width: 'min(100%, 100vh, 1024px)',
        aspectRatio: '1',
        borderRadius: '50%',
        overflow: 'hidden',
        boxShadow: '0 0 0 2px #2a3a4a, 0 0 40px rgba(0,0,0,0.6)',
        position: 'relative',
      }}>
        <canvas ref={canvasRef} style={{ width: '100%', height: '100%', display: 'block' }} />
        <canvas
          ref={overlayRef}
          width={1024}
          height={1024}
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: '100%',
            height: '100%',
            zIndex: 1,
            pointerEvents: pipetteActive ? 'auto' : 'none',
            cursor: pipetteActive ? 'crosshair' : 'default',
          }}
        />
      </div>
    </div>
  )
}
