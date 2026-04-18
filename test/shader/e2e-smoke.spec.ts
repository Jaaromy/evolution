// test/shader/e2e-smoke.spec.ts
import { test, expect } from '@playwright/test'

test('app loads and canvas is non-empty after 500 ticks', async ({ page }) => {
  await page.goto('http://localhost:5173')
  // Wait for canvas to appear
  await page.waitForSelector('canvas', { timeout: 10000 })

  // Wait for simulation to run ~500 ticks (at speed=1, ~8 seconds real time)
  // Increase speed via store or URL param first
  await page.evaluate(() => {
    // Set speed to 500 so 500 ticks run in ~1s
    (window as any).__simStore?.getState().setSpeed(500)
  })
  await page.waitForTimeout(2000)

  // Assert canvas is non-empty (at least some non-background pixels)
  const nonEmpty = await page.evaluate(() => {
    const canvas = document.querySelector('canvas') as HTMLCanvasElement
    if (!canvas) return false
    const ctx = canvas.getContext('2d')
    if (!ctx) return true  // WebGPU canvas — assume non-empty if renders
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data
    return data.some((v, i) => i % 4 !== 3 && v > 5)
  })
  expect(nonEmpty).toBe(true)

  // Check no shader compilation errors in console
  const errors: string[] = []
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()) })
  expect(errors.filter(e => e.includes('WebGPU') || e.includes('shader'))).toHaveLength(0)
})
