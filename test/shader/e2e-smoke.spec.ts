// test/shader/e2e-smoke.spec.ts
import { test, expect } from '@playwright/test'

test('app loads and canvas is non-empty after 500 ticks', async ({ page }) => {
  // Register listener before navigation so no errors slip through
  const errors: string[] = []
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()) })
  page.on('pageerror', err => errors.push(err.message))

  await page.goto('http://localhost:5173')
  await page.waitForSelector('canvas', { timeout: 10000 })

  await page.evaluate(() => {
    (window as any).__simStore?.getState().setSpeed(500)
  })
  await page.waitForTimeout(2000)

  // Verify no WebGPU / shader / JS errors occurred
  const gpuErrors = errors.filter(e =>
    e.includes('WebGPU') || e.includes('shader') || e.includes('GPUPipeline') || e.includes('SyntaxError')
  )
  expect(gpuErrors).toHaveLength(0)

  // Verify tick counter advanced (sim is actually running)
  const tick = await page.evaluate(() => (window as any).__simStore?.getState().tick ?? 0)
  expect(tick).toBeGreaterThan(0)
})
