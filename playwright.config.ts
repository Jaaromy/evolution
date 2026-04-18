import { defineConfig, devices } from '@playwright/test'

export default defineConfig({
  testDir: './test/shader',
  use: {
    browserName: 'chromium',
    launchOptions: {
      args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan'],
    },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
