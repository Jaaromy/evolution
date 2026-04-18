import { defineConfig, devices } from '@playwright/test'

export default defineConfig({
  testDir: './test/shader',
  webServer: {
    command: 'npm run dev',
    url: 'http://localhost:5173',
    reuseExistingServer: true,
  },
  use: {
    browserName: 'chromium',
    launchOptions: {
      args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan'],
    },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
