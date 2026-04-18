import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    include: ['test/unit/**/*.test.ts', 'test/analytical/**/*.test.ts', 'test/golden/**/*.test.ts'],
    coverage: { provider: 'v8', reporter: ['text', 'lcov'] },
    testTimeout: 30000,
  },
})
