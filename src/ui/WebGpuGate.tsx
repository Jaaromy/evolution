import React from 'react'

export function isWebGpuAvailable(nav: Navigator): boolean {
  return 'gpu' in nav && nav.gpu !== undefined
}

export function WebGpuGate({ children }: { children: React.ReactNode }) {
  if (!isWebGpuAvailable(navigator)) {
    return (
      <div style={{ padding: '2rem', fontFamily: 'monospace' }}>
        <h2>WebGPU not available</h2>
        <p>This simulation requires WebGPU. Use Chrome 113+, Edge 113+,
           Firefox Nightly, or Safari 17+.</p>
      </div>
    )
  }
  return <>{children}</>
}
