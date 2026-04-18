import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import { WebGpuGate } from './ui/WebGpuGate'
import { useSimStore } from './state/store'

// development-only debug access
if (import.meta.env.DEV) {
  (window as any).__simStore = useSimStore
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <WebGpuGate>
      <App />
    </WebGpuGate>
  </React.StrictMode>
)
