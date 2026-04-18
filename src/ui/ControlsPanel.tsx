import { useControls } from 'leva'
import { useSimStore } from '../state/store'
import { useEffect } from 'react'

export function ControlsPanel() {
  const setParam = useSimStore(s => s.setParam)
  const values = useControls({
    mutationRate:      { value: 0.001, min: 0, max: 0.01, step: 0.0001 },
    stressorStrength:  { value: 0,     min: 0, max: 1,    step: 0.01   },
  })
  useEffect(() => {
    setParam('mutationRate', values.mutationRate)
    setParam('stressorStrength', values.stressorStrength)
  }, [values.mutationRate, values.stressorStrength])
  return null  // Leva renders its own panel
}
