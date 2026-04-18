// src/state/store.ts
import { create } from 'zustand'
import type { SimStats } from '../sim/stats'

export interface SimParams {
  mutationRate: number    // [0, 0.01]
  stressorStrength: number // [0, 1]
  seedInput: string
}

export interface EventEntry {
  tick: number
  type: 'stressor' | 'param_change' | 'capacity_full' | 'snapshot'
  detail: string
}

interface SimStore {
  paused: boolean
  speed: number           // ticks/real-second
  tick: number
  params: SimParams
  events: EventEntry[]
  stats: SimStats | null

  setSpeed(s: number): void
  setPaused(p: boolean): void
  setParam<K extends keyof SimParams>(key: K, value: SimParams[K]): void
  addEvent(e: EventEntry): void
  setStats(s: SimStats): void
  setTick(t: number): void
}

export const useSimStore = create<SimStore>((set) => ({
  paused: false,
  speed: 1,
  tick: 0,
  params: { mutationRate: 0.001, stressorStrength: 0, seedInput: '42' },
  events: [],
  stats: null,

  setSpeed: (speed) => set({ speed }),
  setPaused: (paused) => set({ paused }),
  setParam: (key, value) => set((s) => ({ params: { ...s.params, [key]: value } })),
  addEvent: (e) => set((s) => ({ events: [e, ...s.events].slice(0, 200) })),
  setStats: (stats) => set({ stats }),
  setTick: (tick) => set({ tick }),
}))
