import { create } from 'zustand'
import type { SimStats } from '../sim/stats'
import type { PhylogenyNode } from '../sim/phylogeny'

export interface SavedSeed {
  name: string
  seed: number
}

const SAVED_SEEDS_KEY = 'evo.savedSeeds'

function loadSavedSeeds(): SavedSeed[] {
  try {
    return JSON.parse(localStorage.getItem(SAVED_SEEDS_KEY) ?? '[]')
  } catch {
    return []
  }
}

function persistSavedSeeds(seeds: SavedSeed[]): void {
  try {
    localStorage.setItem(SAVED_SEEDS_KEY, JSON.stringify(seeds))
  } catch {
    // private mode / quota — ignore
  }
}

export interface SimParams {
  mutationRate: number
  stressorStrength: number
  seedInput: string
  pipetteActive: boolean
  pipetteRadius: number
  pipetteAmount: number
}

export interface EventEntry {
  tick: number
  type: 'stressor' | 'param_change' | 'capacity_full' | 'snapshot'
  detail: string
}

interface SimStore {
  paused: boolean
  speed: number
  tick: number
  params: SimParams
  events: EventEntry[]
  stats: SimStats | null
  phylogeny: Record<number, PhylogenyNode> | null
  restartKey: number
  restartSeed: number
  savedSeeds: SavedSeed[]

  setSpeed(s: number): void
  setPaused(p: boolean): void
  setParam<K extends keyof SimParams>(key: K, value: SimParams[K]): void
  addEvent(e: EventEntry): void
  setStats(s: SimStats): void
  setTick(t: number): void
  setPhylogeny(tree: Record<number, PhylogenyNode>): void
  restart(seed: number): void
  saveSeed(name: string, seed: number): void
  deleteSeed(name: string): void
}

export const useSimStore = create<SimStore>((set) => ({
  paused: false,
  speed: 1,
  tick: 0,
  params: { mutationRate: 0.001, stressorStrength: 0, seedInput: '42', pipetteActive: false, pipetteRadius: 30, pipetteAmount: 0.5 },
  events: [],
  stats: null,
  phylogeny: null,
  restartKey: 0,
  restartSeed: 42,
  savedSeeds: loadSavedSeeds(),

  setSpeed:     (speed)   => set({ speed }),
  setPaused:    (paused)  => set({ paused }),
  setParam:     (key, value) => set((s) => ({ params: { ...s.params, [key]: value } })),
  addEvent:     (e) => set((s) => ({ events: [e, ...s.events].slice(0, 200) })),
  setStats:     (stats)   => set({ stats }),
  setTick:      (tick)    => set({ tick }),
  setPhylogeny: (phylogeny) => set({ phylogeny }),
  restart:      (seed) => set((s) => ({ restartKey: s.restartKey + 1, restartSeed: seed })),
  saveSeed: (name, seed) => set((s) => {
    const existing = s.savedSeeds.findIndex(x => x.name === name)
    const next = existing >= 0
      ? s.savedSeeds.map((x, i) => i === existing ? { name, seed } : x)
      : [...s.savedSeeds, { name, seed }]
    persistSavedSeeds(next)
    return { savedSeeds: next }
  }),
  deleteSeed: (name) => set((s) => {
    const next = s.savedSeeds.filter(x => x.name !== name)
    persistSavedSeeds(next)
    return { savedSeeds: next }
  }),
}))
