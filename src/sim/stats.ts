export interface SimStats {
  tick: number
  populationCount: number
  traitHistograms: {
    speed: number[]
    resistance: number[]
    metabolism: number[]
  }
  diversityIndex: number
  dominantGenomeHash: number
}

export class StatsCollector {
  async requestSnapshot(tick: number): Promise<SimStats> {
    // TODO: dispatch GPU reduction pass, mapAsync, parse
    return {
      tick,
      populationCount: 0,
      traitHistograms: { speed: [], resistance: [], metabolism: [] },
      diversityIndex: 0,
      dominantGenomeHash: 0,
    }
  }
}
