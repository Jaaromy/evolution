export const SIM_WIDTH = 1024
export const SIM_HEIGHT = 1024
export const MAX_BACTERIA = 1_048_576

const GENOME_SIZE = 16
export const GENOME_WORDS = GENOME_SIZE

// Bacteria buffer layout: x, y, energy, alive, id, parent_id, genome[16]
// slot 0:x  1:y  2:energy  3:alive  4:id  5:parent_id  6-21:genome
export const BACTERIA_STRIDE_F32   = 6 + GENOME_WORDS      // 22
export const BACTERIA_STRIDE_BYTES = BACTERIA_STRIDE_F32 * 4 // 88

export const STREAM_MOVE      = 0
export const STREAM_DEATH     = 1
export const STREAM_MUTATE    = 2
export const STREAM_REPRODUCE = 3

// IMPORTANT: hardcoded in src/sim/passes/reproduce.wgsl as const MAX_BIRTHS: u32 = 1024u
export const MAX_BIRTHS_PER_TICK = 1024

export const INITIAL_BACTERIA_COUNT   = 1024
export const MS_PER_SECOND            = 1000
export const STATS_INTERVAL_TICKS     = 60
export const PHYLOGENY_INTERVAL_TICKS = 60
export const U32_MAX                  = 0xFFFFFFFF
export const GENOME_HASH_MULTIPLIER   = 0x9e3779b9

export const DISH_CENTER_X = SIM_WIDTH  / 2  // 512
export const DISH_CENTER_Y = SIM_HEIGHT / 2  // 512
export const DISH_RADIUS   = SIM_WIDTH  / 2  // 512

// Food grid constants
export const FOOD_SCALE            = 1000     // raw u32 units per 1.0 food unit
export const FOOD_INITIAL_PER_CELL = 100 * FOOD_SCALE  // 100_000 raw units
export const FOOD_DIFFUSE_ALPHA    = 0.1
