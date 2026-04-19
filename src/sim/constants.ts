export const SIM_WIDTH = 1024 // env texture width in cells
export const SIM_HEIGHT = 1024 // env texture height in cells
export const MAX_BACTERIA = 1_048_576 // 2^20 — power of 2 for compact pass

const GENOME_SIZE = 16 // must match genome.ts GENOME_SIZE

// Re-export as GENOME_WORDS (alias used in buffer math)
export const GENOME_WORDS = GENOME_SIZE

// Bacteria buffer layout in f32-sized slots
// slot 0: x, 1: y, 2: energy, 3: alive, 4: id, 5: parent_id, 6-21: genome, 22: food_reserve
export const BACTERIA_STRIDE_F32 = 6 + GENOME_WORDS + 1 // 23
export const BACTERIA_STRIDE_BYTES = BACTERIA_STRIDE_F32 * 4 // 88

// RNG stream indices (which stream each pass uses per bacterium)
export const STREAM_MOVE = 0
export const STREAM_DEATH = 1
export const STREAM_MUTATE = 2
export const STREAM_REPRODUCE = 3

// IMPORTANT: hardcoded in src/sim/passes/reproduce.wgsl as const MAX_BIRTHS: u32 = 1024u
export const MAX_BIRTHS_PER_TICK = 1024

export const INITIAL_BACTERIA_COUNT = 1024
export const MS_PER_SECOND          = 1000
export const STATS_INTERVAL_TICKS   = 60
export const PHYLOGENY_INTERVAL_TICKS = 60
export const U32_MAX                = 0xFFFFFFFF
export const GENOME_HASH_MULTIPLIER = 0x9e3779b9

// Dish geometry — circular boundary in cell coordinates.
// IMPORTANT: DISH_CENTER_X/Y and DISH_RADIUS are hardcoded in move.wgsl (WGSL can't import TS).
// If these change, update DISH_CENTER and DISH_RADIUS in src/sim/passes/move.wgsl to match.
export const DISH_CENTER_X = SIM_WIDTH  / 2  // 512
export const DISH_CENTER_Y = SIM_HEIGHT / 2  // 512
export const DISH_RADIUS   = SIM_WIDTH  / 2  // 512
