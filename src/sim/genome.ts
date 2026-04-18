export const GENOME_SIZE = 16

// Gene indices (which u32 in the genome array encodes which trait)
export const GENE_SPEED        = 0   // movement speed
export const GENE_RESISTANCE   = 1   // antibiotic/stressor resistance
export const GENE_METABOLISM   = 2   // food consumption rate
export const GENE_REPRODUCTION = 3   // reproduction threshold multiplier
// genes 4-15: neutral variation / future expansion

// Trait decoders: u32 gene → float in biologically meaningful range
// Clamp before >>> 0 because Float32Array rounds 0xFFFFFFFF → 4294967296.0,
// and 4294967296 >>> 0 = 0 in JS (wraps to 0).
function u32(gene: number): number {
  return Math.min(gene, 0xFFFFFFFF) >>> 0
}

/** Speed: 0.0 (immobile) → 1.0 (max speed) */
export function traitSpeed(gene: number): number {
  return u32(gene) / 0xFFFFFFFF
}

/** Resistance: 0.0 (none) → 1.0 (full) */
export function traitResistance(gene: number): number {
  return u32(gene) / 0xFFFFFFFF
}

/**
 * Metabolism: 0.5 (slow) → 2.0 (fast)
 * Range chosen so baseline can survive marginal food.
 */
export function traitMetabolism(gene: number): number {
  return 0.5 + (u32(gene) / 0xFFFFFFFF) * 1.5
}

/** Reproduction threshold multiplier: 1.0 → 3.0 */
export function traitReproduction(gene: number): number {
  return 1.0 + (u32(gene) / 0xFFFFFFFF) * 2.0
}

/**
 * Mutate genome: for each gene, if rng word < threshold, XOR gene with
 * a deterministic flip mask. Integer comparison → bit-identical on CPU and GPU.
 */
export function mutateGenome(
  genome: Uint32Array,
  rng: [number, number, number, number],
  mutationRate: number,
): Uint32Array {
  const result = new Uint32Array(genome)
  const threshold = Math.round(mutationRate * 0xFFFFFFFF) >>> 0
  for (let i = 0; i < GENOME_SIZE; i++) {
    const rngWord = rng[i % 4] >>> 0
    if (rngWord < threshold) {
      result[i] = (result[i] ^ (rngWord * 0x9E3779B9)) >>> 0
    }
  }
  return result
}

// WGSL string — identical logic, for GPU shaders
export const GENOME_WGSL = /* wgsl */`
const GENOME_SIZE: u32 = 16u;
const GENE_SPEED:        u32 = 0u;
const GENE_RESISTANCE:   u32 = 1u;
const GENE_METABOLISM:   u32 = 2u;
const GENE_REPRODUCTION: u32 = 3u;

fn traitSpeed(gene: u32) -> f32        { return f32(gene) / 4294967295.0; }
fn traitResistance(gene: u32) -> f32   { return f32(gene) / 4294967295.0; }
fn traitMetabolism(gene: u32) -> f32   { return 0.5 + (f32(gene) / 4294967295.0) * 1.5; }
fn traitReproduction(gene: u32) -> f32 { return 1.0 + (f32(gene) / 4294967295.0) * 2.0; }
`
