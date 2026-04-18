// consume.wgsl — bacteria food consumption compute pass
// Each alive bacterium consumes food from its cell based on metabolism gene.
// Energy gain = min(metabolism * BASE_CONSUME_RATE, food) * ENERGY_PER_FOOD
//
// Parity test note: food is passed as a per-bacterium value in a separate
// storage buffer (food_in[idx]). In the real simulation, food comes from a
// shared grid with atomic contention; for the single-bacterium parity test
// there is no contention so no atomics are needed.

// Genome trait decoders
const GENE_METABOLISM: u32 = 2u;

fn traitMetabolism(gene: u32) -> f32 { return 0.5 + (f32(gene) / 4294967295.0) * 1.5; }

// Simulation constants
const BASE_CONSUME_RATE: f32 = 1.0;
const ENERGY_PER_FOOD:   f32 = 10.0;
const STRIDE:            u32 = 22u;

struct Uniforms {
  seed:  u32,
  tick:  u32,
  count: u32,
  _pad:  u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;
@group(0) @binding(3) var<storage, read>       food_in:  array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= uniforms.count) { return; }

  let base = idx * STRIDE;

  // Copy all fields to output first
  for (var i: u32 = 0u; i < STRIDE; i++) {
    bac_out[base + i] = bac_in[base + i];
  }

  let alive = bac_in[base + 3u];
  if (alive == 0.0) { return; }

  // Metabolism gene at slot 8 (6 + GENE_METABOLISM=2)
  let metabolismGene = u32(bac_in[base + 8u]);
  let metabolism = traitMetabolism(metabolismGene);

  let food = food_in[idx];
  let desired = BASE_CONSUME_RATE * metabolism;
  let consumed = min(desired, max(0.0, food));

  bac_out[base + 2u] = bac_in[base + 2u] + consumed * ENERGY_PER_FOOD;
}
