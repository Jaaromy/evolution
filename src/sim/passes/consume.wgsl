// consume.wgsl — bacteria food consumption compute pass.
// Each alive bacterium reads its grid cell (floor(x) + floor(y)*1024),
// then uses a CAS loop to safely consume min(desired, available) food.

const GENE_METABOLISM:   u32 = 2u;
fn traitMetabolism(gene: u32) -> f32 { return 0.5 + (f32(gene) / 4294967295.0) * 1.5; }

const BASE_CONSUME_RATE: f32 = 1.0;
const ENERGY_PER_FOOD:   f32 = 10.0;
const METABOLIC_COST:    f32 = 5.0;
const FOOD_SCALE:        f32 = 1000.0;
const STRIDE:            u32 = 22u;
const GRID_W:            u32 = 1024u;

struct Uniforms {
  seed:  u32,
  tick:  u32,
  count: u32,
  _pad:  u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;
@group(0) @binding(3) var<storage, read_write> food:     array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= uniforms.count) { return; }

  let base = idx * STRIDE;

  for (var i: u32 = 0u; i < STRIDE; i++) {
    bac_out[base + i] = bac_in[base + i];
  }

  let alive = bac_in[base + 3u];
  if (alive == 0.0) { return; }

  let metabolismGene = u32(bac_in[base + 8u]);
  let metabolism     = traitMetabolism(metabolismGene);
  let desired_raw    = u32(round(BASE_CONSUME_RATE * metabolism * FOOD_SCALE));

  let cx   = u32(clamp(i32(bac_in[base + 0u]), 0, 1023));
  let cy   = u32(clamp(i32(bac_in[base + 1u]), 0, 1023));
  let cell = cy * GRID_W + cx;

  // CAS loop: consume min(desired_raw, available) without underflow
  var old_food     = atomicLoad(&food[cell]);
  var consumed_raw = 0u;
  loop {
    consumed_raw = min(desired_raw, old_food);
    if (consumed_raw == 0u) { break; }
    let result = atomicCompareExchangeWeak(&food[cell], old_food, old_food - consumed_raw);
    if (result.exchanged) { break; }
    old_food = result.old_value;
  }

  let consumed   = f32(consumed_raw) / FOOD_SCALE;
  let new_energy = bac_in[base + 2u] + consumed * ENERGY_PER_FOOD - METABOLIC_COST;
  if (new_energy <= 0.0) {
    bac_out[base + 2u] = 0.0;
    bac_out[base + 3u] = 0.0;
  } else {
    bac_out[base + 2u] = new_energy;
  }
}
