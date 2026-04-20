// Philox 4×32-10
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

fn mulhi32(a: u32, b: u32) -> u32 {
  let a_lo = a & 0xFFFFu; let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu; let b_hi = b >> 16u;
  let lo_lo = a_lo * b_lo; let lo_hi = a_lo * b_hi;
  let hi_lo = a_hi * b_lo; let hi_hi = a_hi * b_hi;
  let mid = (lo_lo >> 16u) + (lo_hi & 0xFFFFu) + (hi_lo & 0xFFFFu);
  return hi_hi + (lo_hi >> 16u) + (hi_lo >> 16u) + (mid >> 16u);
}
fn philox4x32round(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let hi0 = mulhi32(PHILOX_M0, ctr.x); let lo0 = PHILOX_M0 * ctr.x;
  let hi1 = mulhi32(PHILOX_M1, ctr.z); let lo1 = PHILOX_M1 * ctr.z;
  return vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}
fn philox4x32(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  var c = ctr; var k = key;
  for (var r: u32 = 0u; r < 10u; r++) {
    k = vec2<u32>(k.x + PHILOX_W0, k.y + PHILOX_W1);
    c = philox4x32round(c, k);
  }
  return c;
}
fn rngForBacterium(seed: u32, id: u32, tick: u32, stream: u32) -> vec4<u32> {
  return philox4x32(vec4<u32>(id, tick, stream, 0u), vec2<u32>(seed, 0u));
}

// Genome traits
fn traitReproduction(gene: u32) -> f32 { return 1.0 + (f32(gene) / 4294967295.0) * 2.0; }

// Reproduce pass
const STRIDE:         u32 = 22u;
const BASE_THRESHOLD: f32 = 200.0;
const MAX_BIRTHS:     u32 = 1024u;

struct Uniforms {
  seed: u32, tick: u32, count: u32, next_id: u32,
  mutation_rate: f32, _p1: u32, _p2: u32, _p3: u32,
}

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;
@group(0) @binding(3) var<storage, read_write> out_count:    atomic<u32>;
@group(0) @binding(4) var<storage, read_write> birth_events: array<u32>;

fn loadGene(v: f32) -> u32 { return u32(min(v, 4294967295.0)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base = i * STRIDE;

  // Copy parent to output
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[base + j] = bacteria_in[base + j];
  }
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }

  let reproGene = loadGene(bacteria_in[base + 9u]);
  let threshold = traitReproduction(reproGene) * BASE_THRESHOLD;
  let energy    = bacteria_in[base + 2u];
  if (energy < threshold) { return; }

  bacteria_out[base + 2u] = energy * 0.5;
  bacteria_out[base + 22u] = bacteria_in[base + 22u] * 0.5;  // split food with child

  let slot = atomicAdd(&out_count, 1u);
  if (slot - uniforms.count >= MAX_BIRTHS) { return; }

  let cbase    = slot * STRIDE;
  let child_id = uniforms.next_id + slot - uniforms.count;

  bacteria_out[cbase + 0u] = bacteria_in[base + 0u];
  bacteria_out[cbase + 1u] = bacteria_in[base + 1u];
  bacteria_out[cbase + 2u] = bacteria_out[base + 2u];
  bacteria_out[cbase + 3u] = 1.0;
  bacteria_out[cbase + 4u] = f32(child_id);
  bacteria_out[cbase + 5u] = bacteria_in[base + 4u];
  bacteria_out[cbase + 22u] = bacteria_out[base + 22u];  // child gets same food as parent after split

  let rng           = rngForBacterium(uniforms.seed, i, uniforms.tick, 2u);
  let mut_threshold = u32(round(uniforms.mutation_rate * 4294967295.0));
  var rng_arr       = array<u32, 4>(rng.x, rng.y, rng.z, rng.w);

  for (var g: u32 = 0u; g < 16u; g++) {
    let gene     = loadGene(bacteria_in[base + 6u + g]);
    let rng_word = rng_arr[g % 4u];
    var new_gene = gene;
    if (rng_word < mut_threshold) { new_gene = gene ^ (rng_word * 0x9E3779B9u); }
    bacteria_out[cbase + 6u + g] = f32(new_gene);
  }

  let ebase = (slot - uniforms.count) * 6u;
  birth_events[ebase + 0u] = loadGene(bacteria_in[base + 4u]);   // parentId
  birth_events[ebase + 1u] = child_id;                            // childId
  birth_events[ebase + 2u] = loadGene(bacteria_out[cbase + 6u]); // speedGene (post-mutation)
  birth_events[ebase + 3u] = loadGene(bacteria_out[cbase + 7u]); // resistanceGene
  birth_events[ebase + 4u] = loadGene(bacteria_out[cbase + 8u]); // metabolismGene
  birth_events[ebase + 5u] = loadGene(bacteria_out[cbase + 9u]); // reproductionGene
}
