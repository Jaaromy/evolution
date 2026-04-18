// stress.wgsl — bacteria stress/death compute pass
// Hill equation determines probability of death given stressor level and resistance gene.
// pDeath = stressor^2 / (K^2 + stressor^2) * (1 - resistance)
// HILL_K = 0.3, HILL_N = 2
// Death roll: rng.x < threshold, where threshold = u32(pDeath * 4294967295.0)
// On death: buf[3] = 0.0 (alive), buf[2] = 0.0 (energy)

// Philox 4×32-10 PRNG (inlined from rng.ts)
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

fn mulhi32(a: u32, b: u32) -> u32 {
  let a_lo = a & 0xFFFFu;
  let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu;
  let b_hi = b >> 16u;
  let lo_lo = a_lo * b_lo;
  let lo_hi = a_lo * b_hi;
  let hi_lo = a_hi * b_lo;
  let hi_hi = a_hi * b_hi;
  let mid = (lo_lo >> 16u) + (lo_hi & 0xFFFFu) + (hi_lo & 0xFFFFu);
  return hi_hi + (lo_hi >> 16u) + (hi_lo >> 16u) + (mid >> 16u);
}

fn philox4x32round(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let hi0 = mulhi32(PHILOX_M0, ctr.x);
  let lo0 = PHILOX_M0 * ctr.x;
  let hi1 = mulhi32(PHILOX_M1, ctr.z);
  let lo1 = PHILOX_M1 * ctr.z;
  return vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

fn philox4x32(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  var c = ctr;
  var k = key;
  for (var r: u32 = 0u; r < 10u; r++) {
    k = vec2<u32>(k.x + PHILOX_W0, k.y + PHILOX_W1);
    c = philox4x32round(c, k);
  }
  return c;
}

fn rngForBacterium(seed: u32, bacteriumId: u32, tick: u32, stream: u32) -> vec4<u32> {
  let ctr = vec4<u32>(bacteriumId, tick, stream, 0u);
  let key = vec2<u32>(seed, 0u);
  return philox4x32(ctr, key);
}

// Genome trait decoders
fn traitResistance(gene: u32) -> f32 { return f32(gene) / 4294967295.0; }

// Hill equation constants
const HILL_K: f32 = 0.3;

// Simulation constants
const STREAM_DEATH: u32 = 1u;
const STRIDE:       u32 = 22u;

struct Uniforms {
  seed:     u32,
  tick:     u32,
  count:    u32,
  _pad:     u32,
  stressor: f32,
  _pad2:    u32,
  _pad3:    u32,
  _pad4:    u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;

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

  // Resistance gene at slot 7 (6 + GENE_RESISTANCE=1)
  let resistanceGene = u32(bac_in[base + 7u]);
  let resistance = traitResistance(resistanceGene);

  let stressor = uniforms.stressor;
  var pDeath: f32 = 0.0;
  if (stressor > 0.0) {
    let sn = stressor * stressor;          // HILL_N = 2
    let kn = HILL_K * HILL_K;
    pDeath = (sn / (kn + sn)) * (1.0 - resistance);
  }

  // Integer threshold comparison — bit-exact with CPU reference.
  // +0.5 before truncation replicates Math.round() used in stress.ts.
  let threshold = u32(pDeath * 4294967295.0 + 0.5);
  let rng = rngForBacterium(uniforms.seed, idx, uniforms.tick, STREAM_DEATH);
  if (rng.x < threshold) {
    bac_out[base + 3u] = 0.0;  // die
    bac_out[base + 2u] = 0.0;  // energy → 0
  }
}
