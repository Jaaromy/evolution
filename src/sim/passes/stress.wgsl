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

// Genome trait
fn traitResistance(gene: u32) -> f32 { return f32(gene) / 4294967295.0; }

// Stress pass
const STRIDE: u32 = 23u;
const HILL_K: f32 = 0.3;
const HILL_N: f32 = 2.0;

struct Uniforms {
  seed: u32, tick: u32, count: u32, _pad: u32,
  stressor: f32, _p1: u32, _p2: u32, _p3: u32,
}

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;

fn loadGene(v: f32) -> u32 { return u32(min(v, 4294967295.0)); }

fn hillDeathProb(stressor: f32, resistance: f32) -> f32 {
  if (stressor <= 0.0) { return 0.0; }
  let sn = pow(stressor, HILL_N);
  let kn = pow(HILL_K, HILL_N);
  return (sn / (kn + sn)) * (1.0 - resistance);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base = i * STRIDE;
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[base + j] = bacteria_in[base + j];
  }
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }
  let resistance = traitResistance(loadGene(bacteria_in[base + 7u]));
  let pDeath     = hillDeathProb(uniforms.stressor, resistance);
  let threshold  = u32(round(pDeath * 4294967295.0));
  let rng        = rngForBacterium(uniforms.seed, i, uniforms.tick, 1u);
  if (rng.x < threshold) {
    bacteria_out[base + 3u] = 0.0;
    bacteria_out[base + 2u] = 0.0;
  }
}
