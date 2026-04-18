// move.wgsl — bacteria movement compute pass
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

// Genome trait decoders (inlined from genome.ts)
const GENOME_SIZE: u32 = 16u;
const GENE_SPEED:        u32 = 0u;
const GENE_RESISTANCE:   u32 = 1u;
const GENE_METABOLISM:   u32 = 2u;
const GENE_REPRODUCTION: u32 = 3u;

fn traitSpeed(gene: u32) -> f32        { return f32(gene) / 4294967295.0; }
fn traitResistance(gene: u32) -> f32   { return f32(gene) / 4294967295.0; }
fn traitMetabolism(gene: u32) -> f32   { return 0.5 + (f32(gene) / 4294967295.0) * 1.5; }
fn traitReproduction(gene: u32) -> f32 { return 1.0 + (f32(gene) / 4294967295.0) * 2.0; }

// Uniforms and buffer bindings
struct Uniforms {
  seed:  u32,
  tick:  u32,
  count: u32,
  _pad:  u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;

const STRIDE: u32 = 22u;
const SIM_W:  f32 = 1024.0;
const SIM_H:  f32 = 1024.0;
const MAX_SPEED: f32 = 2.0;
const PI: f32 = 3.14159265358979323846;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= uniforms.count) { return; }

  let base = idx * STRIDE;

  // Copy all fields to output first
  for (var i: u32 = 0u; i < STRIDE; i++) {
    bac_out[base + i] = bac_in[base + i];
  }

  // alive is stored as 0.0 or 1.0 (plain float, not bit-packed)
  let alive = bac_in[base + 3u];
  if (alive == 0.0) { return; }

  // Genome genes are stored as integer-valued floats (u32 value written into f32 slot).
  // Use u32() conversion (not bitcast) to match the JS >>> 0 path in the CPU reference.
  let speedGene = u32(bac_in[base + 6u]);  // GENE_SPEED = 0, offset 6+0
  let speed = traitSpeed(speedGene) * MAX_SPEED;
  if (speed == 0.0) { return; }

  let rng = rngForBacterium(uniforms.seed, idx, uniforms.tick, 0u);  // STREAM_MOVE=0
  let angle = (f32(rng.x) / f32(0xFFFFFFFFu)) * 2.0 * PI;

  let px = bac_in[base + 0u];
  let py = bac_in[base + 1u];
  bac_out[base + 0u] = clamp(px + cos(angle) * speed, 0.0, SIM_W);
  bac_out[base + 1u] = clamp(py + sin(angle) * speed, 0.0, SIM_H);
}
