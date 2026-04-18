// reproduce.wgsl — bacteria reproduction compute pass
// If energy >= traitReproduction(gene) * BASE_THRESHOLD, bacterium splits:
//   - parent energy halved
//   - child written to bac_out at slot allocated by atomicAdd on counter buffer
// Genome is mutated (with rate from uniforms) for the child.
//
// Parity test simplification: for the single-bacterium parity test we verify
// that the parent energy is halved when the threshold is met, and the child
// appears at bac_out slot 1 (counter starts at 1, pre-loaded with parent).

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
const GENOME_SIZE:       u32 = 16u;
const GENE_REPRODUCTION: u32 = 3u;

fn traitReproduction(gene: u32) -> f32 { return 1.0 + (f32(gene) / 4294967295.0) * 2.0; }

// Simulation constants
const BASE_THRESHOLD: f32 = 200.0;
const STREAM_MUTATE:  u32 = 2u;
const STRIDE:         u32 = 22u;

struct Uniforms {
  seed:         u32,
  tick:         u32,
  count:        u32,
  nextId:       u32,
  mutationRate: f32,
  _pad1:        u32,
  _pad2:        u32,
  _pad3:        u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;
@group(0) @binding(3) var<storage, read_write> counter:  array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= uniforms.count) { return; }

  let base = idx * STRIDE;

  // Copy parent to output
  for (var i: u32 = 0u; i < STRIDE; i++) {
    bac_out[base + i] = bac_in[base + i];
  }

  let alive = bac_in[base + 3u];
  if (alive == 0.0) { return; }

  // Reproduction gene at slot 9 (6 + GENE_REPRODUCTION=3)
  let reproGene = u32(bac_in[base + 9u]);
  let threshold = traitReproduction(reproGene) * BASE_THRESHOLD;

  let energy = bac_in[base + 2u];
  if (energy < threshold) { return; }

  // Reproduce: halve parent energy
  let halfEnergy = energy / 2.0;
  bac_out[base + 2u] = halfEnergy;

  // Allocate child slot
  let childSlot = atomicAdd(&counter[0], 1u);
  let childBase = childSlot * STRIDE;

  // Get parent id and next child id
  let parentId = u32(bac_in[base + 4u]);
  let childId  = uniforms.nextId + childSlot;

  // Write child fields
  bac_out[childBase + 0u] = bac_in[base + 0u];   // x
  bac_out[childBase + 1u] = bac_in[base + 1u];   // y
  bac_out[childBase + 2u] = halfEnergy;            // half energy
  bac_out[childBase + 3u] = 1.0;                  // alive
  bac_out[childBase + 4u] = f32(childId);         // id
  bac_out[childBase + 5u] = f32(parentId);        // parent_id

  // Mutate genome for child
  let rng = rngForBacterium(uniforms.seed, idx, uniforms.tick, STREAM_MUTATE);
  // +0.5 replicates Math.round() from genome.ts mutateGenome for bit-exact parity.
  let mutThreshold = u32(uniforms.mutationRate * 4294967295.0 + 0.5);

  for (var i: u32 = 0u; i < GENOME_SIZE; i++) {
    let geneSlot = base + 6u + i;
    let geneVal  = u32(bac_in[geneSlot]);
    let rngWord  = rng[i % 4u];
    var mutated  = geneVal;
    if (rngWord < mutThreshold) {
      mutated = geneVal ^ (rngWord * 0x9E3779B9u);
    }
    bac_out[childBase + 6u + i] = f32(mutated);
  }
}
