// Philox 4×32-10 counter-based PRNG
// Reference: Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3" SC'11
// Constants from Random123 library (DEShaw Research)

const PHILOX_M0 = 0xD2511F53
const PHILOX_M1 = 0xCD9E8D57
const PHILOX_W0 = 0x9E3779B9
const PHILOX_W1 = 0xBB67AE85

type U32x4 = [number, number, number, number]
type U32x2 = [number, number]

function mulhilo32(a: number, b: number): [number, number] {
  const r = BigInt(a >>> 0) * BigInt(b >>> 0)
  return [Number(r >> 32n) >>> 0, Number(r & 0xFFFFFFFFn) >>> 0]
}

function philox4x32round(ctr: U32x4, key: U32x2): U32x4 {
  const [hi0, lo0] = mulhilo32(PHILOX_M0, ctr[0])
  const [hi1, lo1] = mulhilo32(PHILOX_M1, ctr[2])
  return [
    (hi1 ^ ctr[1] ^ key[0]) >>> 0,
    lo1 >>> 0,
    (hi0 ^ ctr[3] ^ key[1]) >>> 0,
    lo0 >>> 0,
  ]
}

function bumpKey(key: U32x2): U32x2 {
  return [(key[0] + PHILOX_W0) >>> 0, (key[1] + PHILOX_W1) >>> 0]
}

export function philox4x32(ctr: U32x4, key: U32x2): U32x4 {
  let c: U32x4 = [...ctr] as U32x4
  let k: U32x2 = [...key] as U32x2
  for (let r = 0; r < 10; r++) {
    k = bumpKey(k)
    c = philox4x32round(c, k)
  }
  return c
}

export function rngForBacterium(
  seed: number,
  bacteriumId: number,
  tick: number,
  stream: number,
): U32x4 {
  const ctr: U32x4 = [bacteriumId >>> 0, tick >>> 0, stream >>> 0, 0]
  const key: U32x2 = [seed >>> 0, 0]
  return philox4x32(ctr, key)
}

// WGSL source — same algorithm, for inclusion in GPU shaders
// NOTE: mulhi32 emulation avoids u64 (not in WebGPU spec)
export const PHILOX_WGSL = /* wgsl */`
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
`
