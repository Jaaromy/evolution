// Compact pass — no Philox or genome traits needed
const STRIDE: u32 = 22u;

struct Uniforms { seed: u32, tick: u32, count: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;
@group(0) @binding(3) var<storage, read_write> out_count:    atomic<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base  = i * STRIDE;
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }
  let slot     = atomicAdd(&out_count, 1u);
  let out_base = slot * STRIDE;
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[out_base + j] = bacteria_in[base + j];
  }
}
