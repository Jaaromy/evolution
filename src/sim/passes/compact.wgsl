// compact.wgsl — filter dead bacteria via single-workgroup exclusive prefix scan
// Scans alive flags across all bacteria, then scatters live bacteria into output.
// This is a single-workgroup implementation suitable for up to workgroup_size bacteria.
// For production use with MAX_BACTERIA = 1M, a multi-pass prefix sum is required.
//
// Algorithm:
//   1. Each thread reads alive[i] (0 or 1).
//   2. Exclusive prefix scan gives output index for each live bacterium.
//   3. Live bacteria are scattered to compacted output.
//   4. Output count written to counter[0].

const STRIDE: u32 = 22u;

struct Uniforms {
  seed:  u32,
  tick:  u32,
  count: u32,
  _pad:  u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;
@group(0) @binding(3) var<storage, read_write> out_count: array<u32>;

// Shared memory for prefix scan — sized to workgroup
const WG_SIZE: u32 = 256u;
var<workgroup> scan: array<u32, 256>;
var<workgroup> alive_flag: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id)  lid: vec3<u32>,
) {
  let local_idx = lid.x;
  let count = uniforms.count;

  // Load alive flag (0 or 1)
  var flag: u32 = 0u;
  if (local_idx < count) {
    let base = local_idx * STRIDE;
    flag = u32(bac_in[base + 3u]);  // alive field — stored as 0.0 or 1.0
  }
  alive_flag[local_idx] = flag;
  scan[local_idx] = flag;
  workgroupBarrier();

  // Exclusive prefix scan (Hillis–Steele up-sweep)
  for (var offset: u32 = 1u; offset < WG_SIZE; offset = offset << 1u) {
    var val: u32 = scan[local_idx];
    if (local_idx >= offset) {
      val = val + scan[local_idx - offset];
    }
    workgroupBarrier();
    scan[local_idx] = val;
    workgroupBarrier();
  }

  // Convert inclusive scan → exclusive scan
  var excl: u32 = 0u;
  if (local_idx > 0u) {
    excl = scan[local_idx - 1u];
  }
  workgroupBarrier();

  // Total alive count written by thread 0
  if (local_idx == 0u) {
    if (count == 0u) {
      out_count[0] = 0u;
    } else {
      out_count[0] = scan[min(count, WG_SIZE) - 1u];
    }
  }

  // Scatter live bacteria
  if (local_idx < count && alive_flag[local_idx] == 1u) {
    let src = local_idx * STRIDE;
    let dst = excl * STRIDE;
    for (var i: u32 = 0u; i < STRIDE; i++) {
      bac_out[dst + i] = bac_in[src + i];
    }
  }
}
