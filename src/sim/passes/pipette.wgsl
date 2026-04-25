// pipette.wgsl — deposit food in a circular brush region.
// Each thread handles one cell in the bounding box; skips if outside circle.

const GRID_W:    u32 = 1024u;
const GRID_H:    u32 = 1024u;
const FOOD_MAX:  u32 = 100000u;  // FOOD_INITIAL_PER_CELL

struct Uniforms {
  cx:         f32,
  cy:         f32,
  radius:     f32,
  amount_raw: u32,
}

@group(0) @binding(0) var<storage, read_write> food:     array<atomic<u32>>;
@group(0) @binding(1) var<uniform>             uniforms: Uniforms;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r_int = u32(ceil(uniforms.radius));
  let cx_i  = i32(uniforms.cx);
  let cy_i  = i32(uniforms.cy);
  let x_min = u32(max(0, cx_i - i32(r_int)));
  let y_min = u32(max(0, cy_i - i32(r_int)));

  let ix = x_min + gid.x;
  let iy = y_min + gid.y;
  if (ix >= GRID_W || iy >= GRID_H) { return; }

  let dx = f32(i32(ix)) - uniforms.cx;
  let dy = f32(i32(iy)) - uniforms.cy;
  if (dx*dx + dy*dy > uniforms.radius * uniforms.radius) { return; }

  let idx = iy * GRID_W + ix;
  atomicAdd(&food[idx], uniforms.amount_raw);
  atomicMin(&food[idx], FOOD_MAX);
}
