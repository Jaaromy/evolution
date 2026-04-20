// food-diffuse.wgsl — 5-point stencil diffusion for the 1024×1024 food grid.
// Cells outside the circular dish boundary are zeroed.
// Neumann BC at both grid edges and dish boundary — no food leaks out.
// IMPORTANT: DISH_CENTER and DISH_RADIUS must match constants.ts values.

const GRID_W:   u32 = 1024u;
const GRID_H:   u32 = 1024u;
const DISH_CX:  i32 = 512;
const DISH_CY:  i32 = 512;
const DISH_R2:  i32 = 512 * 512;

struct Uniforms {
  alpha_scaled: u32,  // round(alpha * 1024)
}

@group(0) @binding(0) var<storage, read>       food_in:  array<u32>;
@group(0) @binding(1) var<storage, read_write> food_out: array<u32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= GRID_W * GRID_H) { return; }

  let x = i32(idx % GRID_W);
  let y = i32(idx / GRID_W);

  let dx = x - DISH_CX;
  let dy = y - DISH_CY;
  if (dx*dx + dy*dy > DISH_R2) {
    food_out[idx] = 0u;
    return;
  }

  let center = food_in[idx];

  // Neumann BC: use center for any neighbor outside grid or outside dish
  let n_in_dish = (y > 0)                 && (dx*dx + (dy-1)*(dy-1) <= DISH_R2);
  let s_in_dish = (y < i32(GRID_H) - 1)  && (dx*dx + (dy+1)*(dy+1) <= DISH_R2);
  let e_in_dish = (x < i32(GRID_W) - 1)  && ((dx+1)*(dx+1) + dy*dy <= DISH_R2);
  let w_in_dish = (x > 0)                 && ((dx-1)*(dx-1) + dy*dy <= DISH_R2);

  let n = select(center, food_in[u32(y-1)*GRID_W + u32(x)], n_in_dish);
  let s = select(center, food_in[u32(y+1)*GRID_W + u32(x)], s_in_dish);
  let e = select(center, food_in[u32(y)*GRID_W + u32(x+1)], e_in_dish);
  let w = select(center, food_in[u32(y)*GRID_W + u32(x-1)], w_in_dish);

  let neighbor_sum = n + s + e + w;
  let center4      = center * 4u;

  if (neighbor_sum >= center4) {
    let gain = (neighbor_sum - center4) * uniforms.alpha_scaled / 1024u;
    food_out[idx] = center + gain;
  } else {
    let loss = (center4 - neighbor_sum) * uniforms.alpha_scaled / 1024u;
    food_out[idx] = select(0u, center - loss, center >= loss);
  }
}
