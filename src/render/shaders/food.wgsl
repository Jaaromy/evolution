// food.wgsl — fullscreen food-density background
// Normalization divisor 100_000 = FOOD_INITIAL_PER_CELL (100 * FOOD_SCALE in constants.ts).
// If FOOD_INITIAL_PER_CELL changes, update this shader.

@group(0) @binding(0) var<storage, read> food: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0)       ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VSOut {
  const pts = array<vec2<f32>, 6>(
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0),
    vec2(-1.0,  1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
  );
  var out: VSOut;
  out.pos = vec4<f32>(pts[vi].x, pts[vi].y, 0.0, 1.0);
  out.ndc = pts[vi];
  return out;
}

@fragment
fn fs_main(@location(0) ndc: vec2<f32>) -> @location(0) vec4<f32> {
  let sim_x = (ndc.x + 1.0) / 2.0 * 1024.0;
  let sim_y = (1.0 - ndc.y) / 2.0 * 1024.0;
  if (distance(vec2<f32>(sim_x, sim_y), vec2<f32>(512.0, 512.0)) > 512.0) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let ix = min(u32(sim_x), 1023u);
  let iy = min(u32(sim_y), 1023u);
  let food_val = food[iy * 1024u + ix];
  let level = f32(food_val) / 100000.0;
  return vec4<f32>(mix(vec3<f32>(0.0), vec3<f32>(0.3, 0.9, 0.1), level), 1.0);
}
