// points.wgsl — renders each bacterium as a colored point
// Vertex shader reads from bacteria buffer; color from dominant trait.

struct Uniforms {
  view_proj: mat4x4<f32>,
  point_size: f32,
  _pad: vec3<f32>,
}

@group(0) @binding(0) var<storage, read> bacteria: array<f32>;
@group(0) @binding(1) var<uniform>       uniforms: Uniforms;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0)       color: vec4<f32>,
  @builtin(point_size) size: f32,
}

const STRIDE: u32 = 22u;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  let base = vid * STRIDE;
  let alive = u32(bitcast<u32>(bacteria[base + 3u]));
  var out: VSOut;
  if (alive == 0u) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);  // clip away dead
    out.color = vec4<f32>(0.0);
    out.size = 0.0;
    return out;
  }
  let px = bacteria[base + 0u];
  let py = bacteria[base + 1u];
  // Map [0, SIM_WH] to NDC [-1, 1]
  let ndc_x = (px / 1024.0) * 2.0 - 1.0;
  let ndc_y = 1.0 - (py / 1024.0) * 2.0;
  out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);

  // Color by resistance gene: low=blue, high=red
  let resistanceGene = bacteria[base + 7u];  // GENE_RESISTANCE = 1, offset 6+1=7
  let r = f32(bitcast<u32>(resistanceGene)) / f32(0xFFFFFFFFu);
  out.color = vec4<f32>(r, 0.3, 1.0 - r, 0.8);
  out.size = uniforms.point_size;
  return out;
}

@fragment
fn fs_main(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
  return color;
}
