import { SIM_WIDTH, SIM_HEIGHT, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS } from '../constants'

const W = SIM_WIDTH
const H = SIM_HEIGHT
const DISH_R2 = DISH_RADIUS * DISH_RADIUS

// Returns true if cell (x,y) is inside the circular dish boundary
function inDish(x: number, y: number): boolean {
  const dx = x - DISH_CENTER_X
  const dy = y - DISH_CENTER_Y
  return dx * dx + dy * dy <= DISH_R2
}

// 5-point stencil diffusion with Neumann BC at both grid edges and dish boundary.
// Outside-dish cells are zeroed. Inside-dish cells use center value for any
// neighbor that is outside the dish (reflecting boundary, no food leakage).
export function foodDiffusePass(food: Uint32Array, alpha: number): Uint32Array {
  const out = new Uint32Array(W * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x
      if (!inDish(x, y)) {
        out[i] = 0
        continue
      }
      const center = food[i]
      const n = (y > 0     && inDish(x, y - 1)) ? food[(y-1)*W + x] : center
      const s = (y < H - 1 && inDish(x, y + 1)) ? food[(y+1)*W + x] : center
      const e = (x < W - 1 && inDish(x + 1, y)) ? food[y*W + x + 1] : center
      const w = (x > 0     && inDish(x - 1, y)) ? food[y*W + x - 1] : center
      const diff = Math.round(alpha * (n + s + e + w - 4 * center))
      out[i] = Math.max(0, center + diff)
    }
  }
  return out
}
