const DEC_RE = /^-?\d+$/
const HEX_RE = /^0[xX][0-9a-fA-F]+$/

export function parseSeed(s: string): number | null {
  const t = s.trim()
  if (!t) return null
  if (HEX_RE.test(t)) return Math.min(parseInt(t, 16), 0xFFFFFFFF)
  if (DEC_RE.test(t)) {
    const n = parseInt(t, 10)
    return Math.max(0, Math.min(0xFFFFFFFF, n))
  }
  return null
}

export function formatSeed(n: number): string {
  return String(n)
}
