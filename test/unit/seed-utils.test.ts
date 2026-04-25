import { describe, it, expect } from 'vitest'
import { parseSeed, formatSeed } from '../../src/ui/seed-utils'

describe('parseSeed', () => {
  it('parses decimal integer', () => {
    expect(parseSeed('42')).toBe(42)
  })

  it('parses hex with 0x prefix', () => {
    expect(parseSeed('0xDEADBEEF')).toBe(0xDEADBEEF)
  })

  it('parses hex lowercase', () => {
    expect(parseSeed('0xdeadbeef')).toBe(0xDEADBEEF)
  })

  it('returns null for empty string', () => {
    expect(parseSeed('')).toBeNull()
  })

  it('returns null for non-numeric string', () => {
    expect(parseSeed('hello')).toBeNull()
  })

  it('clamps negative to 0', () => {
    expect(parseSeed('-1')).toBe(0)
  })

  it('clamps overflow to 0xFFFFFFFF', () => {
    expect(parseSeed('9999999999')).toBe(0xFFFFFFFF)
  })

  it('returns null for NaN input', () => {
    expect(parseSeed('1.5abc')).toBeNull()
  })

  it('parses zero', () => {
    expect(parseSeed('0')).toBe(0)
  })

  it('parses max u32', () => {
    expect(parseSeed('4294967295')).toBe(4294967295)
  })
})

describe('formatSeed', () => {
  it('formats as decimal string', () => {
    expect(formatSeed(42)).toBe('42')
  })

  it('formats zero', () => {
    expect(formatSeed(0)).toBe('0')
  })

  it('formats max u32', () => {
    expect(formatSeed(4294967295)).toBe('4294967295')
  })
})
