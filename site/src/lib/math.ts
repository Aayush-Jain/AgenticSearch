/**
 * Pure math helpers for scroll mapping and frame-rate-independent damping
 * (Olivier Larose Techniques: Map Range, Lerp, Smoothstep).
 */

export function clamp(value: number, min = 0, max = 1): number {
  return Math.min(max, Math.max(min, value));
}

export function lerp(start: number, end: number, factor: number): number {
  return start + (end - start) * factor;
}

/**
 * Frame-rate-independent exponential damping for Three.js `useFrame` loops.
 */
export function damp(
  current: number,
  target: number,
  lambda: number,
  delta: number
): number {
  return lerp(current, target, 1 - Math.exp(-lambda * delta));
}

export function mapRange(
  value: number,
  inMin: number,
  inMax: number,
  outMin: number,
  outMax: number,
  clampOutput = true
): number {
  if (inMax === inMin) return outMin;
  const raw = ((value - inMin) / (inMax - inMin)) * (outMax - outMin) + outMin;
  if (!clampOutput) return raw;
  const lo = Math.min(outMin, outMax);
  const hi = Math.max(outMin, outMax);
  return clamp(raw, lo, hi);
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}
