/**
 * Non-reactive mutable motion state shared between GSAP/Lenis (`src/motion/`)
 * and Three.js `useFrame` loops (`src/canvas/`).
 *
 * Architectural Rule: NEVER store per-frame scroll, velocity, or pointer values
 * in React state. Mutate fields here directly and read them inside `useFrame`.
 */

export interface MutableMotionState {
  /** Normalized global scroll progress [0, 1] */
  scrollProgress: number;
  /** Smoothed scroll velocity from Lenis */
  scrollVelocity: number;
  /** Normalized pointer coordinates [-1, 1] */
  pointerX: number;
  pointerY: number;
  /** Centralized reduced-motion flag */
  reducedMotion: boolean;
}

export const motionStore: MutableMotionState = {
  scrollProgress: 0,
  scrollVelocity: 0,
  pointerX: 0,
  pointerY: 0,
  reducedMotion: false,
};
