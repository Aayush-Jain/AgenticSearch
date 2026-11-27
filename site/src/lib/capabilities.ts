/**
 * Centralized reduced-motion and device capability checks
 * shared across `motion/` and `canvas/`.
 */

export interface DeviceCapabilities {
  prefersReducedMotion: boolean;
  isCoarsePointer: boolean;
  isLowPowerDevice: boolean;
  maxDpr: number;
}

export function getDeviceCapabilities(): DeviceCapabilities {
  if (typeof window === "undefined") {
    return {
      prefersReducedMotion: false,
      isCoarsePointer: false,
      isLowPowerDevice: false,
      maxDpr: 1.75,
    };
  }

  const prefersReducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;
  const isCoarsePointer = window.matchMedia("(pointer: coarse)").matches;
  const cores = navigator.hardwareConcurrency ?? 8;
  const isLowPowerDevice = cores <= 4 || isCoarsePointer;
  const maxDpr = prefersReducedMotion
    ? 1.25
    : isLowPowerDevice
      ? 1.5
      : Math.min(window.devicePixelRatio || 1, 2);

  return {
    prefersReducedMotion,
    isCoarsePointer,
    isLowPowerDevice,
    maxDpr,
  };
}
