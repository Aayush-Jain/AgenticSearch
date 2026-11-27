"use client";

import { useEffect, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { motionStore } from "@/motion/motionStore";
import { damp } from "@/lib/math";

export interface SmoothedPointer {
  x: number;
  y: number;
}

/**
 * Tracks normalized pointer coordinates in `motionStore` without React state
 * and returns a frame-rate-independent damped vector inside R3F `useFrame`.
 */
export function usePointerRig(smoothingLambda = 3.2) {
  const smoothed = useRef<SmoothedPointer>({ x: 0, y: 0 });

  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      if (motionStore.reducedMotion) return;
      motionStore.pointerX = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      motionStore.pointerY = -(e.clientY / Math.max(1, window.innerHeight)) * 2 + 1;
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    return () => {
      window.removeEventListener("pointermove", onPointerMove);
    };
  }, []);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const targetX = motionStore.reducedMotion ? 0 : motionStore.pointerX;
    const targetY = motionStore.reducedMotion ? 0 : motionStore.pointerY;
    smoothed.current.x = damp(smoothed.current.x, targetX, smoothingLambda, dt);
    smoothed.current.y = damp(smoothed.current.y, targetY, smoothingLambda, dt);
  });

  return smoothed;
}
