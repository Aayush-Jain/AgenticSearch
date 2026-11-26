"use client";

import { useEffect, type ReactNode } from "react";
import Lenis from "lenis";
import { ensureGsapRegistered, gsap, ScrollTrigger } from "@/motion/gsapConfig";
import { motionStore } from "@/motion/motionStore";
import { getDeviceCapabilities } from "@/lib/capabilities";

interface SmoothScrollProviderProps {
  children: ReactNode;
}

/**
 * Initializes Lenis smooth scrolling and binds it to GSAP's ticker
 * so DOM ScrollTriggers and R3F `useFrame` stay locked to one clock.
 */
export function SmoothScrollProvider({ children }: SmoothScrollProviderProps) {
  useEffect(() => {
    ensureGsapRegistered();
    const caps = getDeviceCapabilities();
    motionStore.reducedMotion = caps.prefersReducedMotion;

    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onMotionPrefChange = (e: MediaQueryListEvent) => {
      motionStore.reducedMotion = e.matches;
      if (e.matches) {
        motionStore.scrollVelocity = 0;
      }
      ScrollTrigger.refresh();
    };
    mediaQuery.addEventListener("change", onMotionPrefChange);

    if (caps.prefersReducedMotion) {
      return () => {
        mediaQuery.removeEventListener("change", onMotionPrefChange);
      };
    }

    const lenis = new Lenis({
      lerp: 0.085,
      smoothWheel: true,
      wheelMultiplier: 0.95,
      touchMultiplier: 1.2,
    });

    const onLenisScroll = (e: { velocity: number }) => {
      motionStore.scrollVelocity = e.velocity;
      ScrollTrigger.update();
    };

    lenis.on("scroll", onLenisScroll);

    const updateLenis = (timeSeconds: number) => {
      lenis.raf(timeSeconds * 1000);
    };

    gsap.ticker.add(updateLenis);
    gsap.ticker.lagSmoothing(0);

    return () => {
      mediaQuery.removeEventListener("change", onMotionPrefChange);
      gsap.ticker.remove(updateLenis);
      lenis.off("scroll", onLenisScroll);
      lenis.destroy();
    };
  }, []);

  return <>{children}</>;
}
