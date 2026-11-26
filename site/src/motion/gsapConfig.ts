"use client";

import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

let isRegistered = false;

export function ensureGsapRegistered(): typeof gsap {
  if (!isRegistered && typeof window !== "undefined") {
    gsap.registerPlugin(ScrollTrigger);
    ScrollTrigger.config({
      ignoreMobileResize: true,
    });
    isRegistered = true;
  }
  return gsap;
}

export const MOTION_EASES = {
  maskReveal: "expo.out",
  scrubSmooth: "power2.inOut",
  subtleSettle: "power3.out",
} as const;

export { gsap, ScrollTrigger };
