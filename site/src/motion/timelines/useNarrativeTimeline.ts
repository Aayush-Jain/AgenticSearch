"use client";

import { useEffect, type RefObject } from "react";
import {
  ensureGsapRegistered,
  gsap,
  MOTION_EASES,
  ScrollTrigger,
} from "@/motion/gsapConfig";
import { motionStore } from "@/motion/motionStore";
import { clamp, mapRange, smoothstep } from "@/lib/math";
import type { SplitWordsHandle } from "@/components/ui/SplitWords";

interface NarrativeTimelineRefs {
  trackRef: RefObject<HTMLElement | null>;
  beatRefs: RefObject<(SplitWordsHandle | null)[]>;
  progressBarRef: RefObject<HTMLDivElement | null>;
}

/**
 * Coordinates initial Jitter-style masked baseline entrance and Apple PROLED-style
 * scroll-scrubbed per-word illumination across the three sentences without React re-renders.
 */
export function useNarrativeTimeline({
  trackRef,
  beatRefs,
  progressBarRef,
}: NarrativeTimelineRefs) {
  useEffect(() => {
    ensureGsapRegistered();

    const mm = gsap.matchMedia();

    mm.add(
      {
        canAnimate: "(prefers-reduced-motion: no-preference)",
        reduceMotion: "(prefers-reduced-motion: reduce)",
      },
      (context) => {
        const { reduceMotion } = context.conditions as {
          canAnimate: boolean;
          reduceMotion: boolean;
        };

        const handles = beatRefs.current ?? [];

        if (reduceMotion) {
          motionStore.reducedMotion = true;
          motionStore.scrollProgress = 1;
          handles.forEach((h) => {
            if (!h?.container) return;
            gsap.set(h.container, { clearProps: "all" });
            h.inners.forEach((span) => {
              if (span) gsap.set(span, { clearProps: "all" });
            });
          });
          return;
        }

        motionStore.reducedMotion = false;

        const b0 = handles[0];
        const b1 = handles[1];
        const b2 = handles[2];
        if (!trackRef.current || !b0?.container || !b1?.container || !b2?.container) {
          return;
        }

        // Initial states: Beat 1 & Beat 2 hidden; Beat 0 plays masked baseline entrance
        gsap.set([b1.container, b2.container], { autoAlpha: 0 });
        gsap.set(b0.container, { autoAlpha: 1, y: 0 });

        // Jitter-style baseline mask reveal on initial viewport mount for Sentence 1
        gsap.fromTo(
          b0.inners,
          { yPercent: 115 },
          {
            yPercent: 0,
            duration: 1.05,
            stagger: 0.022,
            ease: MOTION_EASES.maskReveal,
          }
        );

        const applyScrollProgress = (p: number) => {
          motionStore.scrollProgress = p;

          if (progressBarRef.current) {
            progressBarRef.current.style.transform = `scaleX(${clamp(p, 0.04, 1).toFixed(4)})`;
          }

          // --- BEAT 0: [0.00 -> 0.36] ---
          // First 8 words start crisp; words 8..end illuminate progressively across [0.01 -> 0.24]
          const b0Exit = smoothstep(0.28, 0.36, p);
          b0.container!.style.opacity = String((1 - b0Exit).toFixed(3));
          b0.container!.style.visibility = b0Exit >= 0.995 ? "hidden" : "visible";
          b0.container!.style.transform = `translate3d(0, ${(-30 * b0Exit).toFixed(2)}px, 0)`;

          const b0Words = b0.inners;
          const tailCount0 = Math.max(1, b0Words.length - 8);
          for (let i = 0; i < b0Words.length; i++) {
            const span = b0Words[i];
            if (!span) continue;
            if (i < 8) {
              span.style.opacity = "1";
            } else {
              const wStart = 0.01 + ((i - 8) / tailCount0) * 0.17;
              const wAlpha = mapRange(p, wStart, wStart + 0.065, 0.22, 1.0);
              span.style.opacity = wAlpha.toFixed(3);
            }
          }

          // --- BEAT 1: [0.34 -> 0.68] ("One context window runs out of room.") ---
          const b1Enter = smoothstep(0.34, 0.42, p);
          const b1Exit = smoothstep(0.6, 0.68, p);
          const b1Alpha = b1Enter * (1 - b1Exit);
          b1.container!.style.opacity = b1Alpha.toFixed(3);
          b1.container!.style.visibility = b1Alpha <= 0.005 ? "hidden" : "visible";
          const b1Y = (1 - b1Enter) * 24 - b1Exit * 28;
          b1.container!.style.transform = `translate3d(0, ${b1Y.toFixed(2)}px, 0)`;

          const b1Words = b1.inners;
          for (let i = 0; i < b1Words.length; i++) {
            const span = b1Words[i];
            if (!span) continue;
            const maskT = mapRange(p, 0.34 + i * 0.01, 0.42 + i * 0.01, 105, 0);
            const litT = mapRange(p, 0.37 + i * 0.022, 0.45 + i * 0.022, 0.24, 1.0);
            span.style.transform = `translate3d(0, ${maskT.toFixed(1)}%, 0)`;
            span.style.opacity = litT.toFixed(3);
          }

          // --- BEAT 2: [0.66 -> 1.00] ("Our swarm cross-checks every source before you decide.") ---
          const b2Enter = smoothstep(0.66, 0.75, p);
          b2.container!.style.opacity = b2Enter.toFixed(3);
          b2.container!.style.visibility = b2Enter <= 0.005 ? "hidden" : "visible";
          const b2Y = (1 - b2Enter) * 24;
          b2.container!.style.transform = `translate3d(0, ${b2Y.toFixed(2)}px, 0)`;

          const b2Words = b2.inners;
          for (let i = 0; i < b2Words.length; i++) {
            const span = b2Words[i];
            if (!span) continue;
            const maskT = mapRange(p, 0.66 + i * 0.011, 0.75 + i * 0.011, 105, 0);
            const litT = mapRange(p, 0.7 + i * 0.02, 0.79 + i * 0.02, 0.24, 1.0);
            span.style.transform = `translate3d(0, ${maskT.toFixed(1)}%, 0)`;
            span.style.opacity = litT.toFixed(3);
          }
        };

        applyScrollProgress(0);

        const trigger = ScrollTrigger.create({
          trigger: trackRef.current,
          start: "top top",
          end: "bottom bottom",
          scrub: true,
          onUpdate: (self) => {
            applyScrollProgress(self.progress);
          },
        });

        return () => {
          trigger.kill();
        };
      }
    );

    return () => {
      mm.revert();
    };
  }, [trackRef, beatRefs, progressBarRef]);
}
