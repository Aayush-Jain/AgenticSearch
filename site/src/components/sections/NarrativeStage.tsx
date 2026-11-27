"use client";

import { useRef } from "react";
import { FULL_NARRATIVE_TEXT, NARRATIVE_BEATS } from "@/data/narrative";
import { SplitWords, type SplitWordsHandle } from "@/components/ui/SplitWords";
import { ScrollProgressHUD } from "@/components/ui/ScrollProgressHUD";
import { useNarrativeTimeline } from "@/motion/timelines/useNarrativeTimeline";

/**
 * Minimalist sticky narrative stage (Olivier Larose Sticky + SplitText + MapRange,
 * Jitter ~60% negative space, Apple PROLED progressive illumination).
 * Renders ONLY the three-sentence landing narrative.
 */
export function NarrativeStage() {
  const trackRef = useRef<HTMLElement>(null);
  const beatRefs = useRef<(SplitWordsHandle | null)[]>([]);
  const progressBarRef = useRef<HTMLDivElement>(null);

  useNarrativeTimeline({
    trackRef,
    beatRefs,
    progressBarRef,
  });

  return (
    <>
      <section
        ref={trackRef}
        className="relative z-10 h-[420vh] motion-reduce:h-auto"
      >
        {/* Single accessible semantic copy for screen readers and crawlers */}
        <h1 className="sr-only">{FULL_NARRATIVE_TEXT}</h1>

        {/* Sticky viewport stage */}
        <div className="sticky top-0 flex min-h-dvh w-full items-center px-8 py-16 md:px-20 lg:px-28 motion-reduce:static">
          {/* Left-weighted editorial column leaving ~58% open negative space for the 3D scene */}
          <div className="relative w-full max-w-[43rem] motion-reduce:flex motion-reduce:flex-col motion-reduce:gap-10">
            {NARRATIVE_BEATS.map((beat, index) => (
              <div
                key={beat.id}
                className={
                  index === 0
                    ? "relative motion-reduce:static"
                    : "pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 motion-reduce:pointer-events-auto motion-reduce:static motion-reduce:translate-y-0"
                }
              >
                <SplitWords
                  ref={(handle) => {
                    beatRefs.current[index] = handle;
                  }}
                  text={beat.text}
                  accentFromWordIndex={beat.accentFromWordIndex}
                  accentTone={beat.accentTone}
                  className={
                    index === 0
                      ? "text-[clamp(1.65rem,3.15vw,2.75rem)] font-medium leading-[1.22] tracking-[-0.028em]"
                      : "text-[clamp(2.05rem,4.1vw,3.65rem)] font-medium leading-[1.14] tracking-[-0.034em]"
                  }
                />
              </div>
            ))}
          </div>
        </div>
      </section>

      <ScrollProgressHUD ref={progressBarRef} />
    </>
  );
}
