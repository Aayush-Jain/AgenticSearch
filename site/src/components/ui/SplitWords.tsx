"use client";

import { forwardRef, useImperativeHandle, useMemo, useRef } from "react";

export interface SplitWordsHandle {
  container: HTMLParagraphElement | null;
  inners: HTMLSpanElement[];
}

interface SplitWordsProps {
  text: string;
  accentFromWordIndex?: number;
  accentTone?: "muted-warn" | "crisp-danger" | "luminous-swarm";
  className?: string;
}

/**
 * Splits a sentence into overflow-masked word spans (`translateY` baseline reveal +
 * per-word scroll illumination) while keeping `aria-hidden` on visual spans so
 * screen readers read the parent semantic narrative once cleanly.
 */
export const SplitWords = forwardRef<SplitWordsHandle, SplitWordsProps>(
  function SplitWords(
    { text, accentFromWordIndex = 999, accentTone, className = "" },
    ref
  ) {
    const containerRef = useRef<HTMLParagraphElement>(null);
    const innersRef = useRef<HTMLSpanElement[]>([]);

    const words = useMemo(() => text.trim().split(/\s+/), [text]);

    useImperativeHandle(ref, () => ({
      get container() {
        return containerRef.current;
      },
      get inners() {
        return innersRef.current;
      },
    }));

    return (
      <p
        ref={containerRef}
        aria-hidden="true"
        className={`select-none ${className}`}
      >
        {words.map((word, idx) => {
          const isAccented = idx >= accentFromWordIndex;
          const toneClass = isAccented
            ? accentTone === "luminous-swarm"
              ? "text-[#e6fff6]"
              : accentTone === "crisp-danger"
                ? "text-[#ffded4]"
                : "text-[#f2ebe4]"
            : "text-[#f5f5f7]";

          return (
            <span
              key={`${word}-${idx}`}
              className="inline-block overflow-hidden align-bottom pb-[0.09em] mr-[0.26em] last:mr-0"
            >
              <span
                ref={(el) => {
                  if (el) innersRef.current[idx] = el;
                }}
                className={`inline-block will-change-[transform,opacity] ${toneClass}`}
              >
                {word}
              </span>
            </span>
          );
        })}
      </p>
    );
  }
);
