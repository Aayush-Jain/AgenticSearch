"use client";

import { forwardRef } from "react";

/**
 * Wordless hair-thin geometric progress indicator driven directly via DOM ref
 * (zero extra words on the landing page, zero React re-renders).
 */
export const ScrollProgressHUD = forwardRef<HTMLDivElement>(
  function ScrollProgressHUD(_, barRef) {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none fixed bottom-8 left-8 z-20 md:bottom-11 md:left-20 lg:left-28"
      >
        <div className="h-[1px] w-16 overflow-hidden bg-white/14">
          <div
            ref={barRef}
            className="h-full w-full origin-left scale-x-0 bg-white/80 will-change-transform"
          />
        </div>
      </div>
    );
  }
);
