"use client";

import { useEffect, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { NarrativeScene } from "@/canvas/scenes/NarrativeScene";
import { getDeviceCapabilities } from "@/lib/capabilities";

/**
 * Persistent WebGL `<Canvas>` mounted once behind the DOM stage
 * so scrolling never tears down or recreates the WebGL context.
 */
export function SceneCanvas() {
  const [maxDpr, setMaxDpr] = useState(1.75);

  useEffect(() => {
    setMaxDpr(getDeviceCapabilities().maxDpr);
  }, []);

  return (
    <div
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden bg-black"
      aria-hidden="true"
    >
      <Canvas
        dpr={[1, maxDpr]}
        camera={{ position: [0.15, 0.1, 6.2], fov: 38, near: 0.1, far: 40 }}
        gl={{
          antialias: true,
          alpha: false,
          powerPreference: "high-performance",
        }}
      >
        <NarrativeScene />
      </Canvas>
    </div>
  );
}
