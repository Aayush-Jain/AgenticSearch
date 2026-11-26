"use client";

import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import coreVert from "@/canvas/shaders/core.vert";
import coreFrag from "@/canvas/shaders/core.frag";
import { motionStore } from "@/motion/motionStore";
import { damp, smoothstep } from "@/lib/math";

export function ConvergenceCore() {
  const meshRef = useRef<THREE.Mesh>(null);
  const materialRef = useRef<THREE.ShaderMaterial>(null);

  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uGuess: { value: 1 },
      uStrain: { value: 0 },
      uConverge: { value: 0 },
    }),
    []
  );

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const p = motionStore.reducedMotion ? 1 : motionStore.scrollProgress;

    const targetStrain =
      smoothstep(0.32, 0.48, p) * (1 - smoothstep(0.62, 0.75, p));
    const targetConverge = smoothstep(0.65, 0.88, p);
    const targetGuess = 1 - smoothstep(0.28, 0.44, p);

    if (materialRef.current) {
      if (!motionStore.reducedMotion) {
        materialRef.current.uniforms.uTime.value += dt;
      }
      materialRef.current.uniforms.uGuess.value = damp(
        materialRef.current.uniforms.uGuess.value,
        targetGuess,
        5.5,
        dt
      );
      materialRef.current.uniforms.uStrain.value = damp(
        materialRef.current.uniforms.uStrain.value,
        targetStrain,
        5.5,
        dt
      );
      materialRef.current.uniforms.uConverge.value = damp(
        materialRef.current.uniforms.uConverge.value,
        targetConverge,
        5.0,
        dt
      );
    }

    if (meshRef.current && !motionStore.reducedMotion) {
      meshRef.current.rotation.y += dt * 0.14;
      meshRef.current.rotation.x = Math.sin(p * Math.PI) * 0.18;
    }
  });

  return (
    <mesh ref={meshRef}>
      <icosahedronGeometry args={[0.88, 32]} />
      <shaderMaterial
        ref={materialRef}
        vertexShader={coreVert}
        fragmentShader={coreFrag}
        uniforms={uniforms}
        transparent
        depthWrite={false}
      />
    </mesh>
  );
}
