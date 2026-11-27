"use client";

import { useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { ConvergenceCore } from "@/canvas/meshes/ConvergenceCore";
import { CorpusShardField } from "@/canvas/meshes/CorpusShardField";
import { usePointerRig } from "@/canvas/hooks/usePointerRig";
import { CAMERA_WAYPOINTS } from "@/data/narrative";
import { motionStore } from "@/motion/motionStore";
import { clamp, damp, lerp, smoothstep } from "@/lib/math";

const lookTarget = new THREE.Vector3();

/**
 * Top-level 3D composition positioned in the right-hand negative space
 * (Jitter asymmetric balance) and scrubbed deterministically by `motionStore`.
 */
export function NarrativeScene() {
  const sculptureGroupRef = useRef<THREE.Group>(null);
  const pointer = usePointerRig(3.0);
  const { size } = useThree();

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    const p = motionStore.reducedMotion ? 1 : motionStore.scrollProgress;

    const toOverflow = smoothstep(0.32, 0.56, p);
    const toSwarm = smoothstep(0.65, 0.92, p);

    // Interpolate camera across the 3 narrative waypoints
    const w1 = CAMERA_WAYPOINTS.snippets;
    const w2 = CAMERA_WAYPOINTS.overflow;
    const w3 = CAMERA_WAYPOINTS.swarm;

    const camX = lerp(
      lerp(w1.position[0], w2.position[0], toOverflow),
      w3.position[0],
      toSwarm
    );
    const camY = lerp(
      lerp(w1.position[1], w2.position[1], toOverflow),
      w3.position[1],
      toSwarm
    );
    const camZ = lerp(
      lerp(w1.position[2], w2.position[2], toOverflow),
      w3.position[2],
      toSwarm
    );

    const isWide = size.width >= 960;
    const lookXBase = isWide
      ? lerp(
          lerp(w1.lookAt[0], w2.lookAt[0], toOverflow),
          w3.lookAt[0],
          toSwarm
        )
      : 0;

    state.camera.position.x = damp(
      state.camera.position.x,
      camX + pointer.current.x * 0.24,
      4.2,
      dt
    );
    state.camera.position.y = damp(
      state.camera.position.y,
      camY + pointer.current.y * 0.18,
      4.2,
      dt
    );
    state.camera.position.z = damp(
      state.camera.position.z,
      isWide ? camZ : camZ + 1.15,
      4.2,
      dt
    );

    lookTarget.set(lookXBase, 0, 0);
    state.camera.lookAt(lookTarget);

    // Gentle orbital rotation & scroll-velocity tilt on the sculpture group
    if (sculptureGroupRef.current) {
      const targetGroupX = isWide ? 1.15 : 0.0;
      const targetGroupY = isWide ? 0.02 : -0.15;
      sculptureGroupRef.current.position.x = damp(
        sculptureGroupRef.current.position.x,
        targetGroupX,
        4.5,
        dt
      );
      sculptureGroupRef.current.position.y = damp(
        sculptureGroupRef.current.position.y,
        targetGroupY,
        4.5,
        dt
      );

      if (!motionStore.reducedMotion) {
        const targetRotY = p * Math.PI * 0.85 + pointer.current.x * 0.16;
        const velocityTilt = clamp(motionStore.scrollVelocity * 0.0002, -0.08, 0.08);
        sculptureGroupRef.current.rotation.y = damp(
          sculptureGroupRef.current.rotation.y,
          targetRotY,
          3.8,
          dt
        );
        sculptureGroupRef.current.rotation.z = damp(
          sculptureGroupRef.current.rotation.z,
          velocityTilt,
          5.0,
          dt
        );
      }
    }
  });

  return (
    <>
      <color attach="background" args={["#000000"]} />
      <group ref={sculptureGroupRef} position={[1.15, 0, 0]}>
        <ConvergenceCore />
        <CorpusShardField />
      </group>
    </>
  );
}
