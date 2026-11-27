"use client";

import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import shardVert from "@/canvas/shaders/shard.vert";
import shardFrag from "@/canvas/shaders/shard.frag";
import { motionStore } from "@/motion/motionStore";
import { damp, lerp, smoothstep } from "@/lib/math";

const SHARD_COUNT = 140;
const SNIPPET_COUNT = 5;
const reusableDummy = new THREE.Object3D();
const tempTarget = new THREE.Vector3();
const upAxis = new THREE.Vector3(0, 1, 0);

function seededRandom(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

interface ShardPreset {
  /** Act I: 5 plausible foreground snippets vs 135 deep scattered sources */
  act1Pos: THREE.Vector3;
  /** Act II: compressed bottleneck cluster jamming against single window */
  act2Pos: THREE.Vector3;
  /** Act III: coherent Fibonacci geodesic swarm sphere cross-checking every source */
  act3Pos: THREE.Vector3;
  phase: number;
  isTopFive: boolean;
}

export function CorpusShardField() {
  const instancedRef = useRef<THREE.InstancedMesh>(null);
  const linesGeomRef = useRef<THREE.BufferGeometry>(null);
  const linesMatRef = useRef<THREE.LineBasicMaterial>(null);

  const {
    presets,
    currentPositions,
    brightnessArray,
    toneArray,
    linkPairs,
    linePositions,
    shardUniforms,
  } = useMemo(() => {
    const list: ShardPreset[] = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    for (let i = 0; i < SHARD_COUNT; i++) {
      const isTopFive = i < SNIPPET_COUNT;
      const r1 = seededRandom(i + 1);
      const r2 = seededRandom(i + 101);
      const r3 = seededRandom(i + 301);

      // Act I position: 5 prominent foreground snippets; 135 unreached deep-field clauses
      let act1Pos: THREE.Vector3;
      if (isTopFive) {
        const angle = (i / SNIPPET_COUNT) * Math.PI * 2 + 0.35;
        const radius = 0.72 + (i % 2) * 0.24;
        act1Pos = new THREE.Vector3(
          Math.cos(angle) * radius - 0.15,
          Math.sin(angle) * radius * 0.82,
          0.95 + (r1 - 0.5) * 0.35
        );
      } else {
        const spreadTheta = r1 * Math.PI * 2;
        const spreadPhi = Math.acos(2 * r2 - 1);
        const spreadR = 1.85 + r3 * 1.95;
        act1Pos = new THREE.Vector3(
          Math.sin(spreadPhi) * Math.cos(spreadTheta) * spreadR,
          Math.sin(spreadPhi) * Math.sin(spreadTheta) * spreadR * 0.78,
          Math.cos(spreadPhi) * spreadR - 0.85
        );
      }

      // Act II position: jammed against a tight rectangular/spherical context limit wall
      const jamTheta = r1 * Math.PI * 2;
      const jamPhi = Math.acos(2 * r2 - 1);
      const isOverflowed = i > 36;
      const jamR = isOverflowed ? 0.92 + r3 * 0.55 : 0.62 + r3 * 0.22;
      const act2Pos = new THREE.Vector3(
        Math.sin(jamPhi) * Math.cos(jamTheta) * jamR * 0.88,
        Math.sin(jamPhi) * Math.sin(jamTheta) * jamR * 0.72,
        Math.cos(jamPhi) * jamR * 0.88
      );

      // Act III position: serene Fibonacci sphere — every source accounted for & cross-checked
      const y = 1 - (i / (SHARD_COUNT - 1)) * 2;
      const radiusAtY = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i;
      const sphereR = 1.92;
      const act3Pos = new THREE.Vector3(
        Math.cos(theta) * radiusAtY * sphereR,
        y * sphereR,
        Math.sin(theta) * radiusAtY * sphereR
      );

      list.push({
        act1Pos,
        act2Pos,
        act3Pos,
        phase: r1 * Math.PI * 2,
        isTopFive,
      });
    }

    // Build deterministic neighbor cross-check links for Act III
    const pairs: [number, number][] = [];
    for (let i = 0; i < SHARD_COUNT; i++) {
      let bestJ = (i + 1) % SHARD_COUNT;
      let secondJ = (i + 7) % SHARD_COUNT;
      let bestDist = Infinity;
      let secondDist = Infinity;

      for (let j = i + 1; j < SHARD_COUNT; j++) {
        const d = list[i].act3Pos.distanceToSquared(list[j].act3Pos);
        if (d < bestDist) {
          secondDist = bestDist;
          secondJ = bestJ;
          bestDist = d;
          bestJ = j;
        } else if (d < secondDist) {
          secondDist = d;
          secondJ = j;
        }
      }
      pairs.push([i, bestJ]);
      if (i % 2 === 0) {
        pairs.push([i, secondJ]);
      }
    }

    const posArr = new Float32Array(SHARD_COUNT * 3);
    const brightArr = new Float32Array(SHARD_COUNT);
    const tArr = new Float32Array(SHARD_COUNT);
    for (let i = 0; i < SHARD_COUNT; i++) {
      posArr[i * 3] = list[i].act1Pos.x;
      posArr[i * 3 + 1] = list[i].act1Pos.y;
      posArr[i * 3 + 2] = list[i].act1Pos.z;
      brightArr[i] = list[i].isTopFive ? 0.95 : 0.12;
      tArr[i] = list[i].isTopFive ? 0.35 : 0.0;
    }

    const linePos = new Float32Array(pairs.length * 6);

    return {
      presets: list,
      currentPositions: posArr,
      brightnessArray: brightArr,
      toneArray: tArr,
      linkPairs: pairs,
      linePositions: linePos,
      shardUniforms: { uTime: { value: 0 } },
    };
  }, []);

  useFrame((state, delta) => {
    const mesh = instancedRef.current;
    if (!mesh) return;

    const dt = Math.min(delta, 0.05);
    const elapsed = motionStore.reducedMotion ? 0 : state.clock.elapsedTime;
    const p = motionStore.reducedMotion ? 1 : motionStore.scrollProgress;

    const toOverflow = smoothstep(0.31, 0.54, p);
    const toSwarm = smoothstep(0.64, 0.9, p);
    const missedReveal = smoothstep(0.04, 0.26, p);

    shardUniforms.uTime.value = elapsed;

    const geom = mesh.geometry;
    const brightAttr = geom.getAttribute(
      "aBrightness"
    ) as THREE.InstancedBufferAttribute;
    const toneAttr = geom.getAttribute(
      "aTone"
    ) as THREE.InstancedBufferAttribute;

    for (let i = 0; i < SHARD_COUNT; i++) {
      const item = presets[i];

      // Interpolate target position across Act I -> Act II -> Act III
      const abX = lerp(item.act1Pos.x, item.act2Pos.x, toOverflow);
      const abY = lerp(item.act1Pos.y, item.act2Pos.y, toOverflow);
      const abZ = lerp(item.act1Pos.z, item.act2Pos.z, toOverflow);

      let tx = lerp(abX, item.act3Pos.x, toSwarm);
      let ty = lerp(abY, item.act3Pos.y, toSwarm);
      let tz = lerp(abZ, item.act3Pos.z, toSwarm);

      if (!motionStore.reducedMotion) {
        const ambientAmp = (1 - toSwarm * 0.72) * 0.055;
        const strainJitter =
          toOverflow * (1 - toSwarm) * Math.sin(elapsed * 9.0 + item.phase) * 0.035;
        tx += Math.sin(elapsed * 0.85 + item.phase) * ambientAmp + strainJitter;
        ty += Math.cos(elapsed * 0.72 + item.phase * 1.3) * ambientAmp - strainJitter;
      }

      const idx3 = i * 3;
      const cx = damp(currentPositions[idx3], tx, 5.2, dt);
      const cy = damp(currentPositions[idx3 + 1], ty, 5.2, dt);
      const cz = damp(currentPositions[idx3 + 2], tz, 5.2, dt);
      currentPositions[idx3] = cx;
      currentPositions[idx3 + 1] = cy;
      currentPositions[idx3 + 2] = cz;

      reusableDummy.position.set(cx, cy, cz);
      tempTarget.set(0, 0, 0);
      reusableDummy.lookAt(tempTarget);
      if (item.isTopFive && toSwarm < 0.5) {
        reusableDummy.rotateOnAxis(upAxis, Math.sin(elapsed + item.phase) * 0.2 * (1 - toSwarm));
      }
      const scaleBoost = item.isTopFive ? lerp(1.38, 1.0, toSwarm) : 1.0;
      reusableDummy.scale.setScalar(scaleBoost);
      reusableDummy.updateMatrix();
      mesh.setMatrixAt(i, reusableDummy.matrix);

      // Per-shard brightness & semantic color tone
      const act1Bright = item.isTopFive ? 0.96 : 0.1 + missedReveal * 0.16;
      const act2Bright = i < 42 ? 0.82 : 0.28;
      const targetBright = lerp(lerp(act1Bright, act2Bright, toOverflow), 0.92, toSwarm);

      const act1Tone = item.isTopFive ? 0.35 : 0.0;
      const targetTone = lerp(lerp(act1Tone, 0.52, toOverflow), 1.0, toSwarm);

      brightnessArray[i] = damp(brightnessArray[i], targetBright, 6.0, dt);
      toneArray[i] = damp(toneArray[i], targetTone, 6.0, dt);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (brightAttr) brightAttr.needsUpdate = true;
    if (toneAttr) toneAttr.needsUpdate = true;

    // Update Act III Swarm Cross-Check Filaments
    if (linesGeomRef.current && linesMatRef.current) {
      const targetLineOpacity = toSwarm * 0.22;
      linesMatRef.current.opacity = damp(
        linesMatRef.current.opacity,
        targetLineOpacity,
        5.0,
        dt
      );

      if (linesMatRef.current.opacity > 0.004) {
        for (let k = 0; k < linkPairs.length; k++) {
          const [a, b] = linkPairs[k];
          const base = k * 6;
          linePositions[base] = currentPositions[a * 3];
          linePositions[base + 1] = currentPositions[a * 3 + 1];
          linePositions[base + 2] = currentPositions[a * 3 + 2];
          linePositions[base + 3] = currentPositions[b * 3];
          linePositions[base + 4] = currentPositions[b * 3 + 1];
          linePositions[base + 5] = currentPositions[b * 3 + 2];
        }
        const posAttr = linesGeomRef.current.getAttribute(
          "position"
        ) as THREE.BufferAttribute;
        if (posAttr) posAttr.needsUpdate = true;
      }
    }
  });

  return (
    <group>
      <instancedMesh ref={instancedRef} args={[undefined, undefined, SHARD_COUNT]}>
        <boxGeometry args={[0.14, 0.2, 0.014]}>
          <instancedBufferAttribute
            attach="attributes-aBrightness"
            args={[brightnessArray, 1]}
          />
          <instancedBufferAttribute
            attach="attributes-aTone"
            args={[toneArray, 1]}
          />
        </boxGeometry>
        <shaderMaterial
          vertexShader={shardVert}
          fragmentShader={shardFrag}
          uniforms={shardUniforms}
          transparent
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </instancedMesh>

      <lineSegments>
        <bufferGeometry ref={linesGeomRef}>
          <bufferAttribute
            attach="attributes-position"
            args={[linePositions, 3]}
          />
        </bufferGeometry>
        <lineBasicMaterial
          ref={linesMatRef}
          color="#a7f3d0"
          transparent
          opacity={0}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </lineSegments>
    </group>
  );
}
