uniform float uTime;
uniform float uGuess;
uniform float uStrain;
uniform float uConverge;

varying vec3 vNormal;
varying vec3 vWorldPos;
varying float vDisplacement;

void main() {
  vec3 pos = position;

  // Act I: subtle asymmetric drift (guessing)
  float guessWave = sin(pos.x * 3.2 + uTime * 1.3) * cos(pos.y * 2.7 - uTime * 0.9) * 0.045 * uGuess;

  // Act II: high-frequency compression ripples ("runs out of room")
  float strainWave = sin(pos.x * 11.0 + uTime * 4.2) * sin(pos.y * 11.0 - uTime * 3.7) * sin(pos.z * 9.0) * 0.075 * uStrain;

  // Act III: calm harmonic breathing ("swarm cross-checks every source")
  float harmonicWave = sin(length(pos.xy) * 4.0 - uTime * 1.1) * 0.018 * uConverge;

  float disp = guessWave + strainWave + harmonicWave;
  vDisplacement = disp;

  // Compress scale slightly under Act II bottleneck strain, expand serenely in Act III
  float coreScale = 1.0 - 0.24 * uStrain + 0.08 * uConverge;
  vec3 displaced = (pos + normal * disp) * coreScale;

  vec4 worldPosition = modelMatrix * vec4(displaced, 1.0);
  vWorldPos = worldPosition.xyz;
  vNormal = normalize(normalMatrix * normal);

  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
