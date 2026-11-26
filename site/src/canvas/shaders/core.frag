uniform float uTime;
uniform float uGuess;
uniform float uStrain;
uniform float uConverge;

varying vec3 vNormal;
varying vec3 vWorldPos;
varying float vDisplacement;

void main() {
  vec3 viewDir = normalize(cameraPosition - vWorldPos);
  float fresnel = pow(1.0 - clamp(abs(dot(normalize(vNormal), viewDir)), 0.0, 1.0), 2.6);

  // Base obsidian interior
  vec3 baseDark = vec3(0.015, 0.018, 0.024);

  // Act I: dim silver-slate uncertain rim
  vec3 guessRim = vec3(0.52, 0.56, 0.65);

  // Act II: saturated amber-coral pressure rim ("runs out of room")
  vec3 strainRim = vec3(0.96, 0.42, 0.26);

  // Act III: luminous PROLED XDR silver-emerald rim ("swarm cross-checks every source")
  vec3 swarmRim = mix(vec3(0.84, 0.96, 0.92), vec3(0.32, 0.88, 0.72), 0.45 + 0.35 * sin(uTime * 0.8 + vWorldPos.y * 2.0));

  vec3 rimColor = guessRim * uGuess + strainRim * uStrain + swarmRim * uConverge;
  float rimIntensity = fresnel * (0.38 * uGuess + 1.15 * uStrain + 0.95 * uConverge);

  // Subtle traveling cross-check latitude band in Act III
  float scanBand = smoothstep(0.06, 0.0, abs( fract(vWorldPos.y * 0.65 - uTime * 0.18) - 0.5 )) * 0.22 * uConverge;

  vec3 color = baseDark + rimColor * rimIntensity + swarmRim * scanBand + rimColor * max(vDisplacement, 0.0) * 2.2;
  float alpha = clamp(0.18 + fresnel * 0.78 + 0.15 * uConverge, 0.0, 0.95);

  gl_FragColor = vec4(color, alpha);
}
