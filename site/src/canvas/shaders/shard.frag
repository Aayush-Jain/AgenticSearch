uniform float uTime;

varying vec3 vNormal;
varying vec3 vViewDir;
varying float vBrightness;
varying float vTone;
varying vec2 vUv;

void main() {
  float fresnel = pow(1.0 - clamp(abs(dot(normalize(vNormal), normalize(vViewDir))), 0.0, 1.0), 1.9);

  // Document micro-plate border & subtle clause rulings
  vec2 edgeDist = min(vUv, 1.0 - vUv);
  float border = 1.0 - smoothstep(0.0, 0.07, min(edgeDist.x, edgeDist.y));
  float clauseLines = step(0.68, sin(vUv.y * 28.0)) * step(0.16, vUv.x) * step(vUv.x, 0.84) * 0.22;

  // Palette across the 3 narrative states:
  // vTone = 0.0 -> unreached slate (missed footnotes/addenda)
  // vTone = 0.5 -> warm amber/coral bottleneck saturation
  // vTone = 1.0 -> crisp PROLED white + subtle emerald verification
  vec3 missedPalette = vec3(0.32, 0.35, 0.42);
  vec3 strainPalette = vec3(0.96, 0.54, 0.34);
  vec3 verifiedPalette = vec3(0.86, 0.97, 0.93);

  vec3 toneLow = mix(missedPalette, strainPalette, clamp(vTone * 2.0, 0.0, 1.0));
  vec3 shardTint = mix(toneLow, verifiedPalette, clamp((vTone - 0.5) * 2.0, 0.0, 1.0));

  float lum = clamp(vBrightness, 0.04, 1.0);
  vec3 color = shardTint * (0.28 + border * 0.62 + fresnel * 0.55 + clauseLines) * lum;

  float alpha = clamp((0.16 + border * 0.55 + fresnel * 0.35) * lum, 0.04, 0.94);
  gl_FragColor = vec4(color, alpha);
}
