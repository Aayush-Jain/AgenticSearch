attribute float aBrightness;
attribute float aTone;

varying vec3 vNormal;
varying vec3 vViewDir;
varying float vBrightness;
varying float vTone;
varying vec2 vUv;

void main() {
  vUv = uv;
  vBrightness = aBrightness;
  vTone = aTone;

  mat4 instMat = mat4(1.0);
  #ifdef USE_INSTANCING
    instMat = instanceMatrix;
  #endif

  vec4 worldPos = modelMatrix * instMat * vec4(position, 1.0);
  mat3 instNormalMat = mat3(modelMatrix * instMat);
  vNormal = normalize(instNormalMat * normal);
  vViewDir = normalize(cameraPosition - worldPos.xyz);

  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
