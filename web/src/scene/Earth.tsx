import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

/**
 * Earth at orbital scale.
 *
 * NO BUNDLED IMAGERY. A satellite basemap would carry licensing questions this
 * project does not need, so the surface is generated procedurally.
 *
 * PERFORMANCE — the reason this is a baked texture and not a shader.
 *   The first version evaluated 6-octave 3D noise ~24 times per fragment. On
 *   the Intel integrated GPU this runs on, that is roughly 2.4 billion hash
 *   operations per frame across 2.07M pixels, and it measured 2 FPS.
 *
 *   The surface does not change, so it is generated ONCE on the CPU into an
 *   equirectangular texture at load. The fragment shader then does a texture
 *   fetch, a lambert term and a rim term - a few dozen operations instead of
 *   thousands. The frame budget belongs to the 2,000 tracked objects, not to
 *   re-deriving a static planet sixty times a second.
 */

// 512x256 is deliberate. The globe covers roughly 400 px at the presentation
// camera, so a larger map buys nothing visible, and the bake is synchronous:
// at 1024x512 it blocked the main thread long enough that React had not mounted
// after five seconds. Quartering the pixels brings it to well under a second.
const TEX_W = 512;
const TEX_H = 256;

/** Deterministic value noise. Same generator as before, run once on the CPU. */
function makeNoise() {
  const hash = (x: number, y: number, z: number) => {
    let h = x * 374761393 + y * 668265263 + z * 2147483647;
    h = (h ^ (h >>> 13)) * 1274126177;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  const noise = (x: number, y: number, z: number) => {
    const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
    let fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * (3 - 2 * fx);
    fy = fy * fy * (3 - 2 * fy);
    fz = fz * fz * (3 - 2 * fz);
    const c = (dx: number, dy: number, dz: number) =>
      hash(ix + dx, iy + dy, iz + dz);
    return lerp(
      lerp(lerp(c(0, 0, 0), c(1, 0, 0), fx), lerp(c(0, 1, 0), c(1, 1, 0), fx), fy),
      lerp(lerp(c(0, 0, 1), c(1, 0, 1), fx), lerp(c(0, 1, 1), c(1, 1, 1), fx), fy),
      fz,
    );
  };
  const fbm = (x: number, y: number, z: number, octaves = 5) => {
    let v = 0, a = 0.5, s = 1;
    for (let i = 0; i < octaves; i++) {
      v += a * noise(x * s, y * s, z * s);
      s *= 2.03;
      a *= 0.5;
    }
    return v;
  };
  return { noise, fbm };
}

/**
 * Bake an equirectangular surface map.
 * RGB = albedo, A = night-side settlement glow (land only).
 */
function buildEarthTexture(): THREE.DataTexture {
  const t0 = performance.now();
  const { fbm } = makeNoise();
  const data = new Uint8Array(TEX_W * TEX_H * 4);

  for (let j = 0; j < TEX_H; j++) {
    const v = j / (TEX_H - 1);
    const phi = v * Math.PI;
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let i = 0; i < TEX_W; i++) {
      const u = i / (TEX_W - 1);
      const th = u * Math.PI * 2;
      const nx = sp * Math.cos(th);
      const ny = cp;
      const nz = sp * Math.sin(th);

      let c = fbm(nx * 2.1, ny * 2.1, nz * 2.1, 4);
      c += 0.28 * fbm(nx * 5.3, ny * 5.3, nz * 5.3, 2);
      const land = Math.min(Math.max((c - 0.52) / 0.06, 0), 1);
      const lat = Math.abs(ny);

      const detail = fbm(nx * 3.3 + 11, ny * 3.3, nz * 3.3, 2);
      const oceanT = Math.min(Math.max(c / 0.9, 0), 1);
      let r = 0.016 + (0.03 - 0.016) * oceanT;
      let g = 0.055 + (0.10 - 0.055) * oceanT;
      let b = 0.125 + (0.20 - 0.125) * oceanT;

      const dry = Math.min(Math.max((detail - 0.15) / 0.30, 0), 1);
      const gr = 0.10 + (0.32 - 0.10) * dry;
      const gg = 0.20 + (0.27 - 0.20) * dry;
      const gb = 0.10 + (0.16 - 0.10) * dry;

      r = r + (gr - r) * land;
      g = g + (gg - g) * land;
      b = b + (gb - b) * land;

      const ice = Math.min(Math.max((lat - 0.74) / 0.12, 0), 1);
      r = r + (0.80 - r) * ice;
      g = g + (0.85 - g) * ice;
      b = b + (0.90 - b) * ice;

      const lights =
        land * Math.min(Math.max((fbm(nx * 14, ny * 14, nz * 14, 2) - 0.35) / 0.4, 0), 1);

      const o = (j * TEX_W + i) * 4;
      data[o] = Math.min(r * 255, 255);
      data[o + 1] = Math.min(g * 255, 255);
      data[o + 2] = Math.min(b * 255, 255);
      data[o + 3] = Math.min(lights * 255, 255);
    }
  }

  // eslint-disable-next-line no-console
  console.info(
    `[noack] Earth surface baked ${TEX_W}x${TEX_H} in ` +
      `${(performance.now() - t0).toFixed(0)} ms (one time)`,
  );
  const tex = new THREE.DataTexture(data, TEX_W, TEX_H, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

const VERT = /* glsl */ `
varying vec3 vViewNormal;
varying vec3 vWorldNormal;
varying vec2 vUv;
void main() {
  // TWO normals, deliberately. The sun direction is a WORLD vector, so the
  // lambert term needs a world normal - dotting it against a view normal makes
  // the illumination rotate with the camera, which is what the first version
  // did. The rim term is a view-space effect and keeps the view normal.
  vViewNormal = normalize(normalMatrix * normal);
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FRAG = /* glsl */ `
uniform sampler2D uSurface;
uniform vec3 uSunDir;
varying vec3 vViewNormal;
varying vec3 vWorldNormal;
varying vec2 vUv;

void main() {
  vec4 s = texture2D(uSurface, vUv);
  vec3 albedo = s.rgb;
  float lights = s.a;

  float lambert = dot(normalize(vWorldNormal), normalize(uSunDir));
  float day = smoothstep(-0.12, 0.30, lambert);

  vec3 night = albedo * 0.05 + vec3(1.0, 0.72, 0.36) * lights * (1.0 - day) * 0.55;
  vec3 col = mix(night, albedo * (0.30 + 0.95 * day), day);

  // Graticule: an operational display, not a photograph.
  float glat = smoothstep(0.990, 1.0, abs(cos(vUv.y * 3.14159 * 12.0)));
  float glon = smoothstep(0.992, 1.0, abs(cos(vUv.x * 6.28318 * 12.0)));
  col += vec3(0.16, 0.35, 0.45) * max(glat, glon) * 0.13;

  float rim = pow(1.0 - abs(dot(normalize(vViewNormal), vec3(0.0, 0.0, 1.0))), 3.0);
  col += vec3(0.10, 0.24, 0.42) * rim * 0.35;

  gl_FragColor = vec4(col, 1.0);
}
`;

const ATMO_VERT = /* glsl */ `
varying vec3 vViewNormal;
varying vec3 vWorldNormal;
void main() {
  vViewNormal = normalize(normalMatrix * normal);
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const ATMO_FRAG = /* glsl */ `
uniform vec3 uSunDir;
varying vec3 vViewNormal;
varying vec3 vWorldNormal;
void main() {
  float i = pow(0.64 - dot(vViewNormal, vec3(0.0, 0.0, 1.0)), 3.0);
  float lit = smoothstep(-0.45, 0.45,
                         dot(normalize(vWorldNormal), normalize(uSunDir)));
  vec3 c = mix(vec3(0.07, 0.14, 0.30), vec3(0.30, 0.55, 1.0), lit);
  gl_FragColor = vec4(c, clamp(i, 0.0, 1.0) * 0.8);
}
`;

export function Earth({ sunDir }: { sunDir: THREE.Vector3 }) {
  const texture = useMemo(buildEarthTexture, []);
  const mat = useRef<THREE.ShaderMaterial>(null);
  const atmo = useRef<THREE.ShaderMaterial>(null);

  const uniforms = useMemo(
    () => ({ uSurface: { value: texture }, uSunDir: { value: sunDir.clone() } }),
    [texture, sunDir],
  );
  const atmoUniforms = useMemo(
    () => ({ uSunDir: { value: sunDir.clone() } }),
    [sunDir],
  );

  useFrame(() => {
    if (mat.current) mat.current.uniforms.uSunDir.value.copy(sunDir);
    if (atmo.current) atmo.current.uniforms.uSunDir.value.copy(sunDir);
  });

  return (
    <group>
      <mesh>
        <sphereGeometry args={[1, 72, 48]} />
        <shaderMaterial
          ref={mat}
          vertexShader={VERT}
          fragmentShader={FRAG}
          uniforms={uniforms}
        />
      </mesh>
      <mesh scale={1.03}>
        <sphereGeometry args={[1, 48, 32]} />
        <shaderMaterial
          ref={atmo}
          vertexShader={ATMO_VERT}
          fragmentShader={ATMO_FRAG}
          uniforms={atmoUniforms}
          side={THREE.BackSide}
          transparent
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </mesh>
    </group>
  );
}

/** Static starfield. One Points object, no per-star overhead. */
export function Starfield({ count = 2600 }: { count?: number }) {
  const geom = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    let seed = 20260829;
    const rnd = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    for (let i = 0; i < count; i++) {
      const u = rnd() * 2 - 1;
      const th = rnd() * Math.PI * 2;
      const r = 90 + rnd() * 20;
      const s = Math.sqrt(1 - u * u);
      pos[i * 3] = r * s * Math.cos(th);
      pos[i * 3 + 1] = r * u;
      pos[i * 3 + 2] = r * s * Math.sin(th);
      const t = rnd();
      const w = 0.6 + 0.4 * rnd();
      col[i * 3] = w * (0.82 + 0.18 * t);
      col[i * 3 + 1] = w * 0.94;
      col[i * 3 + 2] = w * (1.0 - 0.12 * t);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return g;
  }, [count]);

  return (
    <points geometry={geom}>
      <pointsMaterial
        size={1.6}
        sizeAttenuation={false}
        vertexColors
        transparent
        opacity={0.85}
        depthWrite={false}
      />
    </points>
  );
}
