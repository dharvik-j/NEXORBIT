import { useMemo, useRef } from "react";
import { useFrame, useLoader } from "@react-three/fiber";
import * as THREE from "three";

/**
 * Earth at orbital scale, from real NASA imagery.
 *
 * TEXTURES are NASA public-domain products, downloaded once into
 * `public/textures` and credited in `ATTRIBUTION.md`:
 *   earth_day.jpg      Blue Marble Next Generation, topography and bathymetry
 *   earth_night.jpg    Black Marble / VIIRS day-night band
 *   earth_specular.jpg water mask derived from the day texture by this project
 *
 * ORIENTATION IS A CORRECTNESS MATTER, NOT DECORATION.
 *   The catalogue objects are in TEME, which is quasi-inertial: it does not
 *   rotate with the planet. A fixed globe would therefore place every object
 *   over the wrong piece of ground and make ground tracks meaningless.
 *
 *   The globe is rotated by GMST at the scenario epoch plus Earth's sidereal
 *   rate. GMST comes from the Phase 1 time-system module and is exported in the
 *   manifest; the rate is a constant. No orbital mechanics is duplicated here —
 *   this applies an angle the backend computed.
 *
 * PERFORMANCE
 *   An earlier version generated the surface procedurally in the fragment
 *   shader: 6-octave 3D noise about 24 times per pixel, roughly 2.4 billion hash
 *   operations per frame, measured at 2 FPS on integrated graphics. Sampling
 *   three textures costs a handful of operations instead.
 */

const TEX_BASE = "/textures";

const VERT = /* glsl */ `
varying vec3 vViewNormal;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec2 vUv;
void main() {
  // Two normals, deliberately. The sun direction is a WORLD vector, so the
  // lambert term needs a world normal; dotting it against a view normal makes
  // the illumination rotate with the camera. The rim term is a view-space
  // effect and keeps the view normal.
  vViewNormal = normalize(normalMatrix * normal);
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vWorldPos = (modelMatrix * vec4(position, 1.0)).xyz;
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FRAG = /* glsl */ `
uniform sampler2D uDay;
uniform sampler2D uNight;
uniform sampler2D uWater;
uniform vec3 uSunDir;
uniform vec3 uCameraPos;
varying vec3 vViewNormal;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec2 vUv;

void main() {
  vec3 n = normalize(vWorldNormal);
  vec3 sun = normalize(uSunDir);
  float lambert = dot(n, sun);

  // Terminator as a soft band rather than a hard edge, which is what limb
  // twilight actually looks like from orbit.
  float day = smoothstep(-0.18, 0.28, lambert);

  vec3 dayCol = texture2D(uDay, vUv).rgb;
  vec3 nightCol = texture2D(uNight, vUv).rgb;
  float water = texture2D(uWater, vUv).r;

  // Night side: city lights, plus a trace of ambient so coastlines stay legible.
  vec3 night = nightCol * 1.30 + dayCol * 0.035;

  vec3 col = mix(night, dayCol * (0.10 + 0.92 * day), day);

  // Specular sun glint on water only. Land is diffuse.
  vec3 viewDir = normalize(uCameraPos - vWorldPos);
  vec3 halfV = normalize(sun + viewDir);
  float spec = pow(max(dot(n, halfV), 0.0), 48.0) * water * day * 0.55;
  col += vec3(0.55, 0.68, 0.85) * spec;

  // Limb brightening from atmospheric scattering, view dependent.
  float fres = pow(1.0 - max(dot(normalize(vViewNormal), vec3(0.0, 0.0, 1.0)), 0.0), 3.2);
  col += vec3(0.16, 0.34, 0.62) * fres * day * 0.40;
  col += vec3(0.03, 0.07, 0.16) * fres * (1.0 - day);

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
  float rim = pow(max(0.70 - dot(vViewNormal, vec3(0.0, 0.0, 1.0)), 0.0), 2.6);
  float lit = smoothstep(-0.35, 0.45,
                         dot(normalize(vWorldNormal), normalize(uSunDir)));
  // Rayleigh-ish tint: deeper blue where lit, near-black on the night limb.
  vec3 c = mix(vec3(0.02, 0.05, 0.12), vec3(0.34, 0.58, 1.0), lit);
  gl_FragColor = vec4(c, clamp(rim, 0.0, 1.0) * (0.22 + 0.62 * lit));
}
`;

export interface EarthProps {
  sunDir: THREE.Vector3;
  /** GMST at the scenario epoch, radians. Computed by the Phase 1 time module. */
  gmstRad: number;
  /** Earth sidereal rotation rate, rad/s. Exported by the backend. */
  rotationRateRadS: number;
  timeRef: React.MutableRefObject<number>;
}

export function Earth({
  sunDir,
  gmstRad,
  rotationRateRadS,
  timeRef,
}: EarthProps) {
  const [day, night, water] = useLoader(THREE.TextureLoader, [
    `${TEX_BASE}/earth_day.jpg`,
    `${TEX_BASE}/earth_night.jpg`,
    `${TEX_BASE}/earth_specular.jpg`,
  ]);

  useMemo(() => {
    for (const t of [day, night, water]) {
      t.wrapS = THREE.RepeatWrapping;
      t.wrapT = THREE.ClampToEdgeWrapping;
      t.anisotropy = 4;
    }
    day.colorSpace = THREE.SRGBColorSpace;
    night.colorSpace = THREE.SRGBColorSpace;
    water.colorSpace = THREE.NoColorSpace;
  }, [day, night, water]);

  const globe = useRef<THREE.Group>(null);
  const mat = useRef<THREE.ShaderMaterial>(null);
  const atmo = useRef<THREE.ShaderMaterial>(null);

  const uniforms = useMemo(
    () => ({
      uDay: { value: day },
      uNight: { value: night },
      uWater: { value: water },
      uSunDir: { value: sunDir.clone() },
      uCameraPos: { value: new THREE.Vector3() },
    }),
    [day, night, water, sunDir],
  );
  const atmoUniforms = useMemo(
    () => ({ uSunDir: { value: sunDir.clone() } }),
    [sunDir],
  );

  useFrame(({ camera }) => {
    if (globe.current) {
      // Equirectangular textures start at 180 deg W, hence the pi offset.
      globe.current.rotation.y =
        gmstRad + rotationRateRadS * timeRef.current - Math.PI;
    }
    if (mat.current) {
      mat.current.uniforms.uSunDir.value.copy(sunDir);
      mat.current.uniforms.uCameraPos.value.copy(camera.position);
    }
    if (atmo.current) atmo.current.uniforms.uSunDir.value.copy(sunDir);
  });

  return (
    <group>
      <group ref={globe}>
        <mesh>
          <sphereGeometry args={[1, 96, 64]} />
          <shaderMaterial
            ref={mat}
            vertexShader={VERT}
            fragmentShader={FRAG}
            uniforms={uniforms}
          />
        </mesh>
      </group>
      {/* The atmosphere is NOT inside the rotating group: it is spherically
          symmetric, so rotating it would only waste matrix updates. */}
      <mesh scale={1.022}>
        <sphereGeometry args={[1, 64, 48]} />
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

/** Static starfield. One Points object, deterministic, no per-star overhead. */
export function Starfield({ count = 2400 }: { count?: number }) {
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
      const r = 120 + rnd() * 30;
      const s = Math.sqrt(1 - u * u);
      pos[i * 3] = r * s * Math.cos(th);
      pos[i * 3 + 1] = r * u;
      pos[i * 3 + 2] = r * s * Math.sin(th);
      // Most stars are faint and a few are bright; a uniform field reads as
      // noise rather than as a sky.
      const w = Math.pow(rnd(), 2.2) * 0.85 + 0.15;
      const t = rnd();
      col[i * 3] = w * (0.84 + 0.16 * t);
      col[i * 3 + 1] = w * 0.93;
      col[i * 3 + 2] = w * (1.0 - 0.1 * t);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return g;
  }, [count]);

  return (
    <points geometry={geom}>
      <pointsMaterial
        size={1.5}
        sizeAttenuation={false}
        vertexColors
        transparent
        opacity={0.8}
        depthWrite={false}
      />
    </points>
  );
}
