/// <reference types="@webgpu/types" />
/**
 * WebGPU Compute + Analytical Multi-Mode Fluid Renderer for Bebou Wind.
 *
 * Pipeline:
 * 1. Direct zero-copy RGBA32F upload of Rust/WASM CFD fields:
 *    - texA: [u, v, temp_c, rh_norm]
 *    - texB: [solid_vis, floor_heat_norm, dew_risk, smoke]
 *    - texC: [p_norm, curl_norm (wall-damped Q-swirl), wetness (wall dew/frost), stagnation (indoor-only)]
 *    - backdropTex: optional 1:1 uploaded Plush Comic illustration for refraction, ink-edge preservation & dim
 * 2. Compute pass: RK2 midpoint advection of 49,152 flow particles with wall-aware respawn
 * 3. Trail pass: ping-pong persistence fade + instanced tapered directional comet ribbons (pure luminous color)
 * 4. Composite pass:
 *    - Native GPU camera zoom/pan
 *    - Localized slow long-wavelength Schlieren refraction (<= 1.5px, solid == 0)
 *    - 16-tap Catmull-Rom bicubic field interpolation & local 3x3 high-pass dark-ink preservation
 *    - Composite-pass 8-tap alpha-dilation #2B1A10 comic ink casing around ribbons (zero trail mud)
 *    - Backlit cel-tinted volumetric smoke plumes, pressure cushion/suction rim, free-eddy vortex glow
 *    - Phone-legible 6-14px wall-boundary condensation droplets / frost sheen & indoor stagnant dead-air haze
 *    - Live GPU X-Ray Scanner Wipe (curtain / loupe / radial iris) between any two views including 'raw'
 *    - Stage-dim spotlight & soft radial narrator focus vignette
 */
import {
  VIEW_MODE_CODE,
  VISUAL_THEME_CODE,
  WIPE_VIEW_CODE,
  type CameraState,
  type FocusSpotConfig,
  type RibbonStyle,
  type ShaderFxConfig,
  type ViewMode,
  type VisualTheme,
  type WipeState,
} from './types';

const PARTICLE_COUNT = 49152;
const WORKGROUP_SIZE = 128;
const UNIFORM_BYTES = 192; // 48 x 4 bytes, 16-byte aligned

const SIM_UNIFORMS_WGSL = /* wgsl */ `
struct SimUniforms {
  gridSize: vec2<f32>,
  canvasSize: vec2<f32>,
  dt: f32,
  time: f32,
  viewMode: u32,
  theme: u32,
  domainWidthM: f32,
  particleOpacity: f32,
  contourStrength: f32,
  trailDecay: f32,
  tempMin: f32,
  tempMax: f32,
  windSpeed: f32,
  windAngle: f32,
  backdropMode: f32,
  wallAlpha: f32,
  fieldOpacity: f32,
  outdoorTemp: f32,
  secondaryViewMode: u32,
  wipeMode: u32,
  wipeProgress: f32,
  wipeAngle: f32,
  wipeCenter: vec2<f32>,
  wipeRadius: f32,
  hasBackdropTex: f32,
  fxSmokePlume: f32,
  fxSchlieren: f32,
  fxPressureRim: f32,
  fxVortexGlow: f32,
  fxCondensation: f32,
  fxDeadZone: f32,
  backdropDim: f32,
  ribbonStyle: u32,
  focusSpot: vec4<f32>,
  camera: vec4<f32>,
  fxExtra: vec4<f32>,
};
`;

const COMPUTE_WGSL = /* wgsl */ `
${SIM_UNIFORMS_WGSL}

struct Particle {
  pos: vec2<f32>,
  prevPos: vec2<f32>,
  age: f32,
  maxAge: f32,
  speed: f32,
  temp: f32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(4) var indoorTex: texture_2d<f32>;

fn hash1(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) / 4294967295.0;
}

fn sampleFieldA(uv: vec2<f32>) -> vec4<f32> {
  let g = clamp(uv, vec2<f32>(0.0), vec2<f32>(0.9999)) * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let maxI = vec2<i32>(i32(u.gridSize.x) - 1, i32(u.gridSize.y) - 1);
  let i00 = clamp(p0, vec2<i32>(0), maxI);
  let i10 = clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), maxI);
  let i01 = clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), maxI);
  let i11 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), maxI);

  let c00 = textureLoad(texA, i00, 0);
  let c10 = textureLoad(texA, i10, 0);
  let c01 = textureLoad(texA, i01, 0);
  let c11 = textureLoad(texA, i11, 0);

  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sampleSolid(uv: vec2<f32>) -> f32 {
  let p = vec2<i32>(clamp(uv * u.gridSize, vec2<f32>(0.0), u.gridSize - vec2<f32>(1.0)));
  return textureLoad(texB, p, 0).x;
}

fn sampleIndoor(uv: vec2<f32>) -> f32 {
  let p = vec2<i32>(clamp(uv * u.gridSize, vec2<f32>(0.0), u.gridSize - vec2<f32>(1.0)));
  // r8unorm stores 1/255 (~0.00392) for indoor cells and 0.0 for exterior
  return select(0.0, 1.0, textureLoad(indoorTex, p, 0).x > 0.001);
}

@compute @workgroup_size(128)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&particles)) {
    return;
  }

  var p = particles[idx];
  let dt = clamp(u.dt, 0.0005, 0.04);
  let aspect = u.gridSize.x / u.gridSize.y;
  let velScale = vec2<f32>(1.0 / max(u.domainWidthM, 2.0), aspect / max(u.domainWidthM, 2.0));
  let maskExt = u.fxExtra.x > 0.5;

  p.age += dt;
  let curSolid = sampleSolid(p.pos);
  let curExterior = maskExt && sampleIndoor(p.pos) < 0.5;
  let outOfBounds = p.pos.x < 0.002 || p.pos.x > 0.998 || p.pos.y < 0.002 || p.pos.y > 0.998;

  if (p.age >= p.maxAge || curSolid > 0.35 || curExterior || outOfBounds) {
    let seed = idx * 1973u + u32(u.time * 997.0) * 9277u + 17u;
    var rx = hash1(seed);
    var ry = hash1(seed + 131u);

    if (!maskExt && u.windSpeed > 1.0 && (idx % 5u) == 0u) {
      let wx = cos(u.windAngle);
      let wy = sin(u.windAngle);
      let u1 = hash1(seed + 211u);
      let u2 = hash1(seed + 419u);
      if (abs(wx) >= abs(wy)) {
        rx = select(0.96 + u1 * 0.035, 0.005 + u1 * 0.035, wx >= 0.0);
        ry = 0.01 + u2 * 0.98;
      } else {
        rx = 0.01 + u2 * 0.98;
        ry = select(0.96 + u1 * 0.035, 0.005 + u1 * 0.035, wy >= 0.0);
      }
    } else {
      let tries = select(4u, 8u, maskExt);
      for (var k = 0u; k < tries; k++) {
        let cx = hash1(seed + k * 7919u);
        let cy = hash1(seed + k * 7919u + 3571u);
        let s = sampleSolid(vec2<f32>(cx, cy));
        let inOk = !maskExt || sampleIndoor(vec2<f32>(cx, cy)) > 0.5;
        if (s < 0.3 && inOk) {
          let fa = sampleFieldA(vec2<f32>(cx, cy));
          let spd = length(fa.xy);
          rx = cx;
          ry = cy;
          if (spd > 0.14 || k == tries - 1u) {
            break;
          }
        }
      }
    }

    p.pos = vec2<f32>(rx, ry);
    p.prevPos = p.pos;
    p.age = 0.0;
    // Slightly longer coherent trajectories in backdrop mode so fewer, bolder comets glide smoothly
    let baseLife = select(1.4, 2.0, u.backdropMode > 0.5);
    p.maxAge = baseLife + hash1(seed + 521u) * 2.5;
    let fa0 = sampleFieldA(p.pos);
    p.speed = length(fa0.xy);
    p.temp = fa0.z;
    particles[idx] = p;
    return;
  }

  // RK2 midpoint advection for smooth curved streamlines around walls & vortices
  let f1 = sampleFieldA(p.pos);
  let v1 = f1.xy;
  let midPos = p.pos + v1 * velScale * (0.5 * dt);
  let f2 = sampleFieldA(midPos);
  let v2 = f2.xy;

  let nextPos = p.pos + v2 * velScale * dt;
  if (sampleSolid(nextPos) > 0.35) {
    p.age = p.maxAge;
  } else {
    p.prevPos = p.pos;
    p.pos = nextPos;
    p.speed = length(v2);
    p.temp = f2.z;
  }

  particles[idx] = p;
}
`;

const TRAIL_FADE_WGSL = /* wgsl */ `
${SIM_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var prevTrail: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fade(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = pts[vid];
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs_fade(in: VSOut) -> @location(0) vec4<f32> {
  let prev = textureSampleLevel(prevTrail, linearSampler, in.uv, 0.0);
  let effDecay = select(
    clamp(u.trailDecay, 0.72, 0.96),
    clamp(u.trailDecay * 0.97, 0.84, 0.93),
    u.backdropMode > 0.5
  );
  let decay = pow(effDecay, max(u.dt * 60.0, 0.15));
  let c = prev * decay;
  let mask = step(0.005, max(max(c.r, c.g), max(c.b, c.a)));
  return c * mask;
}
`;

const PARTICLE_DRAW_WGSL = /* wgsl */ `
${SIM_UNIFORMS_WGSL}

struct Particle {
  pos: vec2<f32>,
  prevPos: vec2<f32>,
  age: f32,
  maxAge: f32,
  speed: f32,
  temp: f32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var texA: texture_2d<f32>;
@group(0) @binding(3) var indoorTex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) color: vec4<f32>,
};

fn thermalRibbonColor(tNorm: f32, darkBg: bool) -> vec3<f32> {
  let t = clamp(tNorm, 0.0, 1.0);
  if (darkBg) {
    // High-chroma luminance-separated cold cyan -> warm cream -> vivid coral
    let c0 = vec3<f32>(0.26, 0.84, 1.0);
    let c1 = vec3<f32>(0.76, 0.97, 0.92);
    let c2 = vec3<f32>(1.0, 0.85, 0.30);
    let c3 = vec3<f32>(1.0, 0.36, 0.28);
    if (t < 0.35) { return mix(c0, c1, t / 0.35); }
    if (t < 0.68) { return mix(c1, c2, (t - 0.35) / 0.33); }
    return mix(c2, c3, (t - 0.68) / 0.32);
  } else {
    // High-contrast ink-saturated ribbons for Light Studio paper
    let c0 = vec3<f32>(0.02, 0.44, 0.88);
    let c1 = vec3<f32>(0.04, 0.58, 0.56);
    let c2 = vec3<f32>(0.88, 0.46, 0.04);
    let c3 = vec3<f32>(0.86, 0.14, 0.24);
    if (t < 0.35) { return mix(c0, c1, t / 0.35); }
    if (t < 0.68) { return mix(c1, c2, (t - 0.35) / 0.33); }
    return mix(c2, c3, (t - 0.68) / 0.32);
  }
}

@vertex
fn vs_particle(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32
) -> VSOut {
  let p = particles[iid];
  var out: VSOut;

  let life = p.age / max(p.maxAge, 0.01);
  let fade = smoothstep(0.0, 0.10, life) * (1.0 - smoothstep(0.76, 1.0, life));

  let diff = p.pos - p.prevPos;
  let segLen = length(diff);
  let useInkComets = (u.ribbonStyle == 1u) || (u.ribbonStyle == 0u && u.backdropMode > 0.5);
  let maskExt = u.fxExtra.x > 0.5;
  let ambientScale = clamp(u.fxExtra.y, 0.0, 1.0);

  // Canvas-area-aware sparsification so 320px/390px phones AND aero_rake never drown furniture or F1 smoke bands,
  // while 1080x1920 portrait renders stay dense & crisp
  let baseStride = select(
    select(4u, 12u, useInkComets),
    select(8u, 26u, useInkComets),
    (u.canvasSize.x * u.canvasSize.y) < 600000.0
  );
  let effStride = select(
    baseStride,
    u32(clamp(f32(baseStride) / max(ambientScale, 0.08), f32(baseStride), 120.0)),
    ambientScale < 0.95
  );
  let skipSparse = (u.backdropMode > 0.5 || useInkComets || ambientScale < 0.95) && ((iid % effStride) != 0u);

  let giP = vec2<i32>(clamp(p.pos * u.gridSize, vec2<f32>(0.0), u.gridSize - vec2<f32>(1.0)));
  let isIndoor = textureLoad(indoorTex, giP, 0).x > 0.001;
  let skipMaskedExt = maskExt && !isIndoor;
  let skipCalmExterior =
    u.backdropMode > 0.5 && u.windSpeed < 0.8 && abs(p.temp - u.outdoorTemp) < 2.5 && p.speed < 0.16;
  let minSpd = select(0.03, 0.075, u.backdropMode > 0.5);

  if (fade < 0.01 || segLen > 0.14 || p.speed < minSpd || ambientScale < 0.02 || skipSparse || skipMaskedExt || skipCalmExterior) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    return out;
  }

  let canvasSz = max(u.canvasSize, vec2<f32>(1.0));
  let headPx = p.pos * canvasSz;
  let prevPx = p.prevPos * canvasSz;
  let diffPx = headPx - prevPx;
  let segLenPx = length(diffPx);
  let dir = select(vec2<f32>(1.0, 0.0), diffPx / max(segLenPx, 1e-4), segLenPx > 1e-4);
  let perp = vec2<f32>(-dir.y, dir.x);

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0,  1.0),
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0,  1.0),
    vec2<f32>(0.0,  1.0)
  );
  let c = corners[vid];

  let maxParticleRef = max(3.2, u.windSpeed * 0.95);
  let speedNorm = clamp(p.speed / maxParticleRef, 0.0, 1.0);

  // Pixel-space comet geometry keeps horizontal jets and vertical chimney plumes identical in thickness on 16:10 & 9:16
  let mobileScale = clamp(sqrt(canvasSz.x * canvasSz.y) / 1100.0, 0.36, 1.0);
  let widthScale = select(1.0, 1.32 * mobileScale, useInkComets);
  let halfWidth = (1.08 + speedNorm * 0.90) * widthScale;
  let minLen = (5.4 + speedNorm * 10.0) * widthScale;
  let tailPx = headPx - dir * max(segLenPx * 1.85, minLen);

  let uvPos = (mix(tailPx, headPx, c.x) + perp * (c.y * halfWidth)) / canvasSz;
  let clip = vec2<f32>(uvPos.x * 2.0 - 1.0, 1.0 - uvPos.y * 2.0);
  out.pos = vec4<f32>(clip, 0.0, 1.0);
  out.local = c;

  let darkBg = u.theme != 0u || u.backdropMode > 0.5;
  let tNorm = (p.temp - u.tempMin) / max(u.tempMax - u.tempMin, 1.0);
  var rgb = thermalRibbonColor(tNorm, darkBg);

  // Determine active ribbon palette (note: when wiping into airflow/thermal, keep neutral thermal-speed blend)
  if (u.viewMode == 2u) {
    rgb = select(
      mix(vec3<f32>(0.06, 0.38, 0.78), vec3<f32>(0.86, 0.14, 0.42), speedNorm),
      mix(vec3<f32>(0.26, 0.84, 1.0), vec3<f32>(1.0, 0.90, 0.34), speedNorm),
      darkBg
    );
  } else if (u.viewMode == 3u) {
    let gi = vec2<i32>(clamp(p.pos * u.gridSize, vec2<f32>(0.0), u.gridSize - vec2<f32>(1.0)));
    let rh = textureLoad(texA, gi, 0).w;
    rgb = select(
      mix(vec3<f32>(0.16, 0.52, 0.78), vec3<f32>(0.06, 0.22, 0.68), rh),
      mix(vec3<f32>(0.72, 0.95, 1.0), vec3<f32>(0.36, 0.72, 1.0), rh),
      darkBg
    );
  } else if (u.viewMode == 1u) {
    rgb = select(
      vec3<f32>(1.0, 0.98, 0.92),
      mix(vec3<f32>(0.78, 0.96, 1.0), vec3<f32>(1.0, 0.96, 0.74), clamp(tNorm, 0.0, 1.0)),
      u.backdropMode > 0.5
    );
  }

  let speedAlpha = 0.16 + 0.68 * pow(speedNorm, 0.70);
  if (u.backdropMode > 0.5) {
    let silkAlpha = fade * (0.34 + 0.50 * pow(speedNorm, 0.55)) * u.particleOpacity;
    out.color = vec4<f32>(rgb, clamp(silkAlpha, 0.0, select(0.84, 0.56, u.viewMode == 1u)));
  } else {
    let modeAlpha = select(speedAlpha, 0.12, u.viewMode == 1u);
    let baseAlpha = fade * modeAlpha * u.particleOpacity * select(0.80, 1.0, darkBg || u.viewMode == 1u);
    out.color = vec4<f32>(rgb, clamp(baseAlpha, 0.0, select(0.92, 0.16, u.viewMode == 1u)));
  }
  return out;
}

@fragment
fn fs_particle(in: VSOut) -> @location(0) vec4<f32> {
  // Tapered directional comet: narrow fading tail (x=0) -> rounded bright leading head (x=1)
  let widthAtX = mix(0.42, 1.0, smoothstep(0.0, 0.82, in.local.x));
  let yNorm = in.local.y / max(widthAtX, 0.25);
  let headCap = select(1.0, smoothstep(1.0, 0.84, in.local.x), in.local.x > 0.84);
  let cross = exp(-yNorm * yNorm * 3.4) * headCap;
  let along = smoothstep(0.0, 0.88, in.local.x);
  // Bright luminous tip on comet head for instant frozen-frame & grayscale directionality
  let tipBoost = smoothstep(0.68, 0.96, in.local.x) * exp(-yNorm * yNorm * 5.0);
  let rgb = mix(in.color.rgb, vec3<f32>(1.0, 0.99, 0.94), tipBoost * 0.42);
  let a = clamp(in.color.a * cross * (0.35 + 0.65 * along) + in.color.a * tipBoost * 0.22, 0.0, 0.96);
  return vec4<f32>(rgb * a, a);
}
`;

const COMPOSITE_WGSL = /* wgsl */ `
${SIM_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var texC: texture_2d<f32>;
@group(0) @binding(4) var trailTex: texture_2d<f32>;
@group(0) @binding(5) var backdropTex: texture_2d<f32>;
@group(0) @binding(6) var linearSampler: sampler;
@group(0) @binding(7) var indoorTex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

struct LayerResult {
  rgb: vec3<f32>,
  glazeA: f32,
  trailWeight: f32,
  opaqueBackdrop: f32,
  surfaceFxRgb: vec3<f32>,
  surfaceFxA: f32,
};

@vertex
fn vs_comp(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = pts[vid];
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn cubicWeight(x: f32) -> vec4<f32> {
  let x2 = x * x;
  let x3 = x2 * x;
  return vec4<f32>(
    -0.5 * x3 + x2 - 0.5 * x,
     1.5 * x3 - 2.5 * x2 + 1.0,
    -1.5 * x3 + 2.0 * x2 + 0.5 * x,
     0.5 * x3 - 0.5 * x2
  );
}

fn loadClampedA(p: vec2<i32>) -> vec4<f32> {
  let maxI = vec2<i32>(i32(u.gridSize.x) - 1, i32(u.gridSize.y) - 1);
  return textureLoad(texA, clamp(p, vec2<i32>(0), maxI), 0);
}

fn loadClampedB(p: vec2<i32>) -> vec4<f32> {
  let maxI = vec2<i32>(i32(u.gridSize.x) - 1, i32(u.gridSize.y) - 1);
  return textureLoad(texB, clamp(p, vec2<i32>(0), maxI), 0);
}

fn loadClampedC(p: vec2<i32>) -> vec4<f32> {
  let maxI = vec2<i32>(i32(u.gridSize.x) - 1, i32(u.gridSize.y) - 1);
  return textureLoad(texC, clamp(p, vec2<i32>(0), maxI), 0);
}

fn sampleBicubicA(uv: vec2<f32>) -> vec4<f32> {
  let g = uv * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let wx = cubicWeight(f.x);
  let wy = cubicWeight(f.y);
  var acc = vec4<f32>(0.0);
  for (var j = -1; j <= 2; j++) {
    let wyj = wy[j + 1];
    let row =
      loadClampedA(p0 + vec2<i32>(-1, j)) * wx.x +
      loadClampedA(p0 + vec2<i32>( 0, j)) * wx.y +
      loadClampedA(p0 + vec2<i32>( 1, j)) * wx.z +
      loadClampedA(p0 + vec2<i32>( 2, j)) * wx.w;
    acc += row * wyj;
  }
  return acc;
}

fn sampleBicubicB(uv: vec2<f32>) -> vec4<f32> {
  let g = uv * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let wx = cubicWeight(f.x);
  let wy = cubicWeight(f.y);
  var acc = vec4<f32>(0.0);
  for (var j = -1; j <= 2; j++) {
    let wyj = wy[j + 1];
    let row =
      loadClampedB(p0 + vec2<i32>(-1, j)) * wx.x +
      loadClampedB(p0 + vec2<i32>( 0, j)) * wx.y +
      loadClampedB(p0 + vec2<i32>( 1, j)) * wx.z +
      loadClampedB(p0 + vec2<i32>( 2, j)) * wx.w;
    acc += row * wyj;
  }
  return clamp(acc, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn sampleBilinearB(uv: vec2<f32>) -> vec4<f32> {
  let g = uv * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let c00 = loadClampedB(p0);
  let c10 = loadClampedB(p0 + vec2<i32>(1, 0));
  let c01 = loadClampedB(p0 + vec2<i32>(0, 1));
  let c11 = loadClampedB(p0 + vec2<i32>(1, 1));
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sampleBilinearA(uv: vec2<f32>) -> vec4<f32> {
  let g = uv * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let c00 = loadClampedA(p0);
  let c10 = loadClampedA(p0 + vec2<i32>(1, 0));
  let c01 = loadClampedA(p0 + vec2<i32>(0, 1));
  let c11 = loadClampedA(p0 + vec2<i32>(1, 1));
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sampleBilinearC(uv: vec2<f32>) -> vec4<f32> {
  let g = uv * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let c00 = loadClampedC(p0);
  let c10 = loadClampedC(p0 + vec2<i32>(1, 0));
  let c01 = loadClampedC(p0 + vec2<i32>(0, 1));
  let c11 = loadClampedC(p0 + vec2<i32>(1, 1));
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn loadIndoor(p: vec2<i32>) -> f32 {
  let maxI = vec2<i32>(i32(u.gridSize.x) - 1, i32(u.gridSize.y) - 1);
  return select(0.0, 1.0, textureLoad(indoorTex, clamp(p, vec2<i32>(0), maxI), 0).x > 0.001);
}

fn sampleBilinearIndoor(uv: vec2<f32>) -> f32 {
  let g = uv * u.gridSize - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(g));
  let f = fract(g);
  let i00 = loadIndoor(p0);
  let i10 = loadIndoor(p0 + vec2<i32>(1, 0));
  let i01 = loadIndoor(p0 + vec2<i32>(0, 1));
  let i11 = loadIndoor(p0 + vec2<i32>(1, 1));
  return mix(mix(i00, i10, f.x), mix(i01, i11, f.x), f.y);
}

// Perceptual Inferno-FLIR scientific thermal palette (opaque studio mode)
fn flirPalette(t: f32) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  let c0 = vec3<f32>(0.05, 0.04, 0.18);
  let c1 = vec3<f32>(0.22, 0.10, 0.54);
  let c2 = vec3<f32>(0.68, 0.15, 0.45);
  let c3 = vec3<f32>(0.94, 0.44, 0.14);
  let c4 = vec3<f32>(0.99, 0.84, 0.25);
  let c5 = vec3<f32>(0.99, 0.99, 0.88);
  if (x < 0.2) { return mix(c0, c1, x / 0.2); }
  if (x < 0.42) { return mix(c1, c2, (x - 0.2) / 0.22); }
  if (x < 0.65) { return mix(c2, c3, (x - 0.42) / 0.23); }
  if (x < 0.86) { return mix(c3, c4, (x - 0.65) / 0.21); }
  return mix(c4, c5, (x - 0.86) / 0.14);
}

// High-chroma Plush-Comic-calibrated thermal palette for backdropMode (crisp cold cyan <-> blazing coral-gold!)
fn backdropThermalPalette(t: f32) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  let c0 = vec3<f32>(0.05, 0.48, 1.00); // vivid cold royal-cyan
  let c1 = vec3<f32>(0.16, 0.84, 1.00); // electric icy cyan
  let c2 = vec3<f32>(0.90, 0.96, 0.97); // clean neutral frost-white
  let c3 = vec3<f32>(1.00, 0.68, 0.14); // blazing sun-amber
  let c4 = vec3<f32>(0.98, 0.18, 0.34); // vivid hot coral-crimson
  let c5 = vec3<f32>(1.00, 0.96, 0.54); // luminous peak heat
  if (x < 0.24) { return mix(c0, c1, x / 0.24); }
  if (x < 0.46) { return mix(c1, c2, (x - 0.24) / 0.22); }
  if (x < 0.68) { return mix(c2, c3, (x - 0.46) / 0.22); }
  if (x < 0.88) { return mix(c3, c4, (x - 0.68) / 0.20); }
  return mix(c4, c5, (x - 0.88) / 0.12);
}

fn studioTempPalette(t: f32, darkBg: bool) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  if (darkBg) {
    let c0 = vec3<f32>(0.07, 0.28, 0.62);
    let c1 = vec3<f32>(0.06, 0.48, 0.60);
    let c2 = vec3<f32>(0.12, 0.22, 0.29);
    let c3 = vec3<f32>(0.68, 0.32, 0.12);
    let c4 = vec3<f32>(0.90, 0.22, 0.20);
    if (x < 0.28) { return mix(c0, c1, x / 0.28); }
    if (x < 0.52) { return mix(c1, c2, (x - 0.28) / 0.24); }
    if (x < 0.76) { return mix(c2, c3, (x - 0.52) / 0.24); }
    return mix(c3, c4, (x - 0.76) / 0.24);
  } else {
    let c0 = vec3<f32>(0.68, 0.87, 0.99);
    let c1 = vec3<f32>(0.80, 0.94, 0.95);
    let c2 = vec3<f32>(0.96, 0.96, 0.98);
    let c3 = vec3<f32>(0.99, 0.86, 0.72);
    let c4 = vec3<f32>(0.98, 0.67, 0.58);
    if (x < 0.28) { return mix(c0, c1, x / 0.28); }
    if (x < 0.52) { return mix(c1, c2, (x - 0.28) / 0.24); }
    if (x < 0.76) { return mix(c2, c3, (x - 0.52) / 0.24); }
    return mix(c3, c4, (x - 0.76) / 0.24);
  }
}

fn humidityPalette(rh: f32, darkBg: bool) -> vec3<f32> {
  let x = clamp(rh, 0.0, 1.0);
  if (darkBg) {
    // Cool airy cyan-vapor -> bright mist blue -> soft periwinkle-violet (reads as humid steam, never red fire/carpet!)
    let c0 = vec3<f32>(0.12, 0.44, 0.62);
    let c1 = vec3<f32>(0.18, 0.62, 0.86);
    let c2 = vec3<f32>(0.34, 0.78, 0.98);
    let c3 = vec3<f32>(0.54, 0.68, 0.98);
    let c4 = vec3<f32>(0.76, 0.82, 1.00);
    if (x < 0.28) { return mix(c0, c1, x / 0.28); }
    if (x < 0.55) { return mix(c1, c2, (x - 0.28) / 0.27); }
    if (x < 0.80) { return mix(c2, c3, (x - 0.55) / 0.25); }
    return mix(c3, c4, (x - 0.80) / 0.20);
  } else {
    let c0 = vec3<f32>(0.97, 0.93, 0.86);
    let c1 = vec3<f32>(0.93, 0.96, 0.98);
    let c2 = vec3<f32>(0.72, 0.89, 0.98);
    let c3 = vec3<f32>(0.36, 0.71, 0.94);
    let c4 = vec3<f32>(0.42, 0.34, 0.82);
    if (x < 0.28) { return mix(c0, c1, x / 0.28); }
    if (x < 0.55) { return mix(c1, c2, (x - 0.28) / 0.27); }
    if (x < 0.80) { return mix(c2, c3, (x - 0.55) / 0.25); }
    return mix(c3, c4, (x - 0.80) / 0.20);
  }
}

fn airflowPalette(speedNorm: f32, darkBg: bool) -> vec3<f32> {
  let x = clamp(speedNorm, 0.0, 1.0);
  if (darkBg) {
    let c0 = vec3<f32>(0.05, 0.07, 0.11);
    let c1 = vec3<f32>(0.07, 0.22, 0.36);
    let c2 = vec3<f32>(0.06, 0.52, 0.68);
    let c3 = vec3<f32>(0.94, 0.72, 0.22);
    let c4 = vec3<f32>(0.96, 0.28, 0.44);
    if (x < 0.25) { return mix(c0, c1, x / 0.25); }
    if (x < 0.55) { return mix(c1, c2, (x - 0.25) / 0.30); }
    if (x < 0.82) { return mix(c2, c3, (x - 0.55) / 0.27); }
    return mix(c3, c4, (x - 0.82) / 0.18);
  } else {
    let c0 = vec3<f32>(0.97, 0.97, 0.98);
    let c1 = vec3<f32>(0.85, 0.93, 0.98);
    let c2 = vec3<f32>(0.54, 0.80, 0.94);
    let c3 = vec3<f32>(0.98, 0.78, 0.34);
    let c4 = vec3<f32>(0.90, 0.26, 0.44);
    if (x < 0.25) { return mix(c0, c1, x / 0.25); }
    if (x < 0.55) { return mix(c1, c2, (x - 0.25) / 0.30); }
    if (x < 0.82) { return mix(c2, c3, (x - 0.55) / 0.27); }
    return mix(c3, c4, (x - 0.82) / 0.18);
  }
}

fn contourLine(val: f32, stepSize: f32, fwVal: f32, thickPx: f32) -> f32 {
  let scaled = val / stepSize;
  let fw = max(fwVal / stepSize, 1e-4);
  let dist = abs(fract(scaled - 0.5) - 0.5) / fw;
  return 1.0 - smoothstep(0.45 * thickPx, 1.15 * thickPx, dist);
}

fn hash21(p: vec2<f32>) -> f32 {
  let h = dot(p, vec2<f32>(127.1, 311.7));
  return fract(sin(h) * 43758.5453123);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    hash21(p),
    hash21(p + vec2<f32>(37.2, 17.9))
  );
}

fn valueNoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u2 = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u2.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u2.x),
    u2.y
  );
}

// Low-frequency coherent 8-tap GPU Line Integral Convolution along velocity field
// Macro scale (>= 10px wide at 1080p) so it survives H.264/HEVC cleanly with zero static noise
fn macroLIC(uv: vec2<f32>, vel: vec2<f32>) -> f32 {
  let spd = length(vel);
  if (spd < 0.08) {
    return 0.5;
  }
  let dir = vel / spd;
  let gridAspect = u.gridSize.y / max(u.gridSize.x, 1.0);
  let stepUv = vec2<f32>(0.0042, 0.0042 * (u.gridSize.x / max(u.gridSize.y, 1.0)));
  let baseFreq = vec2<f32>(18.0, 18.0 * gridAspect);
  var acc = 0.0;
  var pos = uv;
  var pBack = uv;
  for (var k = 0; k < 4; k++) {
    let vF = sampleBilinearA(pos).xy;
    let sF = length(vF);
    let dF = select(dir, vF / max(sF, 1e-4), sF > 0.05);
    pos += dF * stepUv;
    let vB = sampleBilinearA(pBack).xy;
    let sB = length(vB);
    let dB = select(dir, vB / max(sB, 1e-4), sB > 0.05);
    pBack -= dB * stepUv;
    let phase = vec2<f32>(u.time * 0.22, u.time * 0.14);
    acc += valueNoise(pos * baseFreq - phase) + valueNoise(pBack * baseFreq - phase);
  }
  return acc * 0.125;
}

// Organic two-scale phone-legible Plush Comic wall condensation droplets, frost rim & stagnant mold-risk seam
// Strictly wall-boundary locked (driven by Rust wetness on wall_dist 1..2 -- zero floating mid-air dots!)
fn condensationOverlay(
  uv: vec2<f32>,
  wet: f32,
  stag: f32,
  temp: f32,
  darkBg: bool
) -> vec4<f32> {
  let amt = clamp(wet * 1.45 * u.fxCondensation, 0.0, 1.0);
  if (amt < 0.14) {
    return vec4<f32>(0.0);
  }
  let gridAspect = u.gridSize.y / max(u.gridSize.x, 1.0);
  let isFrost = temp <= 4.0;
  if (isFrost) {
    let crystal = valueNoise(uv * vec2<f32>(32.0, 32.0 * gridAspect)) * 0.65 + valueNoise(uv * vec2<f32>(58.0, 58.0 * gridAspect)) * 0.35;
    let frostMask = smoothstep(0.18, 0.76, amt * (0.68 + 0.55 * crystal));
    let frostCol = mix(vec3<f32>(0.76, 0.94, 1.0), vec3<f32>(0.98, 0.99, 1.0), crystal);
    return vec4<f32>(frostCol, frostMask * 0.74);
  }

  // Soft frosted mist band hugging the cold glass/wall edge + organic mold-risk tint in stagnant corners
  let organicNoise = valueNoise(uv * vec2<f32>(24.0, 24.0 * gridAspect));
  let mistBand = smoothstep(0.14, 0.72, amt) * (0.34 + 0.18 * organicNoise);
  let moldCorner = smoothstep(0.24, 0.68, wet) * smoothstep(0.18, 0.62, stag) * smoothstep(0.95, 1.35, u.fxCondensation);
  let baseMistCol = select(vec3<f32>(0.74, 0.90, 0.98), vec3<f32>(0.62, 0.88, 0.98), darkBg);
  let moldCol = vec3<f32>(0.18, 0.42, 0.28); // unmistakable damp emerald-olive corner creep
  var col = mix(baseMistCol, moldCol, moldCorner * 0.75);
  var a = clamp(mistBand + moldCorner * 0.34, 0.0, 0.68);

  // Two-scale organic jittered water droplets (hero 14-20px + companion 8-12px beads, zero mechanical grid!)
  let inkCol = vec3<f32>(0.169, 0.102, 0.063);
  for (var layer = 0; layer < 2; layer++) {
    let spacing = select(21.0, 13.5, layer == 1);
    let cellScale = max(u.canvasSize / vec2<f32>(spacing, spacing), vec2<f32>(26.0, 16.0));
    let shift = select(vec2<f32>(0.0, 0.0), vec2<f32>(11.3, 7.7), layer == 1);
    let p = uv * cellScale + shift;
    let ip = floor(p);
    let fp = fract(p);
    let rnd = hash22(ip + vec2<f32>(f32(layer) * 19.1, 3.7));
    // Randomly skip ~42% of cells so beads cluster organically instead of forming a regular grid!
    let keep = step(select(0.36, 0.48, layer == 1), hash21(ip + vec2<f32>(5.3, f32(layer) * 29.0)));
    let center = vec2<f32>(0.22, 0.22) + rnd * 0.56;
    let dVec = fp - center;
    let dist = length(dVec);
    let rad = (0.16 + 0.20 * hash21(ip + vec2<f32>(13.7, 9.1))) * smoothstep(0.16, 0.68, amt) * keep;
    let fill = 1.0 - smoothstep(rad * 0.68, rad, dist);
    let rim = (1.0 - smoothstep(rad * 0.82, rad * 1.18, dist)) * (1.0 - fill);
    let spec = 1.0 - smoothstep(0.0, max(rad * 0.42, 0.01), length(dVec - vec2<f32>(-rad * 0.28, -rad * 0.28)));
    let beadBody = mix(vec3<f32>(0.58, 0.88, 1.0), vec3<f32>(0.98, 0.99, 1.0), spec * 0.88);
    if (rim > 0.01) {
      let ra = rim * 0.62 * smoothstep(0.16, 0.52, amt);
      col = mix(col, inkCol, clamp(ra / max(a + ra, 1e-4), 0.0, 1.0));
      a = clamp(a + ra * (1.0 - a), 0.0, 0.88);
    }
    if (fill > 0.01) {
      let ba = fill * 0.84 * smoothstep(0.16, 0.52, amt);
      col = mix(col, beadBody, clamp(ba / max(a + ba, 1e-4), 0.0, 1.0));
      a = clamp(a + ba * (1.0 - a), 0.0, 0.92);
    }
  }
  return vec4<f32>(col, a);
}

// Evaluate any single visualization mode cleanly (supports single-pass X-Ray Scanner Wipe)
fn evalView(
  mode: u32,
  uv: vec2<f32>,
  fa: vec4<f32>,
  fb: vec4<f32>,
  fc: vec4<f32>,
  gradT: vec2<f32>,
  gradSmoke: vec2<f32>,
  fwPack: vec4<f32>,
  darkBg: bool,
  isBackdrop: bool
) -> LayerResult {
  var res: LayerResult;
  res.rgb = vec3<f32>(0.0);
  res.glazeA = 0.0;
  res.trailWeight = 1.0;
  res.opaqueBackdrop = 0.0;
  res.surfaceFxRgb = vec3<f32>(0.0);
  res.surfaceFxA = 0.0;

  if (mode == 5u) {
    // 'raw' mode: clean untouched Plush Comic illustration (ideal 0:00 -> 0:02 X-Ray reveal base)
    res.rgb = select(vec3<f32>(0.97, 0.97, 0.98), vec3<f32>(0.09, 0.10, 0.14), darkBg);
    res.glazeA = 0.0;
    res.trailWeight = 0.0;
    return res;
  }

  let vel = fa.xy;
  let speed = length(vel);
  let temp = fa.z;
  let rh = clamp(fa.w, 0.0, 1.0);
  let solid = fb.x;
  let floorHeat = fb.y;
  let dewRisk = fb.z;
  let smoke = clamp(fb.w, 0.0, 1.0);
  let pNorm = fc.x;
  let curlNorm = fc.y;
  let wet = fc.z;
  let stag = fc.w;

  let tNorm = clamp((temp - u.tempMin) / max(u.tempMax - u.tempMin, 1.0), 0.0, 1.0);
  let maxFlowRef = max(3.5, u.windSpeed * 1.15);
  let speedNorm = clamp(speed / maxFlowRef, 0.0, 1.0);
  let tempSpan = max(u.tempMax - u.tempMin, 4.0);
  let ambientDiff = abs(temp - u.outdoorTemp);
  let ambientDelta = clamp(ambientDiff / (tempSpan * 0.45), 0.0, 1.0);
  let extremeThermal = max(smoothstep(0.56, 0.96, tNorm), smoothstep(0.42, 0.06, tNorm));
  let isoThick = select(1.15, 2.25, isBackdrop);

  var col = vec3<f32>(0.0);

  if (mode == 0u) {
    // Flow + Temp (Composite): studio thermal wash + backlit cel-tinted volumetric smoke + Schlieren thermal-front sheen
    col = studioTempPalette(tNorm, darkBg);

    // Subtle localized Schlieren optical density-edge sheen along steep thermal fronts
    let gTMag = length(gradT);
    let schEdge = smoothstep(0.9, 4.2, gTMag) * clamp(u.fxSchlieren, 0.0, 1.5) * (1.0 - smoothstep(0.25, 0.55, solid));
    if (schEdge > 0.01 && !isBackdrop) {
      let edgeCol = select(vec3<f32>(0.24, 0.20, 0.28), vec3<f32>(0.92, 0.96, 1.0), darkBg);
      col = mix(col, edgeCol, schEdge * select(0.20, 0.26, darkBg));
    }

    // Gentle isotherms every 2°C (softened in backdrop mode so comic ink stays dominant)
    let iso = contourLine(temp, 2.0, fwPack.x, isoThick) * u.contourStrength * select(0.22, 0.11, isBackdrop);
    let isoCol = select(vec3<f32>(0.24, 0.20, 0.26), vec3<f32>(0.88, 0.94, 1.0), darkBg);
    col = mix(col, isoCol, iso);

    let activeZone = max(ambientDelta, max(smoke * 0.85, max(floorHeat * 0.65, speedNorm * 0.55)));
    res.glazeA = mix(0.06, 0.23, smoothstep(0.10, 0.65, activeZone));
    res.trailWeight = 1.0;
  } else if (mode == 1u) {
    // Thermal IR: vivid high-chroma cyan<->coral over desaturated/ink-preserved Plush Comic art, Inferno-FLIR in studio
    if (isBackdrop) {
      col = backdropThermalPalette(tNorm);
      let isoMajor = contourLine(temp, 3.5, fwPack.x, 2.2) * u.contourStrength * 0.30;
      col = mix(col, vec3<f32>(1.0, 0.99, 0.94), isoMajor);
      // Unmistakable Thermal Camera punch inside wipe & loupe while keeping characters & furniture crisp!
      let activeZone = max(ambientDelta, max(smoke * 0.85, floorHeat * 0.7));
      res.glazeA = mix(0.32, 0.46, smoothstep(0.04, 0.65, activeZone + 0.32 * extremeThermal));
      res.opaqueBackdrop = 0.85;
      res.trailWeight = 0.72;
    } else {
      col = flirPalette(tNorm);
      let isoMinor = contourLine(temp, 1.5, fwPack.x, 1.1) * u.contourStrength * 0.20;
      let isoMajor = contourLine(temp, 6.0, fwPack.x, 1.3) * u.contourStrength * 0.44;
      col = mix(col, vec3<f32>(1.0, 0.98, 0.94), max(isoMinor, isoMajor));
      // FLIR MSX crisp structural edge relief without shifting interior FLIR hue
      let texel = 1.0 / u.gridSize;
      let gxS = sampleBilinearB(uv + vec2<f32>(texel.x, 0.0)).x - sampleBilinearB(uv - vec2<f32>(texel.x, 0.0)).x;
      let gyS = sampleBilinearB(uv + vec2<f32>(0.0, texel.y)).x - sampleBilinearB(uv - vec2<f32>(0.0, texel.y)).x;
      let msxEdge = smoothstep(0.12, 0.45, length(vec2<f32>(gxS, gyS)));
      col = mix(col, vec3<f32>(1.0, 0.98, 0.92), msxEdge * 0.32);
      res.glazeA = 0.28;
      res.trailWeight = 0.20;
    }
  } else if (mode == 2u) {
    // Airflow: macro velocity-aligned LIC + pressure cushion/suction rim + wall-damped free-eddy glow
    col = airflowPalette(speedNorm, darkBg);

    // Macro LIC streamlines (clean on Light/Tunnel, attenuated on Plush Comic backdrops)
    let lic = macroLIC(uv, vel);
    let licStrength = select(0.11, 0.03, isBackdrop);
    let licBoost = (lic - 0.5) * smoothstep(0.10, 1.1, speed) * licStrength;
    col = clamp(col + vec3<f32>(licBoost), vec3<f32>(0.0), vec3<f32>(1.0));

    // Pressure cushion (localized nose amber-gold) vs low-pressure suction wake (electric cyan) -- strictly high-contrast peaks!
    let pFx = clamp(u.fxPressureRim, 0.0, 1.5);
    if (pFx > 0.01) {
      let hiP = smoothstep(0.38, 0.88, pNorm) * pFx;
      let loP = smoothstep(0.34, 0.86, -pNorm) * pFx;
      let hiCol = vec3<f32>(1.0, 0.54, 0.14); // vivid nose stagnation amber-coral
      let loCol = select(vec3<f32>(0.18, 0.42, 0.96), vec3<f32>(0.16, 0.68, 1.0), darkBg || isBackdrop);
      col = mix(col, hiCol, clamp(hiP * 0.56, 0.0, 0.68));
      col = mix(col, loCol, clamp(loP * 0.50, 0.0, 0.62));
      if (isBackdrop && (hiP > 0.04 || loP > 0.04)) {
        let pCol = select(loCol, hiCol, hiP >= loP);
        let pA = clamp(max(hiP, loP) * 0.42, 0.0, 0.48);
        res.surfaceFxRgb = mix(res.surfaceFxRgb, pCol, pA / max(res.surfaceFxA + pA, 1e-4));
        res.surfaceFxA = clamp(res.surfaceFxA + pA * (1.0 - res.surfaceFxA), 0.0, 0.78);
      }
    }

    // Wall-damped free-eddy vorticity glow (only true rotating eddies away from straight walls)
    let vFx = clamp(u.fxVortexGlow, 0.0, 1.5);
    if (vFx > 0.01) {
      let eddy = smoothstep(0.13, 0.62, abs(curlNorm)) * vFx;
      let eddyCol = select(vec3<f32>(0.83, 0.20, 0.42), vec3<f32>(1.0, 0.42, 0.72), darkBg || isBackdrop);
      col = mix(col, eddyCol, clamp(eddy * 0.44, 0.0, 0.56));
      if (isBackdrop && eddy > 0.08) {
        let eA = clamp(eddy * 0.36, 0.0, 0.44);
        res.surfaceFxRgb = mix(res.surfaceFxRgb, eddyCol, eA / max(res.surfaceFxA + eA, 1e-4));
        res.surfaceFxA = clamp(res.surfaceFxA + eA * (1.0 - res.surfaceFxA), 0.0, 0.78);
      }
    }

    let isoV = contourLine(speed, 0.75, fwPack.y, isoThick) * u.contourStrength * select(0.22, 0.10, isBackdrop);
    col = mix(col, select(vec3<f32>(0.15, 0.22, 0.32), vec3<f32>(0.9, 0.96, 1.0), darkBg), isoV);
    res.glazeA = mix(0.04, 0.24, max(pow(speedNorm, 0.75), max(abs(pNorm) * 0.55 * pFx, abs(curlNorm) * 0.50 * vFx)));
    res.trailWeight = 1.0;
  } else if (mode == 3u) {
    // Humidity & Dew Point: airy cool vapor wash + organic wall-locked droplets/frost + visible stagnant pockets
    let humDark = darkBg || isBackdrop;
    col = humidityPalette(rh, humDark);
    let isoH = contourLine(rh * 100.0, 10.0, fwPack.z, isoThick) * u.contourStrength * select(0.26, 0.12, isBackdrop);
    col = mix(col, select(vec3<f32>(0.12, 0.26, 0.44), vec3<f32>(0.88, 0.97, 1.0), humDark), isoH);

    // Organic wall-locked condensation droplets, frost & corner mold creep
    let cond = condensationOverlay(uv, wet, stag, temp, humDark);
    if (cond.a > 0.005) {
      res.surfaceFxRgb = cond.rgb;
      res.surfaceFxA = cond.a;
      if (!isBackdrop) {
        col = mix(col, cond.rgb, cond.a);
      }
    }
    res.glazeA = mix(0.06, 0.21, smoothstep(0.54, 0.96, rh));
    res.trailWeight = 0.80;
  } else {
    // Thermal Comfort (PMV) + Indoor Stagnant Dead-Air Haze
    let draftCool = 2.2 * (clamp(speed, 0.0, 4.0) / (0.65 + clamp(speed, 0.0, 4.0)));
    let humidHeat = select(0.0, max(rh * 100.0 - 50.0, 0.0) * 0.035 * min((temp - 20.0) / 10.0, 1.5), temp > 20.0);
    let effT = temp - draftCool + humidHeat;
    let signedC = clamp((effT - 21.5) / 8.0, -1.0, 1.0);
    let coldCol = select(vec3<f32>(0.42, 0.72, 0.98), vec3<f32>(0.16, 0.48, 0.92), darkBg);
    let idealCol = select(vec3<f32>(0.62, 0.91, 0.76), vec3<f32>(0.12, 0.62, 0.42), darkBg);
    let hotCol = select(vec3<f32>(0.98, 0.52, 0.44), vec3<f32>(0.92, 0.26, 0.22), darkBg);
    if (signedC < 0.0) {
      col = mix(idealCol, coldCol, -signedC);
    } else {
      col = mix(idealCol, hotCol, signedC);
    }
    let isoC = contourLine(effT, 2.0, fwPack.w, isoThick) * u.contourStrength * select(0.20, 0.11, isBackdrop);
    col = mix(col, select(vec3<f32>(0.15, 0.22, 0.18), vec3<f32>(0.92, 0.98, 0.95), darkBg), isoC);
    res.glazeA = mix(0.08, 0.24, max(abs(signedC) * 0.7, stag * 0.6));
    res.trailWeight = 0.85;
  }

  // Calm radiant floor shimmer (<= 12 cycles, low contrast <= 0.07 — zero moiré!)
  if (floorHeat > 0.02 && mode != 1u && solid < 0.35) {
    let calmWave = 0.5 + 0.5 * sin((uv.x + uv.y) * 12.0 - u.time * 1.1);
    let glow = floorHeat * (0.14 + 0.06 * calmWave);
    col = mix(col, vec3<f32>(1.0, 0.56, 0.20), glow);
  }

  // Backlit Cel-Tinted Volumetric Smoke Plumes (crisp laser-sheet F1 smoke bands in aero_rake + curling wand plumes)
  let smokeFx = clamp(u.fxSmokePlume, 0.0, 1.5);
  if (smoke > 0.012 && smokeFx > 0.01 && (mode == 0u || mode == 2u)) {
    let lightDir = normalize(vec2<f32>(-0.6, -0.8));
    let rimLight = clamp(dot(gradSmoke, lightDir) * 4.5, -0.35, 0.72);
    let coolTint = select(vec3<f32>(0.76, 0.92, 0.99), vec3<f32>(0.38, 0.90, 1.0), darkBg || isBackdrop);
    let warmTint = select(vec3<f32>(0.99, 0.88, 0.72), vec3<f32>(1.0, 0.84, 0.36), darkBg || isBackdrop);
    let neutralTint = select(vec3<f32>(0.97, 0.98, 1.0), vec3<f32>(0.90, 0.97, 1.0), darkBg || isBackdrop);
    let smokeBase = select(
      mix(mix(coolTint, neutralTint, smoothstep(0.15, 0.5, tNorm)), warmTint, smoothstep(0.55, 0.9, tNorm)),
      mix(vec3<f32>(0.74, 0.95, 1.0), vec3<f32>(1.0, 0.99, 0.94), smoothstep(0.25, 0.85, smoke)),
      mode == 2u
    );
    let litSmoke = clamp(smokeBase * (0.88 + rimLight * 0.42), vec3<f32>(0.0), vec3<f32>(1.0));
    let plumeEdge = smoothstep(0.14, 0.28, smoke) * (1.0 - smoothstep(0.28, 0.48, smoke));
    let celCol = mix(litSmoke, vec3<f32>(0.169, 0.102, 0.063), select(0.0, plumeEdge * 0.30, isBackdrop));
    let sAlpha = clamp(smoothstep(0.015, 0.72, smoke) * smokeFx * select(0.64, select(0.66, 0.84, mode == 2u), isBackdrop), 0.0, 0.84);
    if (isBackdrop) {
      res.surfaceFxRgb = mix(res.surfaceFxRgb, celCol, sAlpha / max(res.surfaceFxA + sAlpha, 1e-4));
      res.surfaceFxA = clamp(res.surfaceFxA + sAlpha * (1.0 - res.surfaceFxA), 0.0, 0.86);
    } else {
      col = mix(col, celCol, sAlpha);
    }
  }

  // Indoor Stagnant Dead-Air Pocket Haze (strictly indoor-gated in Rust; clearly marks trapped stale corners!)
  let dzFx = clamp(u.fxDeadZone, 0.0, 1.5);
  let dzModeWeight = select(
    select(0.0, 0.75, mode == 0u && dzFx > 0.75),
    1.0,
    mode == 3u || mode == 4u
  );
  if (stag > 0.28 && dzFx > 0.01 && dzModeWeight > 0.01 && solid < 0.35) {
    let stagMask = smoothstep(0.30, 0.84, stag) * dzModeWeight;
    let stagAspect = u.gridSize.y / max(u.gridSize.x, 1.0);
    let drift = valueNoise(uv * vec2<f32>(9.6, 9.6 * stagAspect) + vec2<f32>(u.time * 0.04, -u.time * 0.03));
    let hazeA = clamp(stagMask * dzFx * (0.18 + 0.10 * drift), 0.0, 0.32);
    // Soft pale-lavender/stale-mist veil so stagnant corners read clearly against dark plum wood/tile
    let hazeCol = select(vec3<f32>(0.68, 0.62, 0.52), vec3<f32>(0.76, 0.70, 0.82), darkBg || isBackdrop);
    if (isBackdrop) {
      res.surfaceFxRgb = mix(res.surfaceFxRgb, hazeCol, hazeA / max(res.surfaceFxA + hazeA, 1e-4));
      res.surfaceFxA = clamp(res.surfaceFxA + hazeA * (1.0 - res.surfaceFxA), 0.0, 0.74);
    } else {
      col = mix(col, hazeCol, hazeA);
    }
  }

  // Allow surface condensation to also appear in Composite when explicitly boosted (e.g. mold_bloom preset)
  if (mode == 0u && u.fxCondensation > 1.05 && wet > 0.14) {
    let cond = condensationOverlay(uv, wet, stag, temp, darkBg || isBackdrop);
    if (cond.a > 0.005) {
      if (isBackdrop) {
        res.surfaceFxRgb = mix(res.surfaceFxRgb, cond.rgb, cond.a / max(res.surfaceFxA + cond.a, 1e-4));
        res.surfaceFxA = clamp(res.surfaceFxA + cond.a * (1.0 - res.surfaceFxA), 0.0, 0.84);
      } else {
        col = mix(col, cond.rgb, cond.a);
      }
    }
  }

  res.rgb = col;
  return res;
}

// Compute wipe mask [0 = primary, 1 = secondary] and distance in pixels to scanner edge
fn computeWipe(uv: vec2<f32>) -> vec2<f32> {
  if (u.wipeMode == 0u) {
    return vec2<f32>(0.0, 9999.0);
  }
  let aspect = u.canvasSize.x / max(u.canvasSize.y, 1.0);
  if (u.wipeMode == 1u) {
    // Curtain wipe at wipeAngle
    let dir = vec2<f32>(cos(u.wipeAngle), sin(u.wipeAngle));
    let proj = dot(uv - vec2<f32>(0.5), dir) + 0.5;
    let dUv = u.wipeProgress - proj;
    let dPx = dUv * min(u.canvasSize.x, u.canvasSize.y);
    let mask = smoothstep(-1.5, 1.5, dPx);
    return vec2<f32>(mask, abs(dPx));
  } else if (u.wipeMode == 2u) {
    // Circular X-Ray Loupe centered at wipeCenter with wipeRadius
    let delta = (uv - u.wipeCenter) * vec2<f32>(aspect, 1.0);
    let dist = length(delta);
    let rad = u.wipeRadius * clamp(u.wipeProgress, 0.0, 1.0);
    let dPx = (rad - dist) * u.canvasSize.y;
    let mask = smoothstep(-1.5, 1.5, dPx);
    return vec2<f32>(mask, abs(dPx));
  } else {
    // Radial iris expanding out of wipeCenter across entire frame
    let delta = (uv - u.wipeCenter) * vec2<f32>(aspect, 1.0);
    let dist = length(delta);
    let maxR = length(vec2<f32>(aspect, 1.0));
    let rad = maxR * clamp(u.wipeProgress, 0.0, 1.0);
    let dPx = (rad - dist) * u.canvasSize.y;
    let mask = smoothstep(-1.5, 1.5, dPx);
    return vec2<f32>(mask, abs(dPx));
  }
}

@fragment
fn fs_comp(in: VSOut) -> @location(0) vec4<f32> {
  // Native-resolution GPU camera zoom/pan (1.0, 0.5, 0.5 = identity)
  let zoom = max(u.camera.x, 1.0);
  let uv = clamp((in.uv - vec2<f32>(0.5)) / zoom + vec2<f32>(u.camera.y, u.camera.z), vec2<f32>(0.0), vec2<f32>(1.0));

  let fa = sampleBicubicA(uv);
  let fb = sampleBicubicB(uv);
  let fc = sampleBilinearC(uv);
  let trail = textureSampleLevel(trailTex, linearSampler, uv, 0.0);

  let solid = fb.x;
  let speed = length(fa.xy);
  let temp = fa.z;
  let rh = clamp(fa.w, 0.0, 1.0);
  // Precompute all screen-space derivatives in 100% uniform control flow (WGSL requirement!)
  let draftCoolU = 2.2 * (clamp(speed, 0.0, 4.0) / (0.65 + clamp(speed, 0.0, 4.0)));
  let humidHeatU = select(0.0, max(rh * 100.0 - 50.0, 0.0) * 0.035 * min((temp - 20.0) / 10.0, 1.5), temp > 20.0);
  let effTU = temp - draftCoolU + humidHeatU;
  let fwPack = vec4<f32>(
    fwidth(temp),
    fwidth(speed),
    fwidth(rh * 100.0),
    fwidth(effTU)
  );
  let metersU = uv * vec2<f32>(u.domainWidthM, u.domainWidthM * (u.gridSize.y / u.gridSize.x));
  let fwMeters = max(fwidth(metersU), vec2<f32>(1e-4));

  let texel = 1.0 / u.gridSize;
  let gradT = vec2<f32>(
    sampleBilinearA(uv + vec2<f32>(texel.x, 0.0)).z - sampleBilinearA(uv - vec2<f32>(texel.x, 0.0)).z,
    sampleBilinearA(uv + vec2<f32>(0.0, texel.y)).z - sampleBilinearA(uv - vec2<f32>(0.0, texel.y)).z
  );
  let gradSmoke = vec2<f32>(
    sampleBilinearB(uv + vec2<f32>(texel.x, 0.0)).w - sampleBilinearB(uv - vec2<f32>(texel.x, 0.0)).w,
    sampleBilinearB(uv + vec2<f32>(0.0, texel.y)).w - sampleBilinearB(uv - vec2<f32>(0.0, texel.y)).w
  );

  let darkBg = u.theme != 0u;
  let isBackdrop = u.backdropMode > 0.5;
  let useInkCasing = (u.ribbonStyle == 1u) || (u.ribbonStyle == 0u && (isBackdrop || !darkBg));

  // Composite-pass 8-tap alpha-dilation #2B1A10 ink casing around luminous ribbons (zero trail mud!)
  var inkHalo = 0.0;
  if (useInkCasing && u.particleOpacity > 0.01 && solid < 0.45) {
    let off = (1.65 / zoom) / max(u.canvasSize, vec2<f32>(1.0));
    let a0 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>( off.x,  0.0), 0.0).a;
    let a1 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>(-off.x,  0.0), 0.0).a;
    let a2 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>( 0.0,  off.y), 0.0).a;
    let a3 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>( 0.0, -off.y), 0.0).a;
    let a4 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>( off.x * 0.72,  off.y * 0.72), 0.0).a;
    let a5 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>(-off.x * 0.72,  off.y * 0.72), 0.0).a;
    let a6 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>( off.x * 0.72, -off.y * 0.72), 0.0).a;
    let a7 = textureSampleLevel(trailTex, linearSampler, uv + vec2<f32>(-off.x * 0.72, -off.y * 0.72), 0.0).a;
    let maxNbr = max(max(max(a0, a1), max(a2, a3)), max(max(a4, a5), max(a6, a7)));
    inkHalo = clamp((maxNbr - trail.a * 0.75) * 1.45, 0.0, 1.0);
  }

  // Evaluate primary view and (when wipe active) secondary view in a single GPU pass
  let wipeInfo = computeWipe(uv);
  let tWipe = wipeInfo.x;
  let edgeDistPx = wipeInfo.y;

  let primary = evalView(u.viewMode, uv, fa, fb, fc, gradT, gradSmoke, fwPack, darkBg, isBackdrop);
  var layer = primary;
  if (u.wipeMode != 0u && tWipe > 0.001) {
    let secondary = evalView(u.secondaryViewMode, uv, fa, fb, fc, gradT, gradSmoke, fwPack, darkBg, isBackdrop);
    layer.rgb = mix(primary.rgb, secondary.rgb, tWipe);
    layer.glazeA = mix(primary.glazeA, secondary.glazeA, tWipe);
    layer.trailWeight = mix(primary.trailWeight, secondary.trailWeight, tWipe);
    layer.opaqueBackdrop = mix(primary.opaqueBackdrop, secondary.opaqueBackdrop, tWipe);
    layer.surfaceFxRgb = mix(primary.surfaceFxRgb, secondary.surfaceFxRgb, tWipe);
    layer.surfaceFxA = mix(primary.surfaceFxA, secondary.surfaceFxA, tWipe);
  }

  // Scanner wipe bar geometry (Plush Comic #2B1A10 border + #FFD23F sun-gold highlight, zero text)
  // Keep circular loupe ring visible even at progress == 1.0!
  let showWipeBar = u.wipeMode != 0u && u.wipeProgress > 0.005 && (u.wipeMode == 2u || u.wipeProgress < 0.995);
  let barInk = select(0.0, 1.0 - smoothstep(3.4, 4.8, edgeDistPx), showWipeBar);
  let barGold = select(0.0, 1.0 - smoothstep(1.5, 2.7, edgeDistPx), showWipeBar);
  let barCore = select(0.0, 1.0 - smoothstep(0.0, 1.0, edgeDistPx), showWipeBar);

  // Soft narrator radial focus spotlight dimming outside target region
  var spotDim = 0.0;
  if (u.focusSpot.w > 0.01) {
    let aspect = u.canvasSize.x / max(u.canvasSize.y, 1.0);
    let dSpot = length((uv - u.focusSpot.xy) * vec2<f32>(aspect, 1.0));
    spotDim = smoothstep(u.focusSpot.z * 0.65, u.focusSpot.z * 1.45, dSpot) * clamp(u.focusSpot.w, 0.0, 0.65);
  }

  // Backdrop mode: composite directly with uploaded Plush Comic backdropTex (or premultiplied fallback)
  if (isBackdrop) {
    let wallCov = smoothstep(0.45, 0.58, solid);
    let airMask = 1.0 - wallCov;
    // Strict indoor envelope masking when maskExterior is active (keeps snow/trees/night sky 100% spotless!)
    let indoorSmooth = sampleBilinearIndoor(uv);
    let extGate = select(1.0, smoothstep(0.22, 0.72, indoorSmooth), u.fxExtra.x > 0.5);
    let opacityScale = clamp(u.fieldOpacity / 0.22, 0.0, 2.5);
    let ambientDiff = abs(temp - u.outdoorTemp);
    let humDelta = select(0.0, smoothstep(0.05, 0.12, abs(rh - 0.68)), u.viewMode == 3u || u.secondaryViewMode == 3u);
    let indoorActivity = max(smoothstep(1.4, 3.2, ambientDiff), max(smoothstep(0.05, 0.20, speed), humDelta));
    let calmExtMask = select(1.0, indoorActivity, u.windSpeed < 0.5 && layer.opaqueBackdrop < 0.1);

    // Thermal IR gets higher chroma authority (<= 0.58) paired with cool-desaturated backdrop + #2B1A10 ink preservation
    let maxCap = mix(0.30, 0.58, layer.opaqueBackdrop);
    let effScale = mix(opacityScale, 1.0, layer.opaqueBackdrop * 0.75);
    let airA = clamp(layer.glazeA * effScale * calmExtMask * airMask * extGate, 0.0, maxCap);

    // Ribbon + #2B1A10 composite-pass ink halo
    let trailBoost = 1.22 * layer.trailWeight;
    let trailCap = 0.84 * max(layer.trailWeight, 0.0);
    let rawTA = trail.a * trailBoost;
    let tA = clamp(rawTA, 0.0, trailCap) * airMask * extGate;
    let tScale = select(1.0, tA / max(rawTA * airMask * extGate, 1e-4), rawTA * airMask * extGate > trailCap);
    let tRgb = clamp(trail.rgb * trailBoost * airMask * extGate * tScale, vec3<f32>(0.0), vec3<f32>(tA));
    let inkA = clamp(inkHalo * 0.60 * layer.trailWeight * airMask * extGate * (1.0 - tA), 0.0, 0.60);
    let inkCol = vec3<f32>(0.169, 0.102, 0.063);

    if (u.hasBackdropTex > 0.5) {
      // Localized slow long-wavelength Schlieren mirage refraction (<= 1.5px, gated to hot plumes & solid < 0.25)
      var bgUv = uv;
      if (u.fxSchlieren > 0.45 && solid < 0.25 && extGate > 0.1) {
        let gTMag = length(gradT);
        let hotPlume = smoothstep(1.4, 5.2, gTMag) * smoothstep(2.5, 9.0, abs(temp - u.outdoorTemp));
        let schAmt = clamp((u.fxSchlieren - 0.40) * 1.1, 0.0, 1.0) * hotPlume * extGate;
        let wave = sin(uv.y * 28.0 - u.time * 4.5 + uv.x * 11.0);
        let maxOff = (1.45 / zoom) / max(u.canvasSize, vec2<f32>(1.0));
        bgUv = clamp(uv + vec2<f32>(wave * maxOff.x, wave * 0.4 * maxOff.y) * schAmt, vec2<f32>(0.0), vec2<f32>(1.0));
      }

      let bgSample = textureSampleLevel(backdropTex, linearSampler, bgUv, 0.0).rgb;
      // Local 3x3 high-pass dark-ink edge detector (preserves thin #2B1A10 comic outlines without blacking dark furniture!)
      let bOff = (1.4 / zoom) / max(u.canvasSize, vec2<f32>(1.0));
      let lumaW = vec3<f32>(0.299, 0.587, 0.114);
      let lC = dot(bgSample, lumaW);
      let lAvg = 0.25 * (
        dot(textureSampleLevel(backdropTex, linearSampler, bgUv + vec2<f32>( bOff.x, 0.0), 0.0).rgb, lumaW) +
        dot(textureSampleLevel(backdropTex, linearSampler, bgUv + vec2<f32>(-bOff.x, 0.0), 0.0).rgb, lumaW) +
        dot(textureSampleLevel(backdropTex, linearSampler, bgUv + vec2<f32>(0.0,  bOff.y), 0.0).rgb, lumaW) +
        dot(textureSampleLevel(backdropTex, linearSampler, bgUv + vec2<f32>(0.0, -bOff.y), 0.0).rgb, lumaW)
      );
      let inkEdge = smoothstep(0.05, 0.22, lAvg - lC) * smoothstep(0.58, 0.16, lC);

      // Apply stage dim + focus spotlight, plus cool-desaturate underlying brick inside Thermal IR so colors POP!
      let dimFactor = 1.0 - clamp(u.backdropDim + spotDim, 0.0, 0.68);
      var baseBg = bgSample * dimFactor;
      if (layer.opaqueBackdrop > 0.01) {
        let coolMono = vec3<f32>(lC * 0.64, lC * 0.68, lC * 0.76) * dimFactor;
        baseBg = mix(baseBg, coolMono, layer.opaqueBackdrop * 0.62 * airMask * extGate);
      }
      var outCol = baseBg;

      // Composite field glaze cleanly over backdrop, preserving thin comic ink outlines
      let glazeEffective = airA * (1.0 - inkEdge * 0.76);
      outCol = mix(outCol, layer.rgb, glazeEffective);

      // Composite surface FX (backlit F1 smoke plumes, wall condensation/mold, pressure cushions, stagnant haze)
      let isCondActive = u.viewMode == 3u || u.secondaryViewMode == 3u || u.fxCondensation > 1.05;
      let surfMask = select(airMask, max(airMask, smoothstep(0.05, 0.45, indoorSmooth)), isCondActive) * extGate;
      let surfA = clamp(layer.surfaceFxA * surfMask, 0.0, 0.88) * (1.0 - inkEdge * 0.32);
      outCol = mix(outCol, layer.surfaceFxRgb, surfA);

      // Composite ink casing behind ribbons, then luminous directional comet ribbons on top
      outCol = mix(outCol, inkCol, inkA);
      outCol = tRgb + outCol * (1.0 - tA);

      // Optional physics wall overlay (hidden = 0, ghost = 0.18, solid = 1.0)
      let wA = clamp(wallCov * clamp(u.wallAlpha, 0.0, 1.0), 0.0, 1.0);
      if (wA > 0.001) {
        let wallFill = select(vec3<f32>(0.15, 0.14, 0.18), vec3<f32>(0.86, 0.90, 0.95), darkBg);
        outCol = mix(outCol, wallFill, wA);
      }

      // Plush Comic scanner bar on top
      if (barInk > 0.005) {
        outCol = mix(outCol, inkCol, barInk * 0.92);
        outCol = mix(outCol, vec3<f32>(1.0, 0.824, 0.247), barGold * 0.96);
        outCol = mix(outCol, vec3<f32>(1.0, 0.99, 0.92), barCore * 0.85);
      }

      return vec4<f32>(clamp(outCol, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Premultiplied translucent fallback before backdropTex upload finishes
    var airPremul = layer.rgb * airA;
    let sA = clamp(layer.surfaceFxA * airMask, 0.0, 0.78);
    airPremul = layer.surfaceFxRgb * sA + airPremul * (1.0 - sA);
    let combinedA = clamp(sA + airA * (1.0 - sA), 0.0, 0.85);
    let withInkRgb = inkCol * inkA + airPremul * (1.0 - inkA);
    let withInkA = clamp(inkA + combinedA * (1.0 - inkA), 0.0, 1.0);
    var outRgbAir = tRgb + withInkRgb * (1.0 - tA);
    var outAAir = clamp(tA + withInkA * (1.0 - tA), 0.0, 1.0);

    let wA = clamp(wallCov * clamp(u.wallAlpha, 0.0, 1.0), 0.0, 1.0);
    let wallFill = select(vec3<f32>(0.15, 0.14, 0.18), vec3<f32>(0.86, 0.90, 0.95), darkBg);
    var finalRgb = wallFill * wA + outRgbAir * (1.0 - wA);
    var finalA = clamp(wA + outAAir * (1.0 - wA), 0.0, 1.0);
    if (barInk > 0.005) {
      let bCol = mix(mix(inkCol, vec3<f32>(1.0, 0.824, 0.247), barGold), vec3<f32>(1.0, 0.99, 0.92), barCore * 0.85);
      finalRgb = bCol * barInk + finalRgb * (1.0 - barInk);
      finalA = clamp(barInk + finalA * (1.0 - barInk), 0.0, 1.0);
    }
    return vec4<f32>(clamp(finalRgb, vec3<f32>(0.0), vec3<f32>(finalA)), finalA);
  }

  // Non-backdrop Light Studio & Dark Wind Tunnel modes
  var col = layer.rgb;

  // Subtle architectural 1-meter floor grid (using uniform-flow fwMeters)
  let gridF = abs(fract(metersU - 0.5) - 0.5) / fwMeters;
  let gridLine = 1.0 - min(min(gridF.x, gridF.y), 1.0);
  let gridAlpha = select(0.055, 0.075, darkBg);
  let gridColor = select(vec3<f32>(0.24, 0.20, 0.28), vec3<f32>(0.78, 0.86, 0.98), darkBg);
  col = mix(col, gridColor, gridLine * gridAlpha);

  // Composite GPU particle velocity ribbons cleanly onto fluid field
  if (solid < 0.38 && layer.trailWeight > 0.01) {
    if (u.viewMode == 1u && u.wipeMode == 0u) {
      let glow = clamp(trail.rgb * 0.075, vec3<f32>(0.0), vec3<f32>(0.08));
      col = 1.0 - (1.0 - col) * (1.0 - glow);
    } else if (darkBg) {
      let glow = trail.rgb * (1.15 * layer.trailWeight);
      col = 1.0 - (1.0 - col) * (1.0 - clamp(glow, vec3<f32>(0.0), vec3<f32>(0.92)));
    } else {
      // Crisp ink-weighted alpha blend + subtle dark casing on Light Studio paper
      let inkC = vec3<f32>(0.169, 0.102, 0.063);
      col = mix(col, inkC, inkHalo * 0.18 * layer.trailWeight);
      let a = clamp(trail.a * 1.18 * layer.trailWeight, 0.0, 0.92);
      let ribbonRgb = trail.rgb / max(trail.a, 0.001);
      col = mix(col, ribbonRgb, a);
    }
  }

  // Soft architectural contact AO shadow around structural walls
  let wallVis = clamp(u.wallAlpha, 0.0, 1.0);
  if (wallVis > 0.01) {
    let aoSample =
      sampleBilinearB(uv + vec2<f32>( texel.x * 1.6,  texel.y * 1.6)).x +
      sampleBilinearB(uv + vec2<f32>(-texel.x * 1.2,  texel.y * 1.6)).x +
      sampleBilinearB(uv + vec2<f32>( texel.x * 1.6, -texel.y * 1.2)).x +
      sampleBilinearB(uv + vec2<f32>(-texel.x * 1.2, -texel.y * 1.2)).x;
    let ao = clamp(aoSample * 0.25, 0.0, 1.0) * (1.0 - smoothstep(0.35, 0.65, solid));
    col *= (1.0 - ao * select(0.18, 0.34, darkBg) * wallVis);
  }

  // Crisp anti-aliased architectural wall rendering via smooth sub-cell coverage
  let wallAlpha = smoothstep(0.45, 0.58, solid) * wallVis;
  if (wallAlpha > 0.001) {
    let wallFill = select(vec3<f32>(0.15, 0.14, 0.18), vec3<f32>(0.86, 0.90, 0.95), darkBg);
    col = mix(col, wallFill, wallAlpha);
  }

  // Focus spotlight & stage dim
  if (spotDim > 0.005 || u.backdropDim > 0.005) {
    col *= (1.0 - clamp(spotDim + u.backdropDim * 0.5, 0.0, 0.65));
  }

  // Plush Comic scanner bar on top
  if (barInk > 0.005) {
    col = mix(col, vec3<f32>(0.169, 0.102, 0.063), barInk * 0.92);
    col = mix(col, vec3<f32>(1.0, 0.824, 0.247), barGold * 0.96);
    col = mix(col, vec3<f32>(1.0, 0.99, 0.92), barCore * 0.85);
  }

  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

export interface RenderParams {
  dt: number;
  time: number;
  viewMode: ViewMode;
  theme: VisualTheme;
  domainWidthM: number;
  particleOpacity: number;
  contourStrength: number;
  trailDecay: number;
  tempMin: number;
  tempMax: number;
  windSpeed: number;
  windAngle: number;
  backdropMode?: boolean;
  wallAlpha?: number;
  fieldOpacity?: number;
  outdoorTemp?: number;
  wipe?: WipeState;
  fx?: ShaderFxConfig;
  focusSpot?: FocusSpotConfig | null;
  camera?: CameraState;
}

const RIBBON_STYLE_CODE: Record<RibbonStyle, number> = {
  auto: 0,
  ink: 1,
  silk: 2,
};

const WIPE_MODE_CODE: Record<WipeState['mode'], number> = {
  off: 0,
  curtain: 1,
  loupe: 2,
  radial: 3,
};

export class WebGpuFluidRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  private nx: number;
  private ny: number;

  private texA: GPUTexture;
  private texB: GPUTexture;
  private texC: GPUTexture;
  private indoorTex: GPUTexture;
  private indoorBytesPerRow: number;
  private indoorUploadBuf: Uint8Array<ArrayBuffer>;
  private backdropTex: GPUTexture;
  private hasBackdropTex = false;
  private uploadedBackdropSrc: string | null = null;

  private trailTextures: [GPUTexture, GPUTexture];
  private trailIndex = 0;
  private trailWidth = 0;
  private trailHeight = 0;

  private uniformBuffer: GPUBuffer;
  private particleBuffer: GPUBuffer;
  private sampler: GPUSampler;

  private computePipeline: GPUComputePipeline;
  private fadePipeline: GPURenderPipeline;
  private particlePipeline: GPURenderPipeline;
  private compositePipeline: GPURenderPipeline;

  private computeBindGroup: GPUBindGroup;
  private particleBindGroup: GPUBindGroup;
  private fadeBindGroups!: [GPUBindGroup, GPUBindGroup];
  private compositeBindGroups!: [GPUBindGroup, GPUBindGroup];

  private uniformData = new ArrayBuffer(UNIFORM_BYTES);
  private uniformF32 = new Float32Array(this.uniformData);
  private uniformU32 = new Uint32Array(this.uniformData);

  private constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    nx: number,
    ny: number,
    initWidth: number,
    initHeight: number
  ) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.nx = nx;
    this.ny = ny;

    // 1. Field textures (RGBA32F, direct zero-copy WASM Float32Array upload)
    this.texA = device.createTexture({
      size: [nx, ny],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.texB = device.createTexture({
      size: [nx, ny],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.texC = device.createTexture({
      size: [nx, ny],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.indoorTex = device.createTexture({
      size: [nx, ny],
      format: 'r8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.indoorBytesPerRow = Math.ceil(nx / 256) * 256;
    this.indoorUploadBuf = new Uint8Array(new ArrayBuffer(this.indoorBytesPerRow * ny));
    // 1x1 dummy backdrop texture until a real Plush Comic backdrop image is bound
    this.backdropTex = device.createTexture({
      size: [1, 1],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 2. Initialize 49,152 particles uniformly across the domain
    const initialParticles = new Float32Array(PARTICLE_COUNT * 8);
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967295;
    };
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const o = i * 8;
      const x = rand();
      const y = rand();
      initialParticles[o] = x;
      initialParticles[o + 1] = y;
      initialParticles[o + 2] = x;
      initialParticles[o + 3] = y;
      initialParticles[o + 4] = rand() * 2.4;
      initialParticles[o + 5] = 1.4 + rand() * 2.4;
      initialParticles[o + 6] = 0;
      initialParticles[o + 7] = 22;
    }

    this.particleBuffer = device.createBuffer({
      size: initialParticles.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Float32Array(this.particleBuffer.getMappedRange()).set(initialParticles);
    this.particleBuffer.unmap();

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // 3. Pipelines
    const computeMod = device.createShaderModule({ code: COMPUTE_WGSL });
    this.computePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: computeMod, entryPoint: 'cs_main' },
    });

    const fadeMod = device.createShaderModule({ code: TRAIL_FADE_WGSL });
    this.fadePipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: fadeMod, entryPoint: 'vs_fade' },
      fragment: {
        module: fadeMod,
        entryPoint: 'fs_fade',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const particleMod = device.createShaderModule({ code: PARTICLE_DRAW_WGSL });
    this.particlePipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: particleMod, entryPoint: 'vs_particle' },
      fragment: {
        module: particleMod,
        entryPoint: 'fs_particle',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: {
                srcFactor: 'one',
                dstFactor: 'one-minus-src-alpha',
                operation: 'add',
              },
              alpha: {
                srcFactor: 'one',
                dstFactor: 'one-minus-src-alpha',
                operation: 'add',
              },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list' },
    });

    const compMod = device.createShaderModule({ code: COMPOSITE_WGSL });
    this.compositePipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: compMod, entryPoint: 'vs_comp' },
      fragment: {
        module: compMod,
        entryPoint: 'fs_comp',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // Static bind groups
    this.computeBindGroup = device.createBindGroup({
      layout: this.computePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.texA.createView() },
        { binding: 2, resource: this.texB.createView() },
        { binding: 3, resource: { buffer: this.particleBuffer } },
        { binding: 4, resource: this.indoorTex.createView() },
      ],
    });

    this.particleBindGroup = device.createBindGroup({
      layout: this.particlePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
        { binding: 2, resource: this.texA.createView() },
        { binding: 3, resource: this.indoorTex.createView() },
      ],
    });

    // Allocate initial ping-pong trail textures sized cleanly to the active canvas / domain aspect
    const initTW = Math.max(64, Math.min(initWidth, 1920));
    const initTH = Math.max(64, Math.min(initHeight, 1920));
    this.trailTextures = [
      this.createTrailTex(initTW, initTH),
      this.createTrailTex(initTW, initTH),
    ];
    this.trailWidth = initTW;
    this.trailHeight = initTH;
    this.rebuildTrailBindGroups();
  }

  static async create(
    canvas: HTMLCanvasElement,
    nx: number,
    ny: number
  ): Promise<WebGpuFluidRenderer | null> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      return null;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const device = await adapter.requestDevice();
      device.addEventListener('uncapturederror', (ev) => {
        console.error('WebGPU uncaptured error:', ev.error.message);
      });
      const context = canvas.getContext('webgpu');
      if (!context) {
        device.destroy();
        return null;
      }
      const format = navigator.gpu.getPreferredCanvasFormat();
      context.configure({
        device,
        format,
        alphaMode: 'premultiplied',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const initW = canvas.width > 64 ? canvas.width : nx >= ny ? 960 : 600;
      const initH = canvas.height > 64 ? canvas.height : nx >= ny ? 600 : 1066;
      return new WebGpuFluidRenderer(device, context, format, nx, ny, initW, initH);
    } catch {
      return null;
    }
  }

  private createTrailTex(width: number, height: number): GPUTexture {
    return this.device.createTexture({
      size: [Math.max(width, 64), Math.max(height, 64)],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
  }

  private rebuildTrailBindGroups(): void {
    const view0 = this.trailTextures[0].createView();
    const view1 = this.trailTextures[1].createView();
    const bgView = this.backdropTex.createView();
    const inView = this.indoorTex.createView();

    this.fadeBindGroups = [
      this.device.createBindGroup({
        layout: this.fadePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: view0 },
          { binding: 2, resource: this.sampler },
        ],
      }),
      this.device.createBindGroup({
        layout: this.fadePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: view1 },
          { binding: 2, resource: this.sampler },
        ],
      }),
    ];

    this.compositeBindGroups = [
      this.device.createBindGroup({
        layout: this.compositePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: this.texA.createView() },
          { binding: 2, resource: this.texB.createView() },
          { binding: 3, resource: this.texC.createView() },
          { binding: 4, resource: view0 },
          { binding: 5, resource: bgView },
          { binding: 6, resource: this.sampler },
          { binding: 7, resource: inView },
        ],
      }),
      this.device.createBindGroup({
        layout: this.compositePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: this.texA.createView() },
          { binding: 2, resource: this.texB.createView() },
          { binding: 3, resource: this.texC.createView() },
          { binding: 4, resource: view1 },
          { binding: 5, resource: bgView },
          { binding: 6, resource: this.sampler },
          { binding: 7, resource: inView },
        ],
      }),
    ];
  }

  /** Upload a loaded same-origin Plush Comic backdrop image to GPU for 1:1 UV refraction, ink preservation & dim. */
  public syncBackdropImage(img: HTMLImageElement | null, srcKey: string | null): void {
    if (!img || !srcKey || !img.complete || img.naturalWidth <= 0 || img.naturalHeight <= 0) {
      if (this.hasBackdropTex) {
        this.hasBackdropTex = false;
        this.uploadedBackdropSrc = null;
      }
      return;
    }
    if (this.hasBackdropTex && this.uploadedBackdropSrc === srcKey) {
      return;
    }
    try {
      const maxDim = Math.min(this.device.limits.maxTextureDimension2D || 2048, 4096);
      const bw = Math.min(img.naturalWidth, maxDim);
      const bh = Math.min(img.naturalHeight, maxDim);
      const nextTex = this.device.createTexture({
        size: [bw, bh],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture(
        { source: img },
        { texture: nextTex },
        [bw, bh]
      );
      this.backdropTex.destroy();
      this.backdropTex = nextTex;
      this.hasBackdropTex = true;
      this.uploadedBackdropSrc = srcKey;
      this.rebuildTrailBindGroups();
    } catch {
      // Cross-origin or transient decode failure falls back cleanly to translucent compositing
      this.hasBackdropTex = false;
      this.uploadedBackdropSrc = null;
    }
  }

  public clearTrails(): void {
    const enc = this.device.createCommandEncoder();
    for (const tex of this.trailTextures) {
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: tex.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      });
      pass.end();
    }
    this.device.queue.submit([enc.finish()]);
  }

  public render(
    canvasWidth: number,
    canvasHeight: number,
    fieldA: Float32Array,
    fieldB: Float32Array,
    fieldC: Float32Array,
    indoorMask: Uint8Array,
    params: RenderParams
  ): void {
    const w = Math.max(canvasWidth, 64);
    const h = Math.max(canvasHeight, 64);

    // Resize trail ping-pong buffers cleanly when viewport changes (full 1920px in both landscape & 9:16 portrait)
    const targetTW = Math.min(w, 1920);
    const targetTH = Math.min(h, 1920);
    if (Math.abs(targetTW - this.trailWidth) > 32 || Math.abs(targetTH - this.trailHeight) > 32) {
      this.trailTextures[0].destroy();
      this.trailTextures[1].destroy();
      this.trailTextures = [
        this.createTrailTex(targetTW, targetTH),
        this.createTrailTex(targetTW, targetTH),
      ];
      this.trailWidth = targetTW;
      this.trailHeight = targetTH;
      this.rebuildTrailBindGroups();
    }

    // 1. Zero-copy upload of WASM CFD fields to GPU textures
    this.device.queue.writeTexture(
      { texture: this.texA },
      fieldA.buffer,
      { offset: fieldA.byteOffset, bytesPerRow: this.nx * 16, rowsPerImage: this.ny },
      { width: this.nx, height: this.ny }
    );
    this.device.queue.writeTexture(
      { texture: this.texB },
      fieldB.buffer,
      { offset: fieldB.byteOffset, bytesPerRow: this.nx * 16, rowsPerImage: this.ny },
      { width: this.nx, height: this.ny }
    );
    this.device.queue.writeTexture(
      { texture: this.texC },
      fieldC.buffer,
      { offset: fieldC.byteOffset, bytesPerRow: this.nx * 16, rowsPerImage: this.ny },
      { width: this.nx, height: this.ny }
    );
    // Pack indoor mask rows into 256-byte aligned buffer (WebGPU r8unorm bytesPerRow requirement)
    const bpr = this.indoorBytesPerRow;
    const nx = this.nx;
    for (let row = 0; row < this.ny; row++) {
      this.indoorUploadBuf.set(indoorMask.subarray(row * nx, (row + 1) * nx), row * bpr);
    }
    this.device.queue.writeTexture(
      { texture: this.indoorTex },
      this.indoorUploadBuf.buffer,
      { offset: 0, bytesPerRow: bpr, rowsPerImage: this.ny },
      { width: this.nx, height: this.ny }
    );

    // 2. Update uniforms (44 x 4 bytes = 176 bytes)
    const f = this.uniformF32;
    const u = this.uniformU32;
    const wipe = params.wipe;
    const fx = params.fx;
    const spot = params.focusSpot;
    const cam = params.camera;

    f[0] = this.nx;
    f[1] = this.ny;
    f[2] = w;
    f[3] = h;
    f[4] = params.dt;
    f[5] = params.time;
    u[6] = VIEW_MODE_CODE[params.viewMode];
    u[7] = VISUAL_THEME_CODE[params.theme];
    f[8] = params.domainWidthM;
    f[9] = params.particleOpacity;
    f[10] = params.contourStrength;
    f[11] = params.trailDecay;
    f[12] = params.tempMin;
    f[13] = params.tempMax;
    f[14] = params.windSpeed;
    f[15] = params.windAngle;
    f[16] = params.backdropMode ? 1.0 : 0.0;
    f[17] = params.wallAlpha ?? 1.0;
    f[18] = params.fieldOpacity ?? 0.22;
    f[19] = params.outdoorTemp ?? 0.5 * (params.tempMin + params.tempMax);
    u[20] = wipe ? WIPE_VIEW_CODE[wipe.targetView] : VIEW_MODE_CODE[params.viewMode];
    u[21] = wipe ? WIPE_MODE_CODE[wipe.mode] : 0;
    f[22] = wipe ? wipe.progress : 0.0;
    f[23] = wipe ? wipe.angle : 0.0;
    f[24] = wipe ? wipe.x : 0.5;
    f[25] = wipe ? wipe.y : 0.5;
    f[26] = wipe ? wipe.radius : 0.22;
    f[27] = params.backdropMode && this.hasBackdropTex ? 1.0 : 0.0;
    f[28] = fx?.smokePlume ?? 1.0;
    f[29] = fx?.schlieren ?? 0.35;
    f[30] = fx?.pressureRim ?? 0.55;
    f[31] = fx?.vortexGlow ?? 0.55;
    f[32] = fx?.condensation ?? 1.0;
    f[33] = fx?.deadZone ?? 0.7;
    f[34] = fx?.backdropDim ?? 0.0;
    u[35] = RIBBON_STYLE_CODE[fx?.ribbonStyle ?? 'auto'];
    f[36] = spot?.x ?? 0.5;
    f[37] = spot?.y ?? 0.5;
    f[38] = spot?.radius ?? 0.28;
    f[39] = spot?.strength ?? 0.0;
    f[40] = cam ? Math.max(1.0, Math.min(3.0, cam.zoom)) : 1.0;
    f[41] = cam ? cam.panX : 0.5;
    f[42] = cam ? cam.panY : 0.5;
    f[43] = 0.0;
    // fxExtra: [maskExterior, ambientParticles, 0, 0]
    const autoMaskExt = Boolean(params.backdropMode) && params.windSpeed < 0.8;
    const maskExt = fx?.maskExterior !== undefined ? fx.maskExterior : autoMaskExt;
    f[44] = maskExt ? 1.0 : 0.0;
    f[45] = fx?.ambientParticles ?? 1.0;
    f[46] = 0.0;
    f[47] = 0.0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    const enc = this.device.createCommandEncoder();

    // 3. Compute pass: advect 49,152 particles on GPU
    const cPass = enc.beginComputePass();
    cPass.setPipeline(this.computePipeline);
    cPass.setBindGroup(0, this.computeBindGroup);
    cPass.dispatchWorkgroups(Math.ceil(PARTICLE_COUNT / WORKGROUP_SIZE));
    cPass.end();

    // 4. Trail pass: decay previous frame + draw tapered directional comet particles
    const srcIdx = this.trailIndex;
    const dstIdx = 1 - srcIdx;
    const tPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.trailTextures[dstIdx].createView(),
          loadOp: 'clear',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          storeOp: 'store',
        },
      ],
    });
    tPass.setPipeline(this.fadePipeline);
    tPass.setBindGroup(0, this.fadeBindGroups[srcIdx]);
    tPass.draw(3);

    if (params.particleOpacity > 0.01) {
      tPass.setPipeline(this.particlePipeline);
      tPass.setBindGroup(0, this.particleBindGroup);
      tPass.draw(6, PARTICLE_COUNT);
    }
    tPass.end();

    // 5. Final full-res bicubic composite pass to screen
    const swapView = this.context.getCurrentTexture().createView();
    const rPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: swapView,
          loadOp: 'clear',
          clearValue: params.backdropMode
            ? { r: 0, g: 0, b: 0, a: 0 }
            : { r: 0.97, g: 0.97, b: 0.98, a: 1 },
          storeOp: 'store',
        },
      ],
    });
    rPass.setPipeline(this.compositePipeline);
    rPass.setBindGroup(0, this.compositeBindGroups[dstIdx]);
    rPass.draw(3);
    rPass.end();

    this.device.queue.submit([enc.finish()]);
    this.trailIndex = dstIdx;
  }

  public dispose(): void {
    this.texA.destroy();
    this.texB.destroy();
    this.texC.destroy();
    this.indoorTex.destroy();
    this.backdropTex.destroy();
    this.trailTextures[0].destroy();
    this.trailTextures[1].destroy();
    this.uniformBuffer.destroy();
    this.particleBuffer.destroy();
    this.device.destroy();
  }
}
