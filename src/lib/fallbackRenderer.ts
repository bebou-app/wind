/**
 * Smooth Canvas 2D fallback renderer for browsers without WebGPU.
 * Uses the exact same Rust/WASM CFD zero-copy Float32Array fields + 3,000 advected ribbon particles.
 */
import type { RenderParams } from './webgpu';

const FALLBACK_PARTICLES = 3200;

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function samplePalette(
  stops: Array<[number, number, number, number]>,
  t: number
): [number, number, number] {
  const x = clamp01(t);
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (x <= b[0]) {
      const f = (x - a[0]) / Math.max(b[0] - a[0], 1e-5);
      return [
        Math.round(lerp(a[1], b[1], f)),
        Math.round(lerp(a[2], b[2], f)),
        Math.round(lerp(a[3], b[3], f)),
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

const FLIR_STOPS: Array<[number, number, number, number]> = [
  [0.0, 12, 10, 46],
  [0.2, 56, 26, 138],
  [0.42, 173, 38, 115],
  [0.65, 240, 112, 36],
  [0.86, 252, 214, 64],
  [1.0, 252, 252, 224],
];

const BACKDROP_THERMAL_STOPS: Array<[number, number, number, number]> = [
  [0.0, 26, 143, 245],
  [0.24, 66, 204, 245],
  [0.48, 224, 240, 235],
  [0.70, 255, 184, 56],
  [0.90, 245, 66, 92],
  [1.0, 255, 237, 143],
];

const TEMP_LIGHT_STOPS: Array<[number, number, number, number]> = [
  [0.0, 174, 222, 252],
  [0.28, 204, 240, 242],
  [0.52, 245, 245, 250],
  [0.76, 252, 219, 184],
  [1.0, 250, 171, 148],
];

const TEMP_DARK_STOPS: Array<[number, number, number, number]> = [
  [0.0, 18, 66, 148],
  [0.28, 16, 118, 143],
  [0.52, 30, 56, 72],
  [0.76, 158, 76, 30],
  [1.0, 224, 56, 46],
];

const HUM_LIGHT_STOPS: Array<[number, number, number, number]> = [
  [0.0, 247, 237, 219],
  [0.3, 237, 245, 250],
  [0.58, 184, 227, 250],
  [0.82, 92, 181, 240],
  [1.0, 107, 87, 209],
];

const HUM_DARK_STOPS: Array<[number, number, number, number]> = [
  [0.0, 61, 43, 30],
  [0.3, 26, 56, 72],
  [0.58, 15, 112, 163],
  [0.82, 46, 168, 235],
  [1.0, 148, 76, 224],
];

const FLOW_LIGHT_STOPS: Array<[number, number, number, number]> = [
  [0.0, 247, 247, 250],
  [0.28, 217, 237, 250],
  [0.56, 138, 204, 240],
  [0.82, 250, 199, 87],
  [1.0, 230, 66, 112],
];

const FLOW_DARK_STOPS: Array<[number, number, number, number]> = [
  [0.0, 13, 18, 28],
  [0.28, 18, 56, 92],
  [0.56, 15, 133, 173],
  [0.82, 240, 184, 56],
  [1.0, 245, 71, 112],
];

export class Canvas2DFluidFallback {
  private ctx: CanvasRenderingContext2D;
  private offCanvas: HTMLCanvasElement;
  private offCtx: CanvasRenderingContext2D;
  private imageData: ImageData;
  private nx: number;
  private ny: number;
  private px = new Float32Array(FALLBACK_PARTICLES);
  private py = new Float32Array(FALLBACK_PARTICLES);
  private age = new Float32Array(FALLBACK_PARTICLES);

  constructor(canvas: HTMLCanvasElement, nx: number, ny: number) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context unavailable');
    this.ctx = ctx;
    this.nx = nx;
    this.ny = ny;
    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width = nx;
    this.offCanvas.height = ny;
    const octx = this.offCanvas.getContext('2d');
    if (!octx) throw new Error('Offscreen 2D context unavailable');
    this.offCtx = octx;
    this.imageData = octx.createImageData(nx, ny);

    for (let i = 0; i < FALLBACK_PARTICLES; i++) {
      this.px[i] = Math.random();
      this.py[i] = Math.random();
      this.age[i] = Math.random() * 2.5;
    }
  }

  public syncBackdropImage(_img: HTMLImageElement | null, _srcKey: string | null): void {
    // Canvas 2D composites transparently over DOM backdrop <img>
  }

  public clearTrails(): void {
    for (let i = 0; i < FALLBACK_PARTICLES; i++) {
      this.px[i] = Math.random();
      this.py[i] = Math.random();
    }
  }

  public render(
    canvasWidth: number,
    canvasHeight: number,
    fieldA: Float32Array,
    fieldB: Float32Array,
    fieldC: Float32Array,
    _indoorMask: Uint8Array,
    params: RenderParams
  ): void {
    const data = this.imageData.data;
    const dark = params.theme !== 'light';
    const backdropMode = Boolean(params.backdropMode);
    const wallAlpha = clamp01(params.wallAlpha ?? 1);
    const opacityScale = Math.max(0, Math.min(2.5, (params.fieldOpacity ?? 0.22) / 0.22));
    const outdoorTemp = params.outdoorTemp ?? 0.5 * (params.tempMin + params.tempMax);
    const tempSpan = Math.max(params.tempMax - params.tempMin, 4);
    const invTRange = 1 / Math.max(params.tempMax - params.tempMin, 1);

    for (let i = 0; i < this.nx * this.ny; i++) {
      const o = i * 4;
      const u = fieldA[o];
      const v = fieldA[o + 1];
      const temp = fieldA[o + 2];
      const rh = fieldA[o + 3];
      const solid = fieldB[o];
      const floorHeat = fieldB[o + 1];
      const dewRisk = fieldB[o + 2];
      const smoke = fieldB[o + 3];
      const wetness = fieldC.length > o + 2 ? fieldC[o + 2] : 0;
      const stag = fieldC.length > o + 3 ? fieldC[o + 3] : 0;

      let r = 245;
      let g = 245;
      let b = 250;
      let a = 255;

      if (solid > 0.32 && (backdropMode || wallAlpha > 0.01)) {
        if (solid > 0.82) {
          r = dark ? 214 : 38;
          g = dark ? 224 : 36;
          b = dark ? 240 : 46;
        } else if (solid > 0.6) {
          r = dark ? 209 : 138;
          g = dark ? 158 : 92;
          b = dark ? 97 : 56;
        } else {
          r = 104;
          g = 186;
          b = 232;
        }
        a = backdropMode ? Math.round(255 * wallAlpha) : 255;
      } else {
        const tNorm = clamp01((temp - params.tempMin) * invTRange);
        const speed = Math.hypot(u, v);
        const maxFlowRef = Math.max(3.5, params.windSpeed * 1.15);
        const sNorm = clamp01(speed / maxFlowRef);
        let rgb: [number, number, number];

        if (params.viewMode === 'thermal') {
          rgb = samplePalette(backdropMode ? BACKDROP_THERMAL_STOPS : FLIR_STOPS, tNorm);
        } else if (params.viewMode === 'humidity') {
          rgb = samplePalette(dark ? HUM_DARK_STOPS : HUM_LIGHT_STOPS, rh);
          const wetAmt = Math.max(wetness, dewRisk * 0.55);
          if (wetAmt > 0.25) {
            const wBlend = Math.min(0.6, (wetAmt - 0.25) * 0.7);
            const frost = temp <= 4;
            rgb = [
              Math.round(lerp(rgb[0], frost ? 220 : 140, wBlend)),
              Math.round(lerp(rgb[1], frost ? 245 : 216, wBlend)),
              Math.round(lerp(rgb[2], 255, wBlend)),
            ];
          }
        } else if (params.viewMode === 'airflow') {
          rgb = samplePalette(dark ? FLOW_DARK_STOPS : FLOW_LIGHT_STOPS, sNorm);
        } else if (params.viewMode === 'comfort') {
          const eff = temp - 1.5 * Math.min(speed, 2.5);
          const c = clamp01((eff - 14) / 15);
          rgb = samplePalette(dark ? TEMP_DARK_STOPS : TEMP_LIGHT_STOPS, c);
          if (stag > 0.45) {
            const hBlend = Math.min(0.24, (stag - 0.45) * 0.4);
            rgb = [
              Math.round(lerp(rgb[0], 110, hBlend)),
              Math.round(lerp(rgb[1], 88, hBlend)),
              Math.round(lerp(rgb[2], 74, hBlend)),
            ];
          }
        } else {
          rgb = samplePalette(dark ? TEMP_DARK_STOPS : TEMP_LIGHT_STOPS, tNorm);
          if (smoke > 0.02) {
            const m = Math.min(smoke * 0.35, 0.35);
            rgb = [
              Math.round(lerp(rgb[0], dark ? 110 : 255, m)),
              Math.round(lerp(rgb[1], dark ? 210 : 255, m)),
              Math.round(lerp(rgb[2], 255, m)),
            ];
          }
        }
        r = rgb[0];
        g = rgb[1];
        b = rgb[2];
        if (floorHeat > 0.05 && params.viewMode !== 'thermal') {
          r = Math.min(255, Math.round(lerp(r, 252, floorHeat * 0.22)));
          g = Math.min(255, Math.round(lerp(g, 146, floorHeat * 0.22)));
          b = Math.min(255, Math.round(lerp(b, 56, floorHeat * 0.22)));
        }

        if (backdropMode) {
          const ambientDiff = Math.abs(temp - outdoorTemp);
          const calmExtMask =
            params.windSpeed < 0.5 ? clamp01((ambientDiff - 1.4) / 1.8) : 1.0;
          const ambientDelta = clamp01(ambientDiff / (tempSpan * 0.45));
          const extremeThermal = Math.max(
            clamp01((tNorm - 0.56) / 0.4),
            clamp01((0.42 - tNorm) / 0.36)
          );
          let glazeA = 0.13;
          if (params.viewMode === 'thermal') {
            const active = Math.max(ambientDelta, smoke * 0.85, floorHeat * 0.7);
            glazeA = lerp(0.07, 0.2 + 0.06 * extremeThermal, clamp01((active - 0.08) / 0.54));
          } else if (params.viewMode === 'airflow') {
            glazeA = lerp(0.04, 0.22, Math.pow(sNorm, 0.78));
          } else if (params.viewMode === 'humidity') {
            glazeA = lerp(0.07, 0.26, Math.max(clamp01((rh - 0.45) / 0.47), dewRisk));
          } else {
            const active = Math.max(ambientDelta, smoke * 0.8, floorHeat * 0.65, sNorm * 0.55);
            glazeA = lerp(0.07, 0.24, clamp01((active - 0.1) / 0.55));
          }
          a = Math.round(255 * Math.min(0.3, glazeA * opacityScale * calmExtMask));
        }
      }

      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
      data[o + 3] = a;
    }

    this.offCtx.putImageData(this.imageData, 0, 0);
    if (backdropMode) {
      this.ctx.clearRect(0, 0, canvasWidth, canvasHeight);
    }
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = 'high';
    this.ctx.drawImage(this.offCanvas, 0, 0, canvasWidth, canvasHeight);

    if (params.particleOpacity <= 0.01) return;

    // Advect and render smooth velocity ribbon streaks
    const aspect = this.nx / this.ny;
    const vxScale = params.dt / Math.max(params.domainWidthM, 2);
    const vyScale = (params.dt * aspect) / Math.max(params.domainWidthM, 2);

    this.ctx.save();
    this.ctx.lineCap = 'round';
    this.ctx.lineWidth = Math.max(1.2, (canvasWidth / 900) * (backdropMode ? 1.12 : 1.0));

    for (let i = 0; i < FALLBACK_PARTICLES; i++) {
      if (backdropMode && (i & 3) !== 0) continue;
      let x = this.px[i];
      let y = this.py[i];
      this.age[i] += params.dt;

      const gx = Math.min(this.nx - 1, Math.max(0, Math.floor(x * this.nx)));
      const gy = Math.min(this.ny - 1, Math.max(0, Math.floor(y * this.ny)));
      const o = (gy * this.nx + gx) * 4;
      const solid = fieldB[o];

      if (this.age[i] > 2.6 || solid > 0.35 || x < 0.002 || x > 0.998 || y < 0.002 || y > 0.998) {
        this.px[i] = Math.random();
        this.py[i] = Math.random();
        this.age[i] = 0;
        continue;
      }

      const u = fieldA[o];
      const v = fieldA[o + 1];
      const temp = fieldA[o + 2];
      const spd = Math.hypot(u, v);
      const nx = x + u * vxScale;
      const ny = y + v * vyScale;
      this.px[i] = nx;
      this.py[i] = ny;

      if (spd < 0.06) continue;
      if (backdropMode && params.windSpeed < 0.8 && Math.abs(temp - outdoorTemp) < 2.5 && spd < 0.16) continue;
      const spdNorm = clamp01(spd / Math.max(3.2, params.windSpeed * 0.95));
      const alpha = backdropMode
        ? Math.min(0.72, (0.26 + spdNorm * 0.46) * params.particleOpacity)
        : params.viewMode === 'thermal'
          ? Math.min(0.09, 0.075 * params.particleOpacity)
          : Math.min(0.85, (0.18 + spdNorm * 0.65) * params.particleOpacity);
      this.ctx.strokeStyle =
        dark || backdropMode || params.viewMode === 'thermal'
          ? `rgba(235, 248, 255, ${alpha.toFixed(2)})`
          : `rgba(18, 92, 184, ${alpha.toFixed(2)})`;

      const sx0 = x * canvasWidth;
      const sy0 = y * canvasHeight;
      const dxPx = (nx - x) * canvasWidth;
      const dyPx = (ny - y) * canvasHeight;
      const stepPx = Math.hypot(dxPx, dyPx);
      const streakScale = stepPx > 14 ? (14 / stepPx) * 1.4 : 2.2;
      const sx1 = sx0 + dxPx * streakScale;
      const sy1 = sy0 + dyPx * streakScale;
      this.ctx.beginPath();
      this.ctx.moveTo(sx0, sy0);
      this.ctx.lineTo(sx1, sy1);
      this.ctx.stroke();
    }
    this.ctx.restore();
  }

  public dispose(): void {
    // Nothing to explicitly destroy in Canvas 2D
  }
}
