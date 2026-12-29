/**
 * Zero-copy loader for the compiled Rust/WebAssembly CFD engine (`/wasm/wind_engine.js`).
 * Exposes direct `Float32Array` views into `wasm.memory.buffer` for zero-allocation WebGPU uploads.
 */
import {
  AC_MODE_CODE,
  FIXTURE_KIND_CODE,
  type EnvSettings,
  type Fixture,
  type PointSample,
  type SimStats,
} from './types';

interface RawWindEngine {
  width(): number;
  height(): number;
  set_environment(
    domain_width_m: number,
    outdoor_temp: number,
    outdoor_rh: number,
    wind_speed: number,
    wind_angle: number,
    vorticity: number,
    insulation: number,
    gravity_mode: boolean,
    thermal_speed: number
  ): void;
  clear_walls(): void;
  set_solid_ground_y(y: number): void;
  set_solid_ceiling_y?(y: number): void;
  set_moving_ground?(enabled: boolean): void;
  set_moving_ground_speed?(speed_ms: number): void;
  preserve_air_gap?(min_gap_cells: number, max_bridge_width_cells: number): number;
  measure_air_gap_cells?(): number;
  paint_wall_segment(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    radius_cells: number,
    solid: boolean
  ): void;
  import_floorplan(
    rgba: Uint8Array,
    img_w: number,
    img_h: number,
    threshold: number,
    invert: boolean,
    clean_level: number,
    thicken: number,
    margin: number
  ): number;
  set_fixtures_packed(data: Float32Array): void;
  reset_fields(indoor_temp: number, indoor_rh: number): void;
  inject_pointer(
    nx_pos: number,
    ny_pos: number,
    vx: number,
    vy: number,
    radius_cells: number,
    add_smoke: number,
    temp_delta: number
  ): void;
  set_smoke_rake(
    mode: number,
    bands: number,
    x: number,
    y: number,
    length: number,
    angle: number,
    intensity: number,
    pulse_gain: number,
    temp_delta: number
  ): void;
  set_smoke_rake_pulse(gain: number): void;
  trigger_dye_pulse(
    intensity: number,
    nx_pos: number,
    ny_pos: number,
    radius_cells: number,
    temp_delta: number
  ): void;
  step(dt: number, substeps: number): void;
  sample_point(nx_pos: number, ny_pos: number): number;
  sample_len(): number;
  field_a_ptr(): number;
  field_a_len(): number;
  field_b_ptr(): number;
  field_b_len(): number;
  field_c_ptr(): number;
  field_c_len(): number;
  indoor_ptr(): number;
  indoor_len(): number;
  base_wall_ptr(): number;
  base_wall_len(): number;
  stats_ptr(): number;
  stats_len(): number;
  free(): void;
}

interface WasmInitOutput {
  memory: WebAssembly.Memory;
}

interface WasmExports {
  default: (opts: { module_or_path: string }) => Promise<WasmInitOutput>;
  WindEngine: new (nx: number, ny: number) => RawWindEngine;
}

let loadedMod: Promise<{ mod: WasmExports; memory: WebAssembly.Memory }> | null = null;

async function loadWasmModule(): Promise<{ mod: WasmExports; memory: WebAssembly.Memory }> {
  if (!loadedMod) {
    loadedMod = (async () => {
      const origin = window.location.origin;
      const mod = (await import(
        /* webpackIgnore: true */ /* turbopackIgnore: true */ `${origin}/wasm/wind_engine.js`
      )) as WasmExports;
      const initOut = await mod.default({
        module_or_path: `${origin}/wasm/wind_engine_bg.wasm`,
      });
      return { mod, memory: initOut.memory };
    })();
  }
  return loadedMod;
}

export function packFixtures(fixtures: Fixture[]): Float32Array {
  const stride = 12;
  const arr = new Float32Array(fixtures.length * stride);
  for (let i = 0; i < fixtures.length; i++) {
    const f = fixtures[i];
    const o = i * stride;
    arr[o] = f.id;
    arr[o + 1] = FIXTURE_KIND_CODE[f.kind];
    arr[o + 2] = f.x;
    arr[o + 3] = f.y;
    arr[o + 4] = f.width;
    arr[o + 5] = f.height;
    arr[o + 6] = f.angle;
    arr[o + 7] = f.enabled ? 1 : 0;
    arr[o + 8] = f.openRatio;
    arr[o + 9] = f.targetTemp;
    arr[o + 10] = f.power;
    arr[o + 11] = AC_MODE_CODE[f.acMode] + (f.autoSwing ? 16 : 0);
  }
  return arr;
}

export function parseStatsBuffer(
  s: Float32Array | ArrayLike<number>,
  len: number = s.length
): SimStats {
  const read = (idx: number): number => {
    if (idx >= len) return 0;
    const v = s[idx];
    return typeof v === 'number' && Number.isFinite(v) ? v : 0;
  };
  return {
    avgTemp: read(0),
    minTemp: read(1),
    maxTemp: read(2),
    avgRh: read(3),
    maxRh: read(4),
    avgSpeed: read(5),
    maxSpeed: read(6),
    comfortPct: read(7),
    condensationPct: read(8),
    simTime: read(9),
    indoorCells: read(10),
    avgDewPoint: read(11),
    moldRiskPct: read(12),
    stagnantPct: read(13),
    smokeAvg: read(14),
    wakeDragProxy: read(15),
    cd: read(16),
    cdFront: read(17),
    cdRear: read(18),
    cl: read(19),
    forceX: read(20),
    forceY: read(21),
    minAirGapCells: read(22),
    movingGroundSpeed: read(23),
  };
}

export class WindEngineClient {
  private raw: RawWindEngine;
  private memory: WebAssembly.Memory;
  public readonly nx: number;
  public readonly ny: number;

  private constructor(raw: RawWindEngine, memory: WebAssembly.Memory) {
    this.raw = raw;
    this.memory = memory;
    this.nx = raw.width();
    this.ny = raw.height();
  }

  static async create(nx = 240, ny = 150): Promise<WindEngineClient> {
    const { mod, memory } = await loadWasmModule();
    return new WindEngineClient(new mod.WindEngine(nx, ny), memory);
  }

  setEnvironment(env: EnvSettings): void {
    this.raw.set_environment(
      env.domainWidthM,
      env.outdoorTemp,
      env.outdoorRh,
      env.windSpeed,
      env.windAngle,
      env.vorticity,
      env.insulation,
      env.gravityMode,
      env.thermalSpeed
    );
  }

  clearWalls(): void {
    this.raw.clear_walls();
  }

  setSolidGroundY(yNorm: number): void {
    const clamped = Number.isFinite(yNorm) ? Math.max(0, Math.min(1, yNorm)) : 1.0;
    if (typeof this.raw.set_solid_ground_y === 'function') {
      this.raw.set_solid_ground_y(clamped);
    }
  }

  setSolidCeilingY(yNorm: number): void {
    const clamped = Number.isFinite(yNorm) ? Math.max(0, Math.min(1, yNorm)) : 0.0;
    if (typeof this.raw.set_solid_ceiling_y === 'function') {
      this.raw.set_solid_ceiling_y(clamped);
    }
  }

  setMovingGround(enabled: boolean): void {
    if (typeof this.raw.set_moving_ground === 'function') {
      this.raw.set_moving_ground(Boolean(enabled));
    }
  }

  setMovingGroundSpeed(speedMs: number): void {
    const safe = Number.isFinite(speedMs) ? speedMs : 0;
    if (typeof this.raw.set_moving_ground_speed === 'function') {
      this.raw.set_moving_ground_speed(safe);
    }
  }

  preserveAirGap(minGapCells = 3, maxBridgeWidthCells = 4): number {
    if (typeof this.raw.preserve_air_gap === 'function') {
      return this.raw.preserve_air_gap(minGapCells, maxBridgeWidthCells);
    }
    return 0;
  }

  measureAirGapCells(): number {
    if (typeof this.raw.measure_air_gap_cells === 'function') {
      return this.raw.measure_air_gap_cells();
    }
    return 0;
  }

  paintWallSegment(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    radiusCells = 1.45,
    solid = true
  ): void {
    this.raw.paint_wall_segment(x0, y0, x1, y1, radiusCells, solid);
  }

  importFloorplan(
    rgba: Uint8Array,
    imgW: number,
    imgH: number,
    threshold: number,
    invert: boolean,
    cleanLevel: number,
    thicken: number,
    margin = 0.07
  ): number {
    return this.raw.import_floorplan(
      rgba,
      imgW,
      imgH,
      threshold,
      invert,
      cleanLevel,
      thicken,
      margin
    );
  }

  setFixtures(fixtures: Fixture[]): void {
    this.raw.set_fixtures_packed(packFixtures(fixtures));
  }

  resetFields(indoorTemp: number, indoorRh: number): void {
    this.raw.reset_fields(indoorTemp, indoorRh);
  }

  injectPointer(
    nxPos: number,
    nyPos: number,
    vx: number,
    vy: number,
    radiusCells = 6.5,
    addSmoke = 0.45,
    tempDelta = 0
  ): void {
    this.raw.inject_pointer(nxPos, nyPos, vx, vy, radiusCells, addSmoke, tempDelta);
  }

  setSmokeRake(opts: {
    mode: 0 | 1 | 2;
    bands?: number;
    x?: number;
    y?: number;
    length?: number;
    angle?: number;
    intensity?: number;
    pulseGain?: number;
    tempDelta?: number;
  }): void {
    this.raw.set_smoke_rake(
      opts.mode,
      opts.bands ?? 7,
      opts.x ?? 0.5,
      opts.y ?? 0.5,
      opts.length ?? 0.25,
      opts.angle ?? Math.PI * 0.5,
      opts.intensity ?? 0.85,
      opts.pulseGain ?? 1.0,
      opts.tempDelta ?? 0
    );
  }

  setSmokeRakePulse(gain: number): void {
    this.raw.set_smoke_rake_pulse(gain);
  }

  triggerDyePulse(
    intensity = 1.0,
    nxPos = -1,
    nyPos = -1,
    radiusCells = 8.0,
    tempDelta = 0
  ): void {
    this.raw.trigger_dye_pulse(intensity, nxPos, nyPos, radiusCells, tempDelta);
  }

  step(dt: number, substeps = 1): void {
    this.raw.step(dt, substeps);
  }

  /** Zero-copy TypedArray views into WASM memory for direct WebGPU upload. */
  fieldViews(): {
    fieldA: Float32Array;
    fieldB: Float32Array;
    fieldC: Float32Array;
    indoorMask: Uint8Array;
  } {
    const buf = this.memory.buffer;
    return {
      fieldA: new Float32Array(buf, this.raw.field_a_ptr(), this.raw.field_a_len()),
      fieldB: new Float32Array(buf, this.raw.field_b_ptr(), this.raw.field_b_len()),
      fieldC: new Float32Array(buf, this.raw.field_c_ptr(), this.raw.field_c_len()),
      indoorMask: new Uint8Array(buf, this.raw.indoor_ptr(), this.raw.indoor_len()),
    };
  }

  readStats(): SimStats {
    const len = this.raw.stats_len();
    const s = new Float32Array(this.memory.buffer, this.raw.stats_ptr(), len);
    return parseStatsBuffer(s, len);
  }

  samplePoint(nxPos: number, nyPos: number): PointSample {
    const ptr = this.raw.sample_point(nxPos, nyPos);
    const arr = new Float32Array(this.memory.buffer, ptr, this.raw.sample_len());
    return {
      u: arr[0],
      v: arr[1],
      speed: arr[2],
      temp: arr[3],
      rh: arr[4],
      dewPoint: arr[5],
      comfort: arr[6],
      isIndoor: arr[7] > 0.5,
      isSolid: arr[8] > 0.5,
      dewRisk: arr[9],
    };
  }

  dispose(): void {
    this.raw.free();
  }
}
