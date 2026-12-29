/**
 * Geometry hit-testing, fixture factories, scene serialization, and
 * Director Showcase choreography helpers for Bebou Wind.
 */
import type {
  DomainAspect,
  EnvSettings,
  Fixture,
  FixtureKind,
  ForceAnchor,
  RoomLabel,
  SceneDecor,
  SensorProbe,
  SerializedScene,
  ShaderFxConfig,
  ShaderPresetId,
  UnitSystem,
  ViewMode,
  VisualTheme,
  WallSegment,
  WheelAnchor,
} from './types';

export const DOMAIN_GRIDS: Record<DomainAspect, { nx: number; ny: number; ratio: number }> = {
  '16:10': { nx: 240, ny: 150, ratio: 1.6 },
  '9:16': { nx: 144, ny: 256, ratio: 9 / 16 },
};

export const DEFAULT_SHADER_FX: ShaderFxConfig = {
  smokePlume: 1.0,
  schlieren: 0.35,
  pressureRim: 0.55,
  vortexGlow: 0.55,
  condensation: 1.0,
  deadZone: 0.7,
  backdropDim: 0.0,
  ribbonStyle: 'auto',
  ambientParticles: 1.0,
  smokeRake: {
    enabled: false,
    mode: 'upwind',
    bands: 7,
    x: 0.5,
    y: 0.5,
    length: 0.25,
    angle: Math.PI * 0.5,
    intensity: 0.85,
    pulsePeriodSec: 0,
    pulsePhaseOffsetSec: 0,
    tempDelta: 0,
  },
};

export const SHADER_PRESETS: Record<ShaderPresetId, Partial<ShaderFxConfig>> = {
  baseline: {
    smokePlume: 0.85,
    schlieren: 0.25,
    pressureRim: 0.45,
    vortexGlow: 0.45,
    condensation: 0.9,
    deadZone: 0.65,
    backdropDim: 0.0,
    ribbonStyle: 'auto',
    smokeRake: { ...DEFAULT_SHADER_FX.smokeRake, enabled: false },
  },
  aero_rake: {
    smokePlume: 1.45,
    schlieren: 0.35,
    pressureRim: 1.35,
    vortexGlow: 1.25,
    condensation: 0.25,
    deadZone: 0.1,
    backdropDim: 0.14,
    ribbonStyle: 'ink',
    maskExterior: false,
    ambientParticles: 0.18,
    smokeRake: {
      ...DEFAULT_SHADER_FX.smokeRake,
      enabled: true,
      mode: 'upwind',
      bands: 8,
      intensity: 1.2,
      pulsePeriodSec: 2.0,
    },
  },
  mold_bloom: {
    smokePlume: 0.85,
    schlieren: 0.2,
    pressureRim: 0.15,
    vortexGlow: 0.25,
    condensation: 1.4,
    deadZone: 1.3,
    backdropDim: 0.08,
    ribbonStyle: 'ink',
    ambientParticles: 0.85,
    smokeRake: { ...DEFAULT_SHADER_FX.smokeRake, enabled: false },
  },
  schlieren: {
    smokePlume: 1.05,
    schlieren: 1.25,
    pressureRim: 0.55,
    vortexGlow: 0.65,
    condensation: 0.7,
    deadZone: 0.5,
    backdropDim: 0.06,
    ribbonStyle: 'ink',
    smokeRake: { ...DEFAULT_SHADER_FX.smokeRake, enabled: false },
  },
  xray_wipe: {
    smokePlume: 1.1,
    schlieren: 0.45,
    pressureRim: 0.7,
    vortexGlow: 0.7,
    condensation: 1.05,
    deadZone: 0.8,
    backdropDim: 0.12,
    ribbonStyle: 'ink',
    smokeRake: { ...DEFAULT_SHADER_FX.smokeRake, enabled: false },
  },
};

export function cToF(tempC: number): number {
  return tempC * 1.8 + 32;
}

export function formatTemp(tempC: number, units: UnitSystem = 'metric', decimals = 1): string {
  if (units === 'imperial') {
    return `${cToF(tempC).toFixed(decimals)}°F`;
  }
  return `${tempC.toFixed(decimals)}°C`;
}

export function formatTempShort(tempC: number, units: UnitSystem = 'metric'): string {
  if (units === 'imperial') {
    return `${Math.round(cToF(tempC))}°F`;
  }
  return `${Math.round(tempC)}°C`;
}

export function formatSpeed(speedMs: number, units: UnitSystem = 'metric', decimals = 1): string {
  if (units === 'imperial') {
    return `${(speedMs * 2.236936).toFixed(decimals)} mph`;
  }
  return `${speedMs.toFixed(decimals)} m/s`;
}

export function formatAeroCoeff(value: number, signed = false, decimals = 2): string {
  const safe = Number.isFinite(value) ? value : 0;
  const rounded = Math.abs(safe) < 0.5 * Math.pow(10, -decimals) ? 0 : safe;
  const absStr = Math.abs(rounded).toFixed(decimals);
  if (signed) {
    if (rounded > 0) return `+${absStr}`;
    if (rounded < 0) return `-${absStr}`;
    return absStr;
  }
  return rounded < 0 ? `-${absStr}` : absStr;
}

export function liftDirectionLabel(cl: number, deadband = 0.03): 'Lift' | 'Downforce' | 'Neutral' {
  if (!Number.isFinite(cl)) return 'Neutral';
  if (cl > deadband) return 'Lift';
  if (cl < -deadband) return 'Downforce';
  return 'Neutral';
}

/**
 * Compute wheel rotation angle in radians for a rolling-road wind tunnel.
 * When oncoming air moves left-to-right (+groundSpeedMs), the vehicle faces left,
 * so the tire contact patch moves right (+x) and the wheel rotates counter-clockwise (-rad).
 */
export function computeWheelAngle(
  simTime: number,
  groundSpeedMs: number,
  domainWidthM: number,
  wheelRadiusNormH: number,
  aspectRatio: number,
  reducedMotion = false
): number {
  if (
    reducedMotion ||
    !Number.isFinite(simTime) ||
    !Number.isFinite(groundSpeedMs) ||
    Math.abs(groundSpeedMs) < 0.01
  ) {
    return 0;
  }
  const domainHeightM = domainWidthM / Math.max(aspectRatio, 0.25);
  const radiusM = Math.max(0.05, wheelRadiusNormH * domainHeightM);
  const omega = -groundSpeedMs / radiusM;
  return (simTime * omega) % (Math.PI * 2);
}

function rasterizeWallSegments(walls: WallSegment[], nx: number, ny: number): Uint8Array {
  const solid = new Uint8Array(nx * ny);
  for (const w of walls) {
    const px0 = w.x0 * nx;
    const py0 = w.y0 * ny;
    const px1 = w.x1 * nx;
    const py1 = w.y1 * ny;
    const rad = Math.max(0.5, w.thickness ?? 1.5);
    const r2 = rad * rad;
    const minIx = Math.max(0, Math.floor(Math.min(px0, px1) - rad - 1));
    const maxIx = Math.min(nx - 1, Math.ceil(Math.max(px0, px1) + rad + 1));
    const minIy = Math.max(0, Math.floor(Math.min(py0, py1) - rad - 1));
    const maxIy = Math.min(ny - 1, Math.ceil(Math.max(py0, py1) + rad + 1));
    const dx = px1 - px0;
    const dy = py1 - py0;
    const len2 = dx * dx + dy * dy;
    for (let iy = minIy; iy <= maxIy; iy++) {
      const cy = iy + 0.5;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const cx = ix + 0.5;
        let t = 0;
        if (len2 > 1e-6) {
          t = Math.max(0, Math.min(1, ((cx - px0) * dx + (cy - py0) * dy) / len2));
        }
        const qx = px0 + t * dx;
        const qy = py0 + t * dy;
        const d2 = (cx - qx) * (cx - qx) + (cy - qy) * (cy - qy);
        if (d2 <= r2) {
          solid[iy * nx + ix] = 1;
        }
      }
    }
  }
  return solid;
}

/**
 * Counts fluid cells strictly enclosed inside solid wall bodies (not reachable from
 * the domain perimeter). Used to verify solid wind-tunnel silhouettes have zero hollow pockets.
 */
export function countEnclosedSolidHoles(walls: WallSegment[], nx: number, ny: number): number {
  const solid = rasterizeWallSegments(walls, nx, ny);
  const visited = new Uint8Array(nx * ny);
  const queue = new Int32Array(nx * ny);
  let head = 0;
  let tail = 0;
  const push = (idx: number) => {
    if (solid[idx] === 0 && visited[idx] === 0) {
      visited[idx] = 1;
      queue[tail++] = idx;
    }
  };
  for (let x = 0; x < nx; x++) {
    push(x);
    push((ny - 1) * nx + x);
  }
  for (let y = 0; y < ny; y++) {
    push(y * nx);
    push(y * nx + (nx - 1));
  }
  while (head < tail) {
    const idx = queue[head++];
    const x = idx % nx;
    const y = (idx - x) / nx;
    if (x > 0) push(idx - 1);
    if (x + 1 < nx) push(idx + 1);
    if (y > 0) push(idx - nx);
    if (y + 1 < ny) push(idx + nx);
  }
  let holes = 0;
  for (let i = 0; i < solid.length; i++) {
    if (solid[i] === 0 && visited[i] === 0) holes++;
  }
  return holes;
}

/**
 * Rasterizes preset wall segments identically to Rust `paint_wall_segment` and measures
 * the minimum/maximum open vertical fluid channel (in grid cells) between two stacked
 * solid bodies (e.g. car roof and roof box) within the normalized region `[xMin..xMax, yMin..yMax]`.
 */
export function measurePresetVerticalGapCells(
  walls: WallSegment[],
  nx: number,
  ny: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number
): { stackedColumns: number; openColumns: number; bridgedColumns: number; minGapCells: number; maxGapCells: number } {
  const solid = rasterizeWallSegments(walls, nx, ny);

  const colStart = Math.max(0, Math.floor(xMin * nx));
  const colEnd = Math.min(nx - 1, Math.ceil(xMax * nx));
  const rowStart = Math.max(0, Math.floor(yMin * ny));
  const rowEnd = Math.min(ny - 1, Math.ceil(yMax * ny));

  let stackedColumns = 0;
  let openColumns = 0;
  let bridgedColumns = 0;
  let minGapCells = Number.POSITIVE_INFINITY;
  let maxGapCells = 0;

  for (let ix = colStart; ix <= colEnd; ix++) {
    // Find distinct solid vertical runs within [rowStart..rowEnd]
    const runs: Array<[number, number]> = [];
    let inSolid = false;
    let runStart = 0;
    for (let iy = rowStart; iy <= rowEnd; iy++) {
      const s = solid[iy * nx + ix] === 1;
      if (s && !inSolid) {
        inSolid = true;
        runStart = iy;
      } else if (!s && inSolid) {
        inSolid = false;
        runs.push([runStart, iy - 1]);
      }
    }
    if (inSolid) {
      runs.push([runStart, rowEnd]);
    }
    if (runs.length >= 2) {
      stackedColumns++;
      const gap = runs[1][0] - runs[0][1] - 1;
      if (gap > 0) {
        openColumns++;
        if (gap < minGapCells) minGapCells = gap;
        if (gap > maxGapCells) maxGapCells = gap;
      } else {
        bridgedColumns++;
      }
    } else if (runs.length === 1) {
      // Single merged vertical wall across the entire window indicates bridging
      stackedColumns++;
      bridgedColumns++;
    }
  }

  return {
    stackedColumns,
    openColumns,
    bridgedColumns,
    minGapCells: openColumns > 0 ? minGapCells : 0,
    maxGapCells,
  };
}

export type HitTarget =
  | { type: 'fixture'; id: number; handle: 'body' | 'rotate' | 'resize' }
  | { type: 'probe'; id: number }
  | null;

export function createFixture(kind: FixtureKind, id: number, x: number, y: number): Fixture {
  switch (kind) {
    case 'window':
      return {
        id,
        kind,
        label: `Window ${id}`,
        x,
        y,
        width: 0.14,
        height: 0.03,
        angle: 0,
        enabled: true,
        openRatio: 1.0,
        targetTemp: 20,
        power: 1,
        acMode: 'cool',
        autoSwing: false,
      };
    case 'door':
      return {
        id,
        kind,
        label: `Door ${id}`,
        x,
        y,
        width: 0.095,
        height: 0.03,
        angle: Math.PI * 0.5,
        enabled: true,
        openRatio: 1.0,
        targetTemp: 20,
        power: 1,
        acMode: 'cool',
        autoSwing: false,
      };
    case 'ac':
      return {
        id,
        kind,
        label: `AC Unit ${id}`,
        x,
        y,
        width: 0.075,
        height: 0.03,
        angle: Math.PI * 0.5,
        enabled: true,
        openRatio: 1,
        targetTemp: 18,
        power: 3.6,
        acMode: 'cool',
        autoSwing: true,
      };
    case 'heater':
      return {
        id,
        kind,
        label: `Heater ${id}`,
        x,
        y,
        width: 0.085,
        height: 0.03,
        angle: 0,
        enabled: true,
        openRatio: 1,
        targetTemp: 58,
        power: 1.65,
        acMode: 'heat',
        autoSwing: false,
      };
    case 'floorHeat':
      return {
        id,
        kind,
        label: `Floor Heat ${id}`,
        x,
        y,
        width: 0.2,
        height: 0.25,
        angle: 0,
        enabled: true,
        openRatio: 1,
        targetTemp: 31,
        power: 1.1,
        acMode: 'heat',
        autoSwing: false,
      };
    case 'humidifier':
      return {
        id,
        kind,
        label: `Steam ${id}`,
        x,
        y,
        width: 0.055,
        height: 0.055,
        angle: 0,
        enabled: true,
        openRatio: 1,
        targetTemp: 39,
        power: 1.9,
        acMode: 'heat',
        autoSwing: false,
      };
    case 'exhaustFan':
      return {
        id,
        kind,
        label: `Exhaust Fan ${id}`,
        x,
        y,
        width: 0.06,
        height: 0.06,
        angle: Math.PI,
        enabled: true,
        openRatio: 1,
        targetTemp: 20,
        power: 3.2,
        acMode: 'fan',
        autoSwing: false,
      };
  }
}

export function cycleOpenRatio(current: number): number {
  if (current < 0.08) return 1.0;
  if (current > 0.85) return 0.45;
  return 0.0;
}

export function openStateLabel(kind: FixtureKind, openRatio: number): string {
  if (openRatio < 0.08) return 'Closed';
  if (openRatio < 0.85) return kind === 'door' ? 'Ajar' : 'Cracked';
  return 'Open';
}

export function hitTestCanvas(
  px: number,
  py: number,
  width: number,
  height: number,
  fixtures: Fixture[],
  probes: SensorProbe[],
  selectedId: number | null
): HitTarget {
  // 1. Check active selected fixture's rotate/resize handles first
  if (selectedId !== null) {
    const sel = fixtures.find((f) => f.id === selectedId);
    if (sel) {
      const cx = sel.x * width;
      const cy = sel.y * height;
      if (sel.kind === 'floorHeat') {
        const hw = sel.width * width * 0.5;
        const hh = sel.height * height * 0.5;
        const cos = Math.cos(sel.angle);
        const sin = Math.sin(sel.angle);
        const hx = cx + hw * cos - hh * sin;
        const hy = cy + hw * sin + hh * cos;
        if (Math.hypot(px - hx, py - hy) <= 13) {
          return { type: 'fixture', id: sel.id, handle: 'resize' };
        }
      } else if (sel.kind === 'ac' || sel.kind === 'heater') {
        const dist = sel.kind === 'ac' ? 32 : 28;
        const hx = cx + Math.cos(sel.angle) * dist;
        const hy = cy + Math.sin(sel.angle) * dist;
        if (Math.hypot(px - hx, py - hy) <= 13) {
          return { type: 'fixture', id: sel.id, handle: 'rotate' };
        }
      }
    }
  }

  // 2. Check probes
  for (let i = probes.length - 1; i >= 0; i--) {
    const pr = probes[i];
    if (Math.hypot(px - pr.x * width, py - pr.y * height) <= 16) {
      return { type: 'probe', id: pr.id };
    }
  }

  // 3. Check non-floorHeat fixtures (smaller, on top)
  for (let i = fixtures.length - 1; i >= 0; i--) {
    const f = fixtures[i];
    if (f.kind === 'floorHeat') continue;
    const cx = f.x * width;
    const cy = f.y * height;

    if (f.kind === 'window' || f.kind === 'door') {
      const half = 0.5 * f.width * width;
      const cos = Math.cos(-f.angle);
      const sin = Math.sin(-f.angle);
      const lx = (px - cx) * cos - (py - cy) * sin;
      const ly = (px - cx) * sin + (py - cy) * cos;
      if (Math.abs(lx) <= half + 10 && Math.abs(ly) <= 16) {
        return { type: 'fixture', id: f.id, handle: 'body' };
      }
    } else if (f.kind === 'ac' || f.kind === 'heater') {
      const span = Math.max(28, f.width * width);
      const cos = Math.cos(-f.angle);
      const sin = Math.sin(-f.angle);
      const lx = (px - cx) * cos - (py - cy) * sin;
      const ly = (px - cx) * sin + (py - cy) * cos;
      if (Math.abs(lx) <= 16 && Math.abs(ly) <= span * 0.5 + 8) {
        return { type: 'fixture', id: f.id, handle: 'body' };
      }
    } else {
      if (Math.hypot(px - cx, py - cy) <= 16) {
        return { type: 'fixture', id: f.id, handle: 'body' };
      }
    }
  }

  // 4. Check floor heating rectangles last (supports rotated wall/floor OBBs)
  for (let i = fixtures.length - 1; i >= 0; i--) {
    const f = fixtures[i];
    if (f.kind !== 'floorHeat') continue;
    const cx = f.x * width;
    const cy = f.y * height;
    const hw = f.width * width * 0.5;
    const hh = f.height * height * 0.5;
    const cos = Math.cos(-f.angle);
    const sin = Math.sin(-f.angle);
    const lx = (px - cx) * cos - (py - cy) * sin;
    const ly = (px - cx) * sin + (py - cy) * cos;
    if (Math.abs(lx) <= hw && Math.abs(ly) <= hh) {
      return { type: 'fixture', id: f.id, handle: 'body' };
    }
  }

  return null;
}

/** Orthogonal snap helper for crisp architectural wall drawing (Shift unlocks free angle). */
export function snapWallEnd(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  freeAngle: boolean
): { x1: number; y1: number } {
  if (freeAngle) return { x1, y1 };
  const dx = x1 - x0;
  const dy = y1 - y0;
  const ang = Math.atan2(dy, dx);
  const snapped = Math.round(ang / (Math.PI / 4)) * (Math.PI / 4);
  const len = Math.hypot(dx, dy);
  return {
    x1: Math.max(0.02, Math.min(0.98, x0 + Math.cos(snapped) * len)),
    y1: Math.max(0.02, Math.min(0.98, y0 + Math.sin(snapped) * len)),
  };
}

export function serializeScene(
  name: string,
  env: EnvSettings,
  walls: WallSegment[],
  fixtures: Fixture[],
  probes: SensorProbe[],
  rooms: RoomLabel[],
  decor?: SceneDecor[],
  aeroMeta?: {
    solidGroundY?: number;
    solidCeilingY?: number;
    windTunnel?: boolean;
    rollingRoad?: boolean;
    preserveAirGapCells?: number;
    wheels?: WheelAnchor[];
    forceAnchor?: ForceAnchor;
  }
): string {
  const payload: SerializedScene = {
    version: 1,
    name,
    env,
    walls,
    fixtures,
    probes: probes.map((p) => ({ id: p.id, label: p.label, x: p.x, y: p.y })),
    rooms,
    ...(decor && decor.length > 0 ? { decor } : {}),
    ...(aeroMeta?.solidGroundY !== undefined && aeroMeta.solidGroundY < 0.999
      ? { solidGroundY: aeroMeta.solidGroundY }
      : {}),
    ...(aeroMeta?.solidCeilingY !== undefined && aeroMeta.solidCeilingY > 0.001
      ? { solidCeilingY: aeroMeta.solidCeilingY }
      : {}),
    ...(aeroMeta?.windTunnel ? { windTunnel: true } : {}),
    ...(aeroMeta?.rollingRoad !== undefined ? { rollingRoad: aeroMeta.rollingRoad } : {}),
    ...(aeroMeta?.preserveAirGapCells ? { preserveAirGapCells: aeroMeta.preserveAirGapCells } : {}),
    ...(aeroMeta?.wheels && aeroMeta.wheels.length > 0 ? { wheels: aeroMeta.wheels } : {}),
    ...(aeroMeta?.forceAnchor ? { forceAnchor: aeroMeta.forceAnchor } : {}),
  };
  return JSON.stringify(payload, null, 2);
}

export function parseSerializedScene(raw: string): SerializedScene | null {
  try {
    const parsed = JSON.parse(raw) as Partial<SerializedScene>;
    if (
      parsed.version !== 1 ||
      !parsed.env ||
      !Array.isArray(parsed.walls) ||
      !Array.isArray(parsed.fixtures)
    ) {
      return null;
    }
    return {
      version: 1,
      name: typeof parsed.name === 'string' ? parsed.name : 'Imported Scene',
      env: parsed.env,
      walls: parsed.walls,
      fixtures: parsed.fixtures,
      probes: Array.isArray(parsed.probes) ? parsed.probes : [],
      rooms: Array.isArray(parsed.rooms) ? parsed.rooms : [],
      ...(Array.isArray(parsed.decor) ? { decor: parsed.decor } : {}),
      ...(parsed.aspect === '9:16' || parsed.aspect === '16:10' ? { aspect: parsed.aspect } : {}),
      ...(typeof parsed.solidGroundY === 'number' && Number.isFinite(parsed.solidGroundY)
        ? { solidGroundY: parsed.solidGroundY }
        : {}),
      ...(typeof parsed.solidCeilingY === 'number' && Number.isFinite(parsed.solidCeilingY)
        ? { solidCeilingY: parsed.solidCeilingY }
        : {}),
      ...(typeof parsed.windTunnel === 'boolean' ? { windTunnel: parsed.windTunnel } : {}),
      ...(typeof parsed.rollingRoad === 'boolean' ? { rollingRoad: parsed.rollingRoad } : {}),
      ...(typeof parsed.preserveAirGapCells === 'number' && Number.isFinite(parsed.preserveAirGapCells)
        ? { preserveAirGapCells: parsed.preserveAirGapCells }
        : {}),
      ...(Array.isArray(parsed.wheels) ? { wheels: parsed.wheels } : {}),
      ...(parsed.forceAnchor &&
      typeof parsed.forceAnchor.x === 'number' &&
      typeof parsed.forceAnchor.y === 'number'
        ? { forceAnchor: parsed.forceAnchor }
        : {}),
    };
  } catch {
    return null;
  }
}

export function windCompassCardinal(rad: number): string {
  // rad = direction wind blows TOWARD (0 = East, PI/2 = South)
  const deg = (((rad * 180) / Math.PI) % 360 + 360) % 360;
  const dirs = ['E', 'SE', 'S', 'SW', 'W', 'NW', 'N', 'NE'];
  return dirs[Math.round(deg / 45) % 8];
}

export interface DirectorCue {
  atSec: number;
  label: string;
  viewMode?: ViewMode;
  theme?: VisualTheme;
  toggleDoorOpen?: number;
  toggleWindowOpen?: number;
  acEnabled?: boolean;
  heaterEnabled?: boolean;
  windSpeed?: number;
}

/** Built-in choreographed broadcast sequence for 1-click epic demo videos. */
export const DIRECTOR_SCRIPT: DirectorCue[] = [
  { atSec: 0.0, label: 'Cross-breeze & AC plume', viewMode: 'composite', theme: 'tunnel', acEnabled: true },
  { atSec: 3.6, label: 'Thermal IR camera', viewMode: 'thermal' },
  { atSec: 7.2, label: 'Shut interior door -> airflow reroutes', viewMode: 'airflow', toggleDoorOpen: 0.0 },
  { atSec: 10.6, label: 'Open door -> pressure rush', toggleDoorOpen: 1.0 },
  { atSec: 13.5, label: 'Humidity & steam tracking', viewMode: 'humidity' },
  { atSec: 17.0, label: 'Studio Light composite', viewMode: 'composite', theme: 'light' },
];
