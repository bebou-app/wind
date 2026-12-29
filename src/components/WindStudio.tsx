'use client';

import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Canvas2DFluidFallback } from '@/lib/fallbackRenderer';
import {
  DEFAULT_SHADER_FX,
  DIRECTOR_SCRIPT,
  DOMAIN_GRIDS,
  SHADER_PRESETS,
  createFixture,
  cycleOpenRatio,
  formatAeroCoeff,
  formatSpeed,
  formatTemp,
  formatTempShort,
  hitTestCanvas,
  liftDirectionLabel,
  openStateLabel,
  parseSerializedScene,
  serializeScene,
  snapWallEnd,
  type HitTarget,
} from '@/lib/helpers';
import { drawOverlay } from '@/lib/overlayRenderer';
import { PRESET_SCENES, WEATHER_PRESETS } from '@/lib/presets';
import {
  generateSampleBlueprintDataUrl,
  startCanvasRecording,
  type ActiveRecording,
} from '@/lib/recorder';
import {
  WALL_VISIBILITY_ALPHA,
  type AcMode,
  type CameraState,
  type CueLogEntry,
  type DomainAspect,
  type EnvSettings,
  type Fixture,
  type FixtureKind,
  type FloorplanImportConfig,
  type FocusSpotConfig,
  type ForceAnchor,
  type PointSample,
  type PresetScene,
  type RoomLabel,
  type SceneDecor,
  type SensorProbe,
  type SerializedScene,
  type ShaderFxConfig,
  type ShaderPresetId,
  type SimStats,
  type SmokeRakeOptions,
  type ToolId,
  type UnitSystem,
  type ViewMode,
  type VisualTheme,
  type WallSegment,
  type WallVisibility,
  type WheelAnchor,
  type WipeMode,
  type WipeState,
  type WipeViewMode,
} from '@/lib/types';
import { WindEngineClient } from '@/lib/wasm';
import { WebGpuFluidRenderer } from '@/lib/webgpu';
import { ImportPlanModal } from './ImportPlanModal';
import { ProbeSparklines } from './ProbeSparklines';
import { WindCompass } from './WindCompass';

interface GridDims {
  nx: number;
  ny: number;
  aspect: DomainAspect;
}

interface PendingSceneBoot {
  env: EnvSettings;
  walls: WallSegment[];
  fixtures: Fixture[];
  probes: SensorProbe[];
  solidGroundY: number;
  solidCeilingY: number;
  rollingRoad: boolean;
  preserveAirGapCells: number;
  prewarmSec: number;
}

const FIXED_DT = 1 / 60;
const MAX_HISTORY = 48;

function gridDimsForAspect(aspect: DomainAspect): GridDims {
  const g = DOMAIN_GRIDS[aspect];
  return { nx: g.nx, ny: g.ny, aspect };
}

function resolveGridDims(
  params: URLSearchParams | null,
  preset: PresetScene
): GridDims {
  const aspectParam = params?.get('aspect');
  const explicitAspect: DomainAspect | null =
    aspectParam === '9:16' || aspectParam === '16:10' ? aspectParam : null;
  const gridParam = params?.get('grid');
  if (gridParam) {
    const m = /^(\d+)x(\d+)$/i.exec(gridParam.trim());
    if (m) {
      const w = parseInt(m[1], 10);
      const h = parseInt(m[2], 10);
      if (w >= 64 && w <= 512 && h >= 48 && h <= 512) {
        const aspect: DomainAspect = explicitAspect ?? (h > w ? '9:16' : '16:10');
        return { nx: w, ny: h, aspect };
      }
    }
  }
  const aspect: DomainAspect = explicitAspect ?? (preset.aspect === '9:16' ? '9:16' : '16:10');
  return gridDimsForAspect(aspect);
}

const VALID_VIEWS: readonly ViewMode[] = ['composite', 'thermal', 'airflow', 'humidity', 'comfort'];
const VALID_WIPE_VIEWS: readonly WipeViewMode[] = [
  'composite',
  'thermal',
  'airflow',
  'humidity',
  'comfort',
  'raw',
];
const VALID_THEMES: readonly VisualTheme[] = ['light', 'tunnel'];
const VALID_WALL_VIS: readonly WallVisibility[] = ['solid', 'ghost', 'hidden'];
const VALID_SHADER_PRESETS: readonly ShaderPresetId[] = [
  'baseline',
  'aero_rake',
  'mold_bloom',
  'schlieren',
  'xray_wipe',
];

const DEFAULT_WIPE: WipeState = {
  mode: 'off',
  targetView: 'thermal',
  progress: 0,
  angle: 0,
  x: 0.5,
  y: 0.5,
  radius: 0.24,
};

const DEFAULT_CAMERA: CameraState = { zoom: 1, panX: 0.5, panY: 0.5 };

function applyEase(t: number, ease: 'ease-out' | 'ease-in-out' | 'linear' = 'ease-in-out'): number {
  const x = Math.max(0, Math.min(1, t));
  if (ease === 'linear') return x;
  if (ease === 'ease-out') return 1 - Math.pow(1 - x, 3);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

export interface WindStudioProbeSnapshot {
  id: number;
  label: string;
  temp: number;
  rh: number;
  speed: number;
  dewPoint: number;
  dewRisk: number;
}

export interface WindStudioSnapshot {
  simTime: number;
  stats: SimStats;
  probes: WindStudioProbeSnapshot[];
}

export interface WindStudioHandle {
  ready: () => boolean;
  getGridSize: () => { nx: number; ny: number; aspect: DomainAspect };
  listPresets: () => string[];
  loadPreset: (id: string) => boolean;
  loadScene: (scene: PresetScene | SerializedScene) => void;
  setViewMode: (view: ViewMode) => void;
  setTheme: (theme: VisualTheme) => void;
  setVisualTheme: (theme: VisualTheme) => void;
  setCinema: (enabled: boolean) => void;
  setInspectorOpen: (open: boolean) => void;
  setShowChrome: (show: boolean) => void;
  setShowPills: (show: boolean, scale?: number) => void;
  setShowLabels: (show: boolean) => void;
  setShowFixtures: (show: boolean) => void;
  setShowDecor: (show: boolean) => void;
  setBackdrop: (
    url: string | null,
    opts?: {
      wallVisibility?: WallVisibility;
      fieldOpacity?: number;
      showFixtures?: boolean;
      showDecor?: boolean;
    }
  ) => void;
  setWallVisibility: (mode: WallVisibility) => void;
  setSelectedId: (id: number | null) => void;
  setPaused: (paused: boolean) => void;
  setSimSpeed: (speed: 1 | 2 | 4) => void;
  setTimeScale: (scale: number, rampMs?: number) => void;
  setUnits: (units: UnitSystem) => void;
  setFixedTempRange: (range: [number, number] | null) => void;
  setThermalRange: (minC: number | null, maxC?: number | null) => void;
  setDisplay: (patch: {
    particleOpacity?: number;
    trailDecay?: number;
    contourStrength?: number;
    fieldOpacity?: number;
  }) => void;
  setWipe: (patch: Partial<WipeState>) => void;
  animateWipe: (opts: {
    toView: WipeViewMode;
    durationMs?: number;
    mode?: Exclude<WipeMode, 'off'>;
    angle?: number;
    origin?: [number, number];
    radius?: number;
    from?: number;
    stopAt?: number;
    ease?: 'ease-out' | 'ease-in-out' | 'linear';
  }) => Promise<void>;
  animateLoupe: (opts: {
    from: [number, number];
    to: [number, number];
    targetView?: WipeViewMode;
    radius?: number;
    durationMs?: number;
    ease?: 'ease-out' | 'ease-in-out' | 'linear';
  }) => Promise<void>;
  setShaderFx: (patch: Partial<Omit<ShaderFxConfig, 'smokeRake'>> & { smokeRake?: Partial<SmokeRakeOptions> }) => void;
  applyShaderPreset: (preset: ShaderPresetId) => void;
  setBackdropDim: (amount: number, durationMs?: number) => void;
  setFocusSpot: (spot: Partial<FocusSpotConfig> | null, durationMs?: number) => void;
  setSmokeRake: (opts: Partial<SmokeRakeOptions>) => void;
  resetPulseClock: () => void;
  triggerDyePulse: (opts?: {
    intensity?: number;
    x?: number;
    y?: number;
    radiusCells?: number;
    tempDelta?: number;
  }) => void;
  setCamera: (cam: Partial<CameraState>) => void;
  animateCamera: (opts: {
    zoom?: number;
    panX?: number;
    panY?: number;
    durationMs?: number;
    ease?: 'ease-out' | 'ease-in-out' | 'linear';
  }) => Promise<void>;
  getCueLog: () => CueLogEntry[];
  resetCueLog: () => void;
  setEnv: (patch: Partial<EnvSettings>) => void;
  getEnv: () => EnvSettings;
  setRollingRoad: (enabled: boolean) => void;
  getRollingRoad: () => boolean;
  setFixture: (idOrLabel: number | string, patch: Partial<Fixture>) => boolean;
  setFixtures: (fixtures: Fixture[]) => void;
  getFixtures: () => Fixture[];
  warmup: (seconds: number) => WindStudioSnapshot;
  prewarm: (simSeconds: number, trailFrames?: number) => WindStudioSnapshot;
  stepSim: (steps: number, dt?: number) => WindStudioSnapshot;
  resetFluid: (clearTrails?: boolean) => void;
  clearTrails: () => void;
  getStats: () => SimStats;
  getSnapshot: () => WindStudioSnapshot;
  samplePoint: (x: number, y: number) => PointSample | null;
  injectPointer: (
    nx: number,
    ny: number,
    vx: number,
    vy: number,
    radiusCells?: number,
    addSmoke?: number,
    tempDelta?: number
  ) => void;
}

declare global {
  interface Window {
    __windStudio?: WindStudioHandle;
  }
}

function parseUrlBootstrap() {
  if (typeof window === 'undefined') {
    const p0 = PRESET_SCENES[0];
    const backdropUrl = p0.backdropUrl ?? null;
    const wallVisibility: WallVisibility =
      p0.defaultWallVisibility ?? (backdropUrl ? 'hidden' : 'solid');
    return {
      preset: p0,
      gridDims: resolveGridDims(null, p0),
      view: p0.defaultView as ViewMode,
      theme: 'light' as VisualTheme,
      cinema: false,
      inspectorOpen: true,
      paused: false,
      showChrome: true,
      showPills: true,
      pillScale: 1,
      showLabels: true,
      backdropUrl,
      wallVisibility,
      fieldOpacity: 0.22,
      showFixtures: true,
      showDecor: true,
      fixedTempRange: null as [number, number] | null,
      units: 'metric' as UnitSystem,
      fxPreset: null as ShaderPresetId | null,
      smokeRake: false,
      backdropDim: 0,
      timeScale: 1,
      zoom: 1,
      prewarmSec: 0,
    };
  }
  const params = new URLSearchParams(window.location.search);
  const presetParam = params.get('preset');
  const preset =
    (presetParam ? PRESET_SCENES.find((p) => p.id === presetParam) : undefined) ?? PRESET_SCENES[0];
  const viewParam = params.get('view') as ViewMode | null;
  const view =
    viewParam && VALID_VIEWS.includes(viewParam) ? viewParam : preset.defaultView;
  const themeParam = params.get('theme') as VisualTheme | null;
  const theme = themeParam && VALID_THEMES.includes(themeParam) ? themeParam : 'light';
  const unitsParam = params.get('units');
  const units: UnitSystem = unitsParam === 'imperial' ? 'imperial' : 'metric';
  const fxParam = params.get('fx') as ShaderPresetId | null;
  const fxPreset = fxParam && VALID_SHADER_PRESETS.includes(fxParam) ? fxParam : null;
  const dimRaw = parseFloat(params.get('dim') ?? '');
  const backdropDim = Number.isFinite(dimRaw) ? Math.max(0, Math.min(0.55, dimRaw)) : 0;
  const tsRaw = parseFloat(params.get('timeScale') ?? '');
  const timeScale = Number.isFinite(tsRaw) ? Math.max(0.1, Math.min(4, tsRaw)) : 1;
  const zoomRaw = parseFloat(params.get('zoom') ?? '');
  const zoom = Number.isFinite(zoomRaw) ? Math.max(1, Math.min(3, zoomRaw)) : 1;
  const prewarmRaw = parseFloat(params.get('prewarm') ?? '');
  const prewarmSec = Number.isFinite(prewarmRaw) ? Math.max(0, Math.min(45, prewarmRaw)) : 0;
  const pillScaleRaw = parseFloat(params.get('pillScale') ?? '');
  const pillScale =
    Number.isFinite(pillScaleRaw) && pillScaleRaw > 0
      ? Math.max(0.6, Math.min(3.5, pillScaleRaw))
      : 1;
  const backdropParam = params.get('backdrop');
  const backdropUrl =
    backdropParam !== null ? (backdropParam.trim() || null) : (preset.backdropUrl ?? null);
  const wallsParam = params.get('walls') as WallVisibility | null;
  const wallVisibility: WallVisibility =
    wallsParam && VALID_WALL_VIS.includes(wallsParam)
      ? wallsParam
      : preset.defaultWallVisibility ?? (backdropUrl ? 'hidden' : 'solid');
  const fieldOpRaw = parseFloat(params.get('fieldOpacity') ?? '');
  const fieldOpacity =
    Number.isFinite(fieldOpRaw) ? Math.max(0, Math.min(1, fieldOpRaw)) : 0.22;
  const tMinRaw = parseFloat(params.get('tMin') ?? '');
  const tMaxRaw = parseFloat(params.get('tMax') ?? '');
  const fixedTempRange: [number, number] | null =
    Number.isFinite(tMinRaw) && Number.isFinite(tMaxRaw) && tMaxRaw > tMinRaw
      ? [tMinRaw, tMaxRaw]
      : null;
  const hideGizmos = params.get('gizmos') === '0';
  return {
    preset,
    gridDims: resolveGridDims(params, preset),
    view,
    theme,
    cinema: params.get('cinema') === '1',
    inspectorOpen: params.get('panel') !== '0',
    paused: params.get('paused') === '1',
    showChrome: params.get('chrome') !== '0',
    showPills: !hideGizmos && params.get('pills') !== '0',
    pillScale,
    showLabels: !hideGizmos && params.get('labels') !== '0',
    backdropUrl,
    wallVisibility,
    fieldOpacity,
    showFixtures: !hideGizmos && params.get('fixtures') !== '0',
    showDecor: !hideGizmos && params.get('decor') !== '0',
    fixedTempRange,
    units,
    fxPreset,
    smokeRake: params.get('smokeRake') === '1',
    backdropDim,
    timeScale,
    zoom,
    prewarmSec,
  };
}

const DEFAULT_STATS: SimStats = {
  avgTemp: 23,
  minTemp: 18,
  maxTemp: 28,
  avgRh: 52,
  maxRh: 64,
  avgSpeed: 0.4,
  maxSpeed: 1.8,
  comfortPct: 78,
  condensationPct: 0,
  simTime: 0,
  indoorCells: 1000,
  avgDewPoint: 12,
  moldRiskPct: 0,
  stagnantPct: 0,
  smokeAvg: 0,
  wakeDragProxy: 0,
  cd: 0,
  cdFront: 0,
  cdRear: 0,
  cl: 0,
  forceX: 0,
  forceY: 0,
  minAirGapCells: 0,
  movingGroundSpeed: 0,
};

const VIEW_MODES: Array<{ id: ViewMode; label: string; keyHint: string }> = [
  { id: 'composite', label: 'Flow', keyHint: '1' },
  { id: 'thermal', label: 'Thermal IR', keyHint: '2' },
  { id: 'airflow', label: 'Airflow', keyHint: '3' },
  { id: 'humidity', label: 'Humidity', keyHint: '4' },
  { id: 'comfort', label: 'Comfort', keyHint: '5' },
];

const TOOLS: Array<{ id: ToolId; label: string; group: 'edit' | 'hvac' }> = [
  { id: 'interact', label: 'Select', group: 'edit' },
  { id: 'wand', label: 'Wind Wand', group: 'edit' },
  { id: 'wall', label: 'Draw Wall', group: 'edit' },
  { id: 'eraseWall', label: 'Erase Wall', group: 'edit' },
  { id: 'window', label: 'Window', group: 'hvac' },
  { id: 'door', label: 'Door', group: 'hvac' },
  { id: 'ac', label: 'AC Split', group: 'hvac' },
  { id: 'heater', label: 'Heater', group: 'hvac' },
  { id: 'floorHeat', label: 'Floor Heat', group: 'hvac' },
  { id: 'humidifier', label: 'Steam', group: 'hvac' },
  { id: 'exhaustFan', label: 'Exhaust Fan', group: 'hvac' },
  { id: 'probe', label: 'Probe', group: 'hvac' },
];

function ToolGlyph({ id }: { id: ToolId }) {
  switch (id) {
    case 'interact':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7">
          <path d="M5 3.5L15 10.5L10.2 11.4L8.2 16.2L5 3.5Z" strokeLinejoin="round" />
        </svg>
      );
    case 'wand':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round">
          <path d="M3 8.5H12.5C14.2 8.5 15.2 7.4 15.2 6.2C15.2 5 14.2 4 13 4C11.9 4 11.2 4.7 11 5.5" />
          <path d="M3 12H15C16.6 12 17.5 13 17.5 14.2C17.5 15.4 16.5 16.3 15.3 16.3C14.3 16.3 13.6 15.7 13.4 15" />
        </svg>
      );
    case 'wall':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
          <path d="M4 15L16 5" />
        </svg>
      );
    case 'eraseWall':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
          <path d="M4 15.5H16" />
          <path d="M7.5 15.5L14.5 8.5L11 5L4.5 11.5L7.5 15.5Z" />
        </svg>
      );
    case 'window':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7">
          <rect x="3.5" y="4.5" width="13" height="11" rx="1.5" />
          <path d="M10 4.5V15.5M3.5 10H16.5" />
        </svg>
      );
    case 'door':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round">
          <path d="M5 16V4.5L14 7.5" />
          <path d="M5 16H14.5" strokeDasharray="2 2" />
          <path d="M14 7.5A9.5 9.5 0 0 1 14.5 16" strokeDasharray="2 2" />
        </svg>
      );
    case 'ac':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <rect x="2.5" y="4" width="15" height="6.5" rx="2" />
          <path d="M6 13.5C6 15.2 5 16 5 16M10 13.5V16.5M14 13.5C14 15.2 15 16 15 16" />
        </svg>
      );
    case 'heater':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <rect x="3.5" y="8" width="13" height="8" rx="1.5" />
          <path d="M7 8V16M10 8V16M13 8V16M7 5.5C7 4 8 3.5 8 3.5M10 5.5C10 4 11 3.5 11 3.5M13 5.5C13 4 14 3.5 14 3.5" />
        </svg>
      );
    case 'floorHeat':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <path d="M4 5.5H14.5C15.8 5.5 16.5 6.3 16.5 7.2C16.5 8.2 15.8 9 14.5 9H5.5C4.2 9 3.5 9.8 3.5 10.8C3.5 11.8 4.2 12.5 5.5 12.5H14.5C15.8 12.5 16.5 13.3 16.5 14.2C16.5 15.2 15.8 16 14.5 16H4" />
        </svg>
      );
    case 'humidifier':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round">
          <path d="M10 3.5C10 3.5 5 9.2 5 12.4C5 15.1 7.2 17 10 17C12.8 17 15 15.1 15 12.4C15 9.2 10 3.5 10 3.5Z" />
        </svg>
      );
    case 'exhaustFan':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.6">
          <circle cx="10" cy="10" r="6.8" />
          <path d="M10 10L10 5.2M10 10L14.8 10M10 10L10 14.8M10 10L5.2 10" strokeLinecap="round" />
        </svg>
      );
    case 'probe':
      return (
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.7">
          <circle cx="10" cy="8.5" r="3.2" />
          <path d="M10 11.7V17" strokeLinecap="round" />
        </svg>
      );
  }
}

export function WindStudio() {
  const initialPreset = PRESET_SCENES[0];

  // Core UI state
  const [gridDims, setGridDims] = useState<GridDims>(() => parseUrlBootstrap().gridDims);
  const gridDimsRef = useRef<GridDims>(gridDims);
  gridDimsRef.current = gridDims;
  const pendingSceneRef = useRef<PendingSceneBoot | null>(null);

  const [presetId, setPresetId] = useState<string>(initialPreset.id);
  const [env, setEnv] = useState<EnvSettings>(() => ({ ...initialPreset.env }));
  const [walls, setWalls] = useState<WallSegment[]>(() => initialPreset.walls.map((w) => ({ ...w })));
  const [fixtures, setFixtures] = useState<Fixture[]>(() =>
    initialPreset.fixtures.map((f) => ({ ...f }))
  );
  const [probes, setProbes] = useState<SensorProbe[]>(() =>
    initialPreset.probes.map((p) => ({
      ...p,
      historyTemp: [],
      historyRh: [],
      historySpeed: [],
    }))
  );
  const [rooms, setRooms] = useState<RoomLabel[]>(() => initialPreset.rooms.map((r) => ({ ...r })));
  const [decor, setDecor] = useState<SceneDecor[]>(() =>
    (initialPreset.decor ?? []).map((d) => ({ ...d }))
  );
  const [windTunnel, setWindTunnel] = useState<boolean>(() => Boolean(initialPreset.windTunnel));
  const [rollingRoad, setRollingRoad] = useState<boolean>(() => Boolean(initialPreset.rollingRoad));
  const [solidGroundY, setSolidGroundY] = useState<number>(() => initialPreset.solidGroundY ?? 1.0);
  const [solidCeilingY, setSolidCeilingY] = useState<number>(() => initialPreset.solidCeilingY ?? 0.0);
  const [preserveAirGapCells, setPreserveAirGapCells] = useState<number>(
    () => initialPreset.preserveAirGapCells ?? 0
  );
  const [wheels, setWheels] = useState<WheelAnchor[]>(() =>
    (initialPreset.wheels ?? []).map((w) => ({ ...w }))
  );
  const [forceAnchor, setForceAnchor] = useState<ForceAnchor | null>(() =>
    initialPreset.forceAnchor ? { ...initialPreset.forceAnchor } : null
  );
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  const [viewMode, setViewMode] = useState<ViewMode>(initialPreset.defaultView);
  const [theme, setTheme] = useState<VisualTheme>('light');
  const [units, setUnits] = useState<UnitSystem>('metric');
  const [tool, setTool] = useState<ToolId>('interact');
  const [selectedId, setSelectedId] = useState<number | null>(8); // Living AC selected initially
  const [paused, setPaused] = useState(false);
  const [simSpeed, setSimSpeed] = useState<1 | 2 | 4>(1);
  const [cinemaMode, setCinemaMode] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [showChrome, setShowChrome] = useState(true);
  const [showPills, setShowPills] = useState(true);
  const [pillScale, setPillScale] = useState(1);
  const [fixedTempRange, setFixedTempRange] = useState<[number, number] | null>(null);
  const [showShortcuts, setShowShortcuts] = useState(false);

  // Visual tuning & illustrated backdrop compositing
  const [particleOpacity, setParticleOpacity] = useState(0.88);
  const [trailDecay, setTrailDecay] = useState(0.885);
  const [contourStrength, setContourStrength] = useState(0.85);
  const [showLabels, setShowLabels] = useState(true);
  const [backdropUrl, setBackdropUrl] = useState<string | null>(() => initialPreset.backdropUrl ?? null);
  const [wallVisibility, setWallVisibility] = useState<WallVisibility>(
    () => initialPreset.defaultWallVisibility ?? (initialPreset.backdropUrl ? 'hidden' : 'solid')
  );
  const [fieldOpacity, setFieldOpacity] = useState(0.22);
  const [showFixtures, setShowFixtures] = useState(true);
  const [showDecor, setShowDecor] = useState(true);

  useEffect(() => {
    const bootCfg = parseUrlBootstrap();
    const p = bootCfg.preset;
    const nextEnv = { ...p.env };
    const nextWalls = p.walls.map((w) => ({ ...w }));
    const nextFixtures = p.fixtures.map((f) => ({ ...f }));
    const nextProbes = p.probes.map((pr) => ({
      ...pr,
      historyTemp: [],
      historyRh: [],
      historySpeed: [],
    }));
    const nextRooms = p.rooms.map((r) => ({ ...r }));
    const nextDecor = (p.decor ?? []).map((d) => ({ ...d }));
    const nextWindTunnel = Boolean(p.windTunnel);
    const nextRollingRoad = Boolean(p.rollingRoad);
    const nextSolidGroundY = p.solidGroundY ?? 1.0;
    const nextSolidCeilingY = p.solidCeilingY ?? 0.0;
    const nextAirGap = p.preserveAirGapCells ?? 0;
    const nextWheels = (p.wheels ?? []).map((w) => ({ ...w }));
    const nextForceAnchor = p.forceAnchor ? { ...p.forceAnchor } : null;

    if (p.id !== initialPreset.id) {
      setPresetId(p.id);
      setEnv(nextEnv);
      setWalls(nextWalls);
      setFixtures(nextFixtures);
      setProbes(nextProbes);
      setRooms(nextRooms);
      setDecor(nextDecor);
      setWindTunnel(nextWindTunnel);
      setRollingRoad(nextRollingRoad);
      setSolidGroundY(nextSolidGroundY);
      setSolidCeilingY(nextSolidCeilingY);
      setPreserveAirGapCells(nextAirGap);
      setWheels(nextWheels);
      setForceAnchor(nextForceAnchor);
      setSelectedId(bootCfg.showChrome ? (nextFixtures[0]?.id ?? null) : null);
    } else if (!bootCfg.showChrome) {
      setSelectedId(null);
    }
    setViewMode(bootCfg.view);
    setTheme(bootCfg.theme);
    setCinemaMode(bootCfg.cinema);
    setInspectorOpen(bootCfg.inspectorOpen);
    setPaused(bootCfg.paused);
    setShowChrome(bootCfg.showChrome);
    setShowPills(bootCfg.showPills);
    setPillScale(bootCfg.pillScale);
    setShowLabels(bootCfg.showLabels);
    setBackdropUrl(bootCfg.backdropUrl);
    setWallVisibility(bootCfg.wallVisibility);
    setFieldOpacity(bootCfg.fieldOpacity);
    setShowFixtures(bootCfg.showFixtures);
    setShowDecor(bootCfg.showDecor);
    setFixedTempRange(bootCfg.fixedTempRange);
    setUnits(bootCfg.units);
    if (
      bootCfg.gridDims.nx !== gridDimsRef.current.nx ||
      bootCfg.gridDims.ny !== gridDimsRef.current.ny ||
      bootCfg.gridDims.aspect !== gridDimsRef.current.aspect
    ) {
      gridDimsRef.current = bootCfg.gridDims;
      setGridDims(bootCfg.gridDims);
    }

    stateRef.current.env = nextEnv;
    stateRef.current.fixtures = nextFixtures;
    stateRef.current.probes = nextProbes;
    stateRef.current.rooms = nextRooms;
    stateRef.current.decor = nextDecor;
    stateRef.current.windTunnel = nextWindTunnel;
    stateRef.current.rollingRoad = nextRollingRoad;
    stateRef.current.solidGroundY = nextSolidGroundY;
    stateRef.current.solidCeilingY = nextSolidCeilingY;
    stateRef.current.preserveAirGapCells = nextAirGap;
    stateRef.current.wheels = nextWheels;
    stateRef.current.forceAnchor = nextForceAnchor;
    stateRef.current.viewMode = bootCfg.view;
    stateRef.current.theme = bootCfg.theme;
    stateRef.current.units = bootCfg.units;
    stateRef.current.cinemaMode = bootCfg.cinema;
    stateRef.current.paused = bootCfg.paused;
    stateRef.current.showChrome = bootCfg.showChrome;
    stateRef.current.showPills = bootCfg.showPills;
    stateRef.current.pillScale = bootCfg.pillScale;
    stateRef.current.showLabels = bootCfg.showLabels;
    stateRef.current.backdropUrl = bootCfg.backdropUrl;
    stateRef.current.wallVisibility = bootCfg.wallVisibility;
    stateRef.current.fieldOpacity = bootCfg.fieldOpacity;
    stateRef.current.showFixtures = bootCfg.showFixtures;
    stateRef.current.showDecor = bootCfg.showDecor;
    stateRef.current.fixedTempRange = bootCfg.fixedTempRange;
    if (bootCfg.fxPreset) {
      const presetFx = SHADER_PRESETS[bootCfg.fxPreset];
      stateRef.current.shaderFx = {
        ...DEFAULT_SHADER_FX,
        ...presetFx,
        smokeRake: {
          ...DEFAULT_SHADER_FX.smokeRake,
          ...(presetFx.smokeRake ?? {}),
        },
      };
    }
    if (bootCfg.smokeRake) {
      stateRef.current.shaderFx = {
        ...stateRef.current.shaderFx,
        smokeRake: { ...stateRef.current.shaderFx.smokeRake, enabled: true },
      };
    }
    if (bootCfg.backdropDim > 0) {
      stateRef.current.shaderFx = {
        ...stateRef.current.shaderFx,
        backdropDim: bootCfg.backdropDim,
      };
    }
    stateRef.current.timeScale = bootCfg.timeScale;
    stateRef.current.camera = { zoom: bootCfg.zoom, panX: 0.5, panY: 0.5 };
    if (!bootCfg.showChrome) {
      stateRef.current.selectedId = null;
    }
  }, [initialPreset.id]);

  // Respect OS prefers-reduced-motion for spinning wheels & moving belt dashes
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sync = () => {
      setReducedMotion(mq.matches);
      stateRef.current.reducedMotion = mq.matches;
    };
    sync();
    mq.addEventListener?.('change', sync);
    return () => mq.removeEventListener?.('change', sync);
  }, []);

  // Live telemetry
  const [stats, setStats] = useState<SimStats>(DEFAULT_STATS);
  const [hoverSample, setHoverSample] = useState<PointSample | null>(null);
  const [probeSamples, setProbeSamples] = useState<Map<number, PointSample>>(() => new Map());
  const [backendLabel, setBackendLabel] = useState<'WebGPU' | 'Canvas 2D' | 'Loading'>('Loading');

  // Floorplan import state
  const [importOpen, setImportOpen] = useState(false);
  const [importFileName, setImportFileName] = useState('');
  const [importDetectedThresh, setImportDetectedThresh] = useState(0.45);
  const [importConfig, setImportConfig] = useState<FloorplanImportConfig>({
    threshold: 0,
    invert: false,
    cleanLevel: 0.48,
    thicken: 0,
    margin: 0.07,
    overlayOpacity: 0.2,
  });
  const [hasImportedPlan, setHasImportedPlan] = useState(false);

  // Recording & Director Showcase state
  const [isRecording, setIsRecording] = useState(false);
  const [recordSec, setRecordSec] = useState(0);
  const [directorActive, setDirectorActive] = useState(false);
  const [directorCaption, setDirectorCaption] = useState('');

  // DOM & Engine Refs
  const stageRef = useRef<HTMLDivElement | null>(null);
  const backdropImgRef = useRef<HTMLImageElement | null>(null);
  const gpuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<WindEngineClient | null>(null);
  const rendererRef = useRef<WebGpuFluidRenderer | Canvas2DFluidFallback | null>(null);
  const recorderRef = useRef<ActiveRecording | null>(null);
  const recordStartRef = useRef<number>(0);
  const jsonInputRef = useRef<HTMLInputElement | null>(null);

  // Imported floorplan raw pixel cache + transparent-background ink trace canvases
  const importedImageRef = useRef<{
    img: HTMLImageElement;
    inkLight: HTMLCanvasElement;
    inkDark: HTMLCanvasElement;
    rgba: Uint8Array;
    w: number;
    h: number;
  } | null>(null);

  // Refs synced for the 60/120Hz rAF loop without re-creating callbacks
  const stateRef = useRef({
    env,
    fixtures,
    probes,
    rooms,
    decor,
    windTunnel,
    rollingRoad,
    solidGroundY,
    solidCeilingY,
    preserveAirGapCells,
    wheels,
    forceAnchor,
    reducedMotion,
    hudStats: { ...DEFAULT_STATS } as SimStats,
    hudProbeSamples: new Map<number, PointSample>(),
    viewMode,
    theme,
    units,
    selectedId,
    hoveredId: null as number | null,
    paused,
    simSpeed,
    timeScale: 1,
    particleOpacity,
    trailDecay,
    contourStrength,
    cinemaMode,
    showChrome,
    showPills,
    pillScale,
    fixedTempRange,
    showLabels,
    backdropUrl,
    wallVisibility,
    fieldOpacity,
    showFixtures,
    showDecor,
    importOpen,
    hoverPos: null as { x: number; y: number } | null,
    hoverSample: null as PointSample | null,
    probeSamples: new Map<number, PointSample>(),
    wallDraft: null as { x0: number; y0: number; x1: number; y1: number; erase: boolean } | null,
    importConfig,
    directorActive: false,
    directorStart: 0,
    directorCueIdx: -1,
    directorCaption: '',
    wipe: { ...DEFAULT_WIPE } as WipeState,
    shaderFx: {
      ...DEFAULT_SHADER_FX,
      smokeRake: { ...DEFAULT_SHADER_FX.smokeRake },
    } as ShaderFxConfig,
    focusSpot: null as FocusSpotConfig | null,
    camera: { ...DEFAULT_CAMERA } as CameraState,
    pulseOriginMs: typeof performance !== 'undefined' ? performance.now() : 0,
    cueOriginMs: typeof performance !== 'undefined' ? performance.now() : 0,
    cueLog: [] as CueLogEntry[],
    // Active rAF-driven smooth animations (wipe, loupe, dim, focusSpot, timeScale, camera)
    wipeAnim: null as null | {
      startMs: number;
      durationMs: number;
      from: number;
      to: number;
      targetView: WipeViewMode;
      mode: Exclude<WipeMode, 'off'>;
      ease: 'ease-out' | 'ease-in-out' | 'linear';
      commitOnDone: boolean;
      resolve: () => void;
    },
    loupeAnim: null as null | {
      startMs: number;
      durationMs: number;
      fromX: number;
      fromY: number;
      toX: number;
      toY: number;
      ease: 'ease-out' | 'ease-in-out' | 'linear';
      resolve: () => void;
    },
    dimAnim: null as null | {
      startMs: number;
      durationMs: number;
      from: number;
      to: number;
    },
    spotAnim: null as null | {
      startMs: number;
      durationMs: number;
      from: FocusSpotConfig;
      to: FocusSpotConfig;
      clearOnDone: boolean;
    },
    timeScaleAnim: null as null | {
      startMs: number;
      durationMs: number;
      from: number;
      to: number;
    },
    camAnim: null as null | {
      startMs: number;
      durationMs: number;
      from: CameraState;
      to: CameraState;
      ease: 'ease-out' | 'ease-in-out' | 'linear';
      resolve: () => void;
    },
  });

  stateRef.current.env = env;
  stateRef.current.fixtures = fixtures;
  stateRef.current.probes = probes;
  stateRef.current.rooms = rooms;
  stateRef.current.decor = decor;
  stateRef.current.windTunnel = windTunnel;
  stateRef.current.rollingRoad = rollingRoad;
  stateRef.current.solidGroundY = solidGroundY;
  stateRef.current.solidCeilingY = solidCeilingY;
  stateRef.current.preserveAirGapCells = preserveAirGapCells;
  stateRef.current.wheels = wheels;
  stateRef.current.forceAnchor = forceAnchor;
  stateRef.current.reducedMotion = reducedMotion;
  stateRef.current.viewMode = viewMode;
  stateRef.current.theme = theme;
  stateRef.current.units = units;
  stateRef.current.selectedId = selectedId;
  stateRef.current.paused = paused;
  stateRef.current.simSpeed = simSpeed;
  stateRef.current.particleOpacity = particleOpacity;
  stateRef.current.trailDecay = trailDecay;
  stateRef.current.contourStrength = contourStrength;
  stateRef.current.cinemaMode = cinemaMode;
  stateRef.current.showChrome = showChrome;
  stateRef.current.showPills = showPills;
  stateRef.current.pillScale = pillScale;
  stateRef.current.fixedTempRange = fixedTempRange;
  stateRef.current.showLabels = showLabels;
  stateRef.current.backdropUrl = backdropUrl;
  stateRef.current.wallVisibility = wallVisibility;
  stateRef.current.fieldOpacity = fieldOpacity;
  stateRef.current.showFixtures = showFixtures;
  stateRef.current.showDecor = showDecor;
  stateRef.current.importOpen = importOpen;
  stateRef.current.importConfig = importConfig;
  stateRef.current.directorActive = directorActive;
  stateRef.current.directorCaption = directorCaption;

  // Lock canvas overlay stats & probe speeds 1:1 to the exact DOM-committed React HUD/Inspector state
  useLayoutEffect(() => {
    stateRef.current.hudStats = stats;
    stateRef.current.hudProbeSamples = probeSamples;
  }, [stats, probeSamples]);

  // Pointer drag state (tracks lastTs for 60Hz/120Hz ProMotion frame-rate-independent wand)
  const dragRef = useRef<{
    active: boolean;
    hit: HitTarget;
    startPx: number;
    startPy: number;
    lastNx: number;
    lastNy: number;
    lastTs: number;
    moved: boolean;
    wallOrigin: { x: number; y: number } | null;
  }>({
    active: false,
    hit: null,
    startPx: 0,
    startPy: 0,
    lastNx: 0,
    lastNy: 0,
    lastTs: 0,
    moved: false,
    wallOrigin: null,
  });

  const nextIdRef = useRef(100);

  // Sync walls + fixtures + environment into WASM engine
  const syncSceneToEngine = useCallback(
    (
      nextEnv: EnvSettings,
      nextWalls: WallSegment[],
      nextFixtures: Fixture[],
      resetFluid: boolean,
      keepImportedImage = false,
      nextSolidGroundY = 1.0,
      nextSolidCeilingY = 0.0,
      nextRollingRoad = false,
      nextPreserveAirGapCells = 0
    ) => {
      const eng = engineRef.current;
      if (!eng) return;
      eng.setEnvironment(nextEnv);
      eng.setSolidGroundY(nextSolidGroundY);
      eng.setSolidCeilingY(nextSolidCeilingY);
      eng.setMovingGround(nextRollingRoad);
      if (keepImportedImage && importedImageRef.current) {
        const src = importedImageRef.current;
        const cfg = stateRef.current.importConfig;
        const thresh = eng.importFloorplan(
          src.rgba,
          src.w,
          src.h,
          cfg.threshold,
          cfg.invert,
          cfg.cleanLevel,
          cfg.thicken,
          cfg.margin
        );
        setImportDetectedThresh(thresh);
        for (const w of nextWalls) {
          eng.paintWallSegment(w.x0, w.y0, w.x1, w.y1, w.thickness ?? 1.5, true);
        }
      } else {
        eng.clearWalls();
        for (const w of nextWalls) {
          eng.paintWallSegment(w.x0, w.y0, w.x1, w.y1, w.thickness ?? 1.5, true);
        }
      }
      if (nextPreserveAirGapCells > 0) {
        eng.preserveAirGap(nextPreserveAirGapCells, 4);
      }
      eng.setFixtures(nextFixtures);
      if (resetFluid) {
        eng.resetFields(nextEnv.indoorInitTemp, nextEnv.indoorInitRh);
        // Warm up 24 steps (~0.4s) so the stage opens already alive with motion!
        eng.step(0.4, 8);
        rendererRef.current?.clearTrails();
      }
      // Flush HUD, hover readout, and probe caches synchronously to prevent cross-preset ghosting
      stateRef.current.hoverSample = null;
      setHoverSample(null);
      const syncedStats = { ...eng.readStats() };
      stateRef.current.hudStats = syncedStats;
      setStats(syncedStats);
      const freshProbes = new Map<number, PointSample>();
      for (const pr of stateRef.current.probes) {
        freshProbes.set(pr.id, eng.samplePoint(pr.x, pr.y));
      }
      stateRef.current.probeSamples = freshProbes;
      setProbeSamples(new Map(freshProbes));
    },
    []
  );

  // Load a preset scene cleanly
  const loadPreset = useCallback(
    (id: string, updateUrl = true): boolean => {
      const preset = PRESET_SCENES.find((p) => p.id === id);
      if (!preset) return false;
      importedImageRef.current = null;
      setHasImportedPlan(false);
      setImportFileName('');
      setPresetId(preset.id);
      const nextEnv = { ...preset.env };
      const nextWalls = preset.walls.map((w) => ({ ...w }));
      const nextFixtures = preset.fixtures.map((f) => ({ ...f }));
      const nextProbes = preset.probes.map((p) => ({
        ...p,
        historyTemp: [],
        historyRh: [],
        historySpeed: [],
      }));
      const nextRooms = preset.rooms.map((r) => ({ ...r }));
      const nextDecor = (preset.decor ?? []).map((d) => ({ ...d }));
      const nextBackdrop = preset.backdropUrl ?? null;
      const nextWallVis: WallVisibility =
        preset.defaultWallVisibility ?? (nextBackdrop ? 'hidden' : 'solid');
      const nextWindTunnel = Boolean(preset.windTunnel);
      const nextRollingRoad = Boolean(preset.rollingRoad);
      const nextSolidGroundY = preset.solidGroundY ?? 1.0;
      const nextSolidCeilingY = preset.solidCeilingY ?? 0.0;
      const nextAirGap = preset.preserveAirGapCells ?? 0;
      const nextWheels = (preset.wheels ?? []).map((w) => ({ ...w }));
      const nextForceAnchor = preset.forceAnchor ? { ...preset.forceAnchor } : null;

      setEnv(nextEnv);
      setWalls(nextWalls);
      setFixtures(nextFixtures);
      setProbes(nextProbes);
      setRooms(nextRooms);
      setDecor(nextDecor);
      setWindTunnel(nextWindTunnel);
      setRollingRoad(nextRollingRoad);
      setSolidGroundY(nextSolidGroundY);
      setSolidCeilingY(nextSolidCeilingY);
      setPreserveAirGapCells(nextAirGap);
      setWheels(nextWheels);
      setForceAnchor(nextForceAnchor);
      setBackdropUrl(nextBackdrop);
      setWallVisibility(nextWallVis);
      stateRef.current.env = nextEnv;
      stateRef.current.fixtures = nextFixtures;
      stateRef.current.probes = nextProbes;
      stateRef.current.rooms = nextRooms;
      stateRef.current.decor = nextDecor;
      stateRef.current.windTunnel = nextWindTunnel;
      stateRef.current.rollingRoad = nextRollingRoad;
      stateRef.current.solidGroundY = nextSolidGroundY;
      stateRef.current.solidCeilingY = nextSolidCeilingY;
      stateRef.current.preserveAirGapCells = nextAirGap;
      stateRef.current.wheels = nextWheels;
      stateRef.current.forceAnchor = nextForceAnchor;
      stateRef.current.backdropUrl = nextBackdrop;
      stateRef.current.wallVisibility = nextWallVis;
      setViewMode(preset.defaultView);
      stateRef.current.viewMode = preset.defaultView;
      const nextSelected = stateRef.current.showChrome ? (nextFixtures[0]?.id ?? null) : null;
      setSelectedId(nextSelected);
      stateRef.current.selectedId = nextSelected;
      const targetDims = gridDimsForAspect(preset.aspect === '9:16' ? '9:16' : '16:10');
      if (
        targetDims.nx !== gridDimsRef.current.nx ||
        targetDims.ny !== gridDimsRef.current.ny
      ) {
        pendingSceneRef.current = {
          env: nextEnv,
          walls: nextWalls,
          fixtures: nextFixtures,
          probes: nextProbes,
          solidGroundY: nextSolidGroundY,
          solidCeilingY: nextSolidCeilingY,
          rollingRoad: nextRollingRoad,
          preserveAirGapCells: nextAirGap,
          prewarmSec: 0,
        };
        gridDimsRef.current = targetDims;
        setGridDims(targetDims);
      } else {
        if (targetDims.aspect !== gridDimsRef.current.aspect) {
          gridDimsRef.current = targetDims;
          setGridDims(targetDims);
        }
        syncSceneToEngine(
          nextEnv,
          nextWalls,
          nextFixtures,
          true,
          false,
          nextSolidGroundY,
          nextSolidCeilingY,
          nextRollingRoad,
          nextAirGap
        );
      }
      if (updateUrl && typeof window !== 'undefined') {
        const url = new URL(window.location.href);
        url.searchParams.set('preset', preset.id);
        window.history.replaceState(null, '', url.toString());
      }
      return true;
    },
    [syncSceneToEngine]
  );

  // Load an arbitrary PresetScene or SerializedScene cleanly
  const loadScene = useCallback(
    (scene: PresetScene | SerializedScene) => {
      importedImageRef.current = null;
      setHasImportedPlan(false);
      setImportFileName('');
      const sceneId = 'id' in scene && typeof scene.id === 'string' ? scene.id : 'custom';
      setPresetId(sceneId);
      const nextEnv = { ...scene.env };
      const nextWalls = scene.walls.map((w) => ({ ...w }));
      const nextFixtures = scene.fixtures.map((f) => ({ ...f }));
      const nextProbes = (scene.probes ?? []).map((p) => ({
        ...p,
        historyTemp: [],
        historyRh: [],
        historySpeed: [],
      }));
      const nextRooms = (scene.rooms ?? []).map((r) => ({ ...r }));
      const nextDecor = (scene.decor ?? []).map((d) => ({ ...d }));
      const nextBackdrop = 'backdropUrl' in scene ? (scene.backdropUrl ?? null) : null;
      const nextWallVis: WallVisibility =
        ('defaultWallVisibility' in scene && scene.defaultWallVisibility) ||
        (nextBackdrop ? 'hidden' : 'solid');
      const nextWindTunnel = Boolean(scene.windTunnel);
      const nextRollingRoad = Boolean(scene.rollingRoad);
      const nextSolidGroundY = scene.solidGroundY ?? 1.0;
      const nextSolidCeilingY = scene.solidCeilingY ?? 0.0;
      const nextAirGap = scene.preserveAirGapCells ?? 0;
      const nextWheels = (scene.wheels ?? []).map((w) => ({ ...w }));
      const nextForceAnchor = scene.forceAnchor ? { ...scene.forceAnchor } : null;

      setEnv(nextEnv);
      setWalls(nextWalls);
      setFixtures(nextFixtures);
      setProbes(nextProbes);
      setRooms(nextRooms);
      setDecor(nextDecor);
      setWindTunnel(nextWindTunnel);
      setRollingRoad(nextRollingRoad);
      setSolidGroundY(nextSolidGroundY);
      setSolidCeilingY(nextSolidCeilingY);
      setPreserveAirGapCells(nextAirGap);
      setWheels(nextWheels);
      setForceAnchor(nextForceAnchor);
      setBackdropUrl(nextBackdrop);
      setWallVisibility(nextWallVis);
      stateRef.current.env = nextEnv;
      stateRef.current.fixtures = nextFixtures;
      stateRef.current.probes = nextProbes;
      stateRef.current.rooms = nextRooms;
      stateRef.current.decor = nextDecor;
      stateRef.current.windTunnel = nextWindTunnel;
      stateRef.current.rollingRoad = nextRollingRoad;
      stateRef.current.solidGroundY = nextSolidGroundY;
      stateRef.current.solidCeilingY = nextSolidCeilingY;
      stateRef.current.preserveAirGapCells = nextAirGap;
      stateRef.current.wheels = nextWheels;
      stateRef.current.forceAnchor = nextForceAnchor;
      stateRef.current.backdropUrl = nextBackdrop;
      stateRef.current.wallVisibility = nextWallVis;
      if ('defaultView' in scene && scene.defaultView) {
        setViewMode(scene.defaultView);
        stateRef.current.viewMode = scene.defaultView;
      }
      const nextSelected = stateRef.current.showChrome ? (nextFixtures[0]?.id ?? null) : null;
      setSelectedId(nextSelected);
      stateRef.current.selectedId = nextSelected;
      const targetDims = gridDimsForAspect(scene.aspect === '9:16' ? '9:16' : '16:10');
      if (
        targetDims.nx !== gridDimsRef.current.nx ||
        targetDims.ny !== gridDimsRef.current.ny
      ) {
        pendingSceneRef.current = {
          env: nextEnv,
          walls: nextWalls,
          fixtures: nextFixtures,
          probes: nextProbes,
          solidGroundY: nextSolidGroundY,
          solidCeilingY: nextSolidCeilingY,
          rollingRoad: nextRollingRoad,
          preserveAirGapCells: nextAirGap,
          prewarmSec: 0,
        };
        gridDimsRef.current = targetDims;
        setGridDims(targetDims);
      } else {
        if (targetDims.aspect !== gridDimsRef.current.aspect) {
          gridDimsRef.current = targetDims;
          setGridDims(targetDims);
        }
        syncSceneToEngine(
          nextEnv,
          nextWalls,
          nextFixtures,
          true,
          false,
          nextSolidGroundY,
          nextSolidCeilingY,
          nextRollingRoad,
          nextAirGap
        );
      }
    },
    [syncSceneToEngine]
  );

  // Floorplan image decoding & Rust/WASM vectorization
  const applyFloorplanImageElement = useCallback(
    (img: HTMLImageElement, fileName: string, cfg: FloorplanImportConfig) => {
      const maxDim = 1280;
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const cw = Math.max(64, Math.round(img.width * scale));
      const ch = Math.max(64, Math.round(img.height * scale));
      const off = document.createElement('canvas');
      off.width = cw;
      off.height = ch;
      const octx = off.getContext('2d');
      if (!octx) return;
      octx.fillStyle = '#FFFFFF';
      octx.fillRect(0, 0, cw, ch);
      octx.drawImage(img, 0, 0, cw, ch);
      const imgData = octx.getImageData(0, 0, cw, ch);
      const rgba = new Uint8Array(imgData.data.buffer.slice(0));

      // Build clean transparent-paper ink canvases for light & dark themes (zero white-box bands!)
      const buildInk = (lightMode: boolean) => {
        const c = document.createElement('canvas');
        c.width = cw;
        c.height = ch;
        const cctx = c.getContext('2d');
        if (!cctx) return c;
        const out = cctx.createImageData(cw, ch);
        const d = out.data;
        for (let i = 0; i < rgba.length; i += 4) {
          const lum = (0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]) / 255;
          const ink = cfg.invert ? lum : 1 - lum;
          const alpha = ink > 0.16 ? Math.min(255, Math.round(((ink - 0.16) / 0.84) * 255)) : 0;
          d[i] = lightMode ? 32 : 226;
          d[i + 1] = lightMode ? 24 : 236;
          d[i + 2] = lightMode ? 36 : 248;
          d[i + 3] = alpha;
        }
        cctx.putImageData(out, 0, 0);
        return c;
      };

      importedImageRef.current = {
        img,
        inkLight: buildInk(true),
        inkDark: buildInk(false),
        rgba,
        w: cw,
        h: ch,
      };
      setHasImportedPlan(true);
      setImportFileName(fileName);
      setPresetId('imported');
      setViewMode('composite');
      stateRef.current.viewMode = 'composite';
      setRooms([]);
      setDecor([]);
      stateRef.current.decor = [];
      setWindTunnel(false);
      setRollingRoad(false);
      setSolidGroundY(1.0);
      setSolidCeilingY(0.0);
      setPreserveAirGapCells(0);
      setWheels([]);
      setForceAnchor(null);
      stateRef.current.windTunnel = false;
      stateRef.current.rollingRoad = false;
      stateRef.current.solidGroundY = 1.0;
      stateRef.current.solidCeilingY = 0.0;
      stateRef.current.preserveAirGapCells = 0;
      stateRef.current.wheels = [];
      stateRef.current.forceAnchor = null;
      setBackdropUrl(null);
      stateRef.current.backdropUrl = null;
      setWalls([]);

      // Always reset to clean top-down floorplan weather & room probes (no carryover from 2-Story Gravity!)
      const cleanEnv: EnvSettings = {
        domainWidthM: 14,
        outdoorTemp: 29,
        outdoorRh: 56,
        windSpeed: 3.0,
        windAngle: 0.12,
        vorticity: 1.75,
        insulation: 0.78,
        gravityMode: false,
        thermalSpeed: 1.15,
        indoorInitTemp: 25,
        indoorInitRh: 55,
      };
      setEnv(cleanEnv);
      stateRef.current.env = cleanEnv;

      const starterProbes: SensorProbe[] = [
        { id: 301, label: 'West', x: 0.3, y: 0.42, historyTemp: [], historyRh: [], historySpeed: [] },
        { id: 302, label: 'East', x: 0.68, y: 0.36, historyTemp: [], historyRh: [], historySpeed: [] },
      ];
      setProbes(starterProbes);
      stateRef.current.probes = starterProbes;

      const eng = engineRef.current;
      if (eng) {
        eng.setEnvironment(cleanEnv);
        eng.setSolidGroundY(1.0);
        eng.setMovingGround(false);
        const thresh = eng.importFloorplan(
          rgba,
          cw,
          ch,
          cfg.threshold,
          cfg.invert,
          cfg.cleanLevel,
          cfg.thicken,
          cfg.margin
        );
        setImportDetectedThresh(thresh);
        // Place starter AC + opposing cross-breeze windows + warm heater aligned cleanly to plan shell
        const starterFixtures: Fixture[] = [
          createFixture('window', 201, 0.15, 0.34),
          createFixture('window', 202, 0.85, 0.34),
          createFixture('window', 204, 0.85, 0.68),
          createFixture('ac', 203, 0.32, 0.24),
          createFixture('heater', 205, 0.19, 0.72),
        ];
        starterFixtures[0].angle = Math.PI * 0.5;
        starterFixtures[1].angle = Math.PI * 0.5;
        starterFixtures[2].angle = Math.PI * 0.5;
        starterFixtures[3].angle = 0.72;
        starterFixtures[4].angle = 0;
        setFixtures(starterFixtures);
        stateRef.current.fixtures = starterFixtures;
        setSelectedId(203);
        eng.setFixtures(starterFixtures);
        eng.resetFields(cleanEnv.indoorInitTemp, cleanEnv.indoorInitRh);
        eng.step(0.45, 8);
        rendererRef.current?.clearTrails();
        // Flush stale HUD & hover samples synchronously
        stateRef.current.hoverSample = null;
        setHoverSample(null);
        setStats({ ...eng.readStats() });
        const freshProbes = new Map<number, PointSample>();
        for (const pr of starterProbes) {
          freshProbes.set(pr.id, eng.samplePoint(pr.x, pr.y));
        }
        stateRef.current.probeSamples = freshProbes;
        setProbeSamples(new Map(freshProbes));
      }
    },
    []
  );

  const handleImportFile = useCallback(
    (file: File) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        applyFloorplanImageElement(img, file.name, stateRef.current.importConfig);
        URL.revokeObjectURL(url);
      };
      img.onerror = () => URL.revokeObjectURL(url);
      img.src = url;
    },
    [applyFloorplanImageElement]
  );

  const handleLoadSampleBlueprint = useCallback(() => {
    const dataUrl = generateSampleBlueprintDataUrl();
    const img = new Image();
    img.onload = () => {
      applyFloorplanImageElement(img, 'sample-apartment-plan.png', stateRef.current.importConfig);
    };
    img.src = dataUrl;
  }, [applyFloorplanImageElement]);

  const handleUpdateImportConfig = useCallback(
    (next: FloorplanImportConfig) => {
      setImportConfig(next);
      stateRef.current.importConfig = next;
      const src = importedImageRef.current;
      const eng = engineRef.current;
      if (src && eng) {
        const thresh = eng.importFloorplan(
          src.rgba,
          src.w,
          src.h,
          next.threshold,
          next.invert,
          next.cleanLevel,
          next.thicken,
          next.margin
        );
        setImportDetectedThresh(thresh);
        for (const w of walls) {
          eng.paintWallSegment(w.x0, w.y0, w.x1, w.y1, w.thickness ?? 1.5, true);
        }
        eng.setFixtures(stateRef.current.fixtures);
      }
    },
    [walls]
  );

  // Sync env changes live to WASM
  useEffect(() => {
    engineRef.current?.setEnvironment(env);
  }, [env]);

  // Sync rolling-road boundary condition live to WASM
  useEffect(() => {
    engineRef.current?.setMovingGround(rollingRoad);
  }, [rollingRoad]);

  // Sync fixture edits live to WASM
  useEffect(() => {
    engineRef.current?.setFixtures(fixtures);
  }, [fixtures]);

  // Initialize WASM engine + WebGPU renderer (with Canvas 2D fallback) + main rAF loop
  // Keyed on [gridDims.nx, gridDims.ny] so switching 16:10 <-> 9:16 cleanly disposes & reboots with zero stale refs
  useEffect(() => {
    let alive = true;
    let rafId = 0;
    const gridW = gridDims.nx;
    const gridH = gridDims.ny;

    async function boot() {
      const gpuCanvas = gpuCanvasRef.current;
      const overlayCanvas = overlayCanvasRef.current;
      if (!gpuCanvas || !overlayCanvas) return;

      const engine = await WindEngineClient.create(gridW, gridH);
      if (!alive) {
        engine.dispose();
        return;
      }
      engineRef.current = engine;

      // Try WebGPU first, fall back cleanly to Canvas 2D
      const gpu = await WebGpuFluidRenderer.create(gpuCanvas, gridW, gridH);
      if (!alive) {
        gpu?.dispose();
        engine.dispose();
        return;
      }
      if (gpu) {
        rendererRef.current = gpu;
        setBackendLabel('WebGPU');
      } else {
        rendererRef.current = new Canvas2DFluidFallback(gpuCanvas, gridW, gridH);
        setBackendLabel('Canvas 2D');
      }

      // Consume pending cross-aspect scene handoff, or load URL-resolved initial preset
      const pending = pendingSceneRef.current;
      pendingSceneRef.current = null;
      const bootCfg = pending ? null : parseUrlBootstrap();
      const sceneEnv = pending ? pending.env : bootCfg!.preset.env;
      const sceneWalls = pending ? pending.walls : bootCfg!.preset.walls;
      const sceneFixtures = pending ? pending.fixtures : bootCfg!.preset.fixtures;
      const sceneProbes = pending ? pending.probes : bootCfg!.preset.probes;
      const sceneSolidGroundY = pending ? pending.solidGroundY : (bootCfg!.preset.solidGroundY ?? 1.0);
      const sceneSolidCeilingY = pending ? pending.solidCeilingY : (bootCfg!.preset.solidCeilingY ?? 0.0);
      const sceneRollingRoad = pending ? pending.rollingRoad : Boolean(bootCfg!.preset.rollingRoad);
      const sceneAirGap = pending ? pending.preserveAirGapCells : (bootCfg!.preset.preserveAirGapCells ?? 0);
      const scenePrewarmSec = pending ? pending.prewarmSec : bootCfg!.prewarmSec;

      engine.setEnvironment(sceneEnv);
      engine.setSolidGroundY(sceneSolidGroundY);
      engine.setSolidCeilingY(sceneSolidCeilingY);
      engine.setMovingGround(sceneRollingRoad);
      engine.clearWalls();
      for (const w of sceneWalls) {
        engine.paintWallSegment(w.x0, w.y0, w.x1, w.y1, w.thickness ?? 1.5, true);
      }
      if (sceneAirGap > 0) {
        engine.preserveAirGap(sceneAirGap, 4);
      }
      engine.setFixtures(sceneFixtures);
      engine.resetFields(sceneEnv.indoorInitTemp, sceneEnv.indoorInitRh);
      // Sync any URL-bootstrapped smoke rake into WASM
      const bootRake = stateRef.current.shaderFx.smokeRake;
      if (bootRake.enabled) {
        engine.setSmokeRake({
          mode: bootRake.mode === 'indoor' ? 2 : 1,
          bands: bootRake.bands ?? 7,
          x: bootRake.x ?? 0.5,
          y: bootRake.y ?? 0.5,
          length: bootRake.length ?? 0.25,
          angle: bootRake.angle ?? Math.PI * 0.5,
          intensity: bootRake.intensity ?? 0.85,
          pulseGain: 1.0,
          tempDelta: bootRake.tempDelta ?? 0,
        });
      }
      // Pre-warm slightly (or full ?prewarm=N seconds BEFORE recording starts so Frame 0 is 100% alive!)
      if (scenePrewarmSec > 0.5) {
        const steps = Math.round(scenePrewarmSec * 60);
        for (let k = 0; k < steps; k++) {
          engine.step(FIXED_DT, 1);
        }
      } else {
        engine.step(0.65, 8);
      }
      const initStats = { ...engine.readStats() };
      stateRef.current.hudStats = initStats;
      setStats(initStats);
      const initProbes = new Map<number, PointSample>();
      for (const pr of sceneProbes) {
        initProbes.set(pr.id, engine.samplePoint(pr.x, pr.y));
      }
      stateRef.current.probeSamples = initProbes;
      setProbeSamples(new Map(initProbes));

      let lastTs = performance.now();
      let accumulator = 0;
      let lastStatsTs = 0;

      const frame = (now: number) => {
        if (!alive) return;
        rafId = requestAnimationFrame(frame);

        const rawDt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
        lastTs = now;

        const st = stateRef.current;

        // Tick rAF-driven smooth shader/camera/timeScale animations
        if (st.wipeAnim) {
          const wa = st.wipeAnim;
          const u = Math.min(1, (now - wa.startMs) / Math.max(wa.durationMs, 1));
          const k = applyEase(u, wa.ease);
          st.wipe = {
            ...st.wipe,
            mode: wa.mode,
            targetView: wa.targetView,
            progress: wa.from + (wa.to - wa.from) * k,
          };
          if (u >= 1) {
            st.wipeAnim = null;
            if (wa.commitOnDone && wa.targetView !== 'raw') {
              st.viewMode = wa.targetView;
              setViewMode(wa.targetView);
              st.wipe = { ...st.wipe, mode: 'off', progress: 0 };
            }
            wa.resolve();
          }
        }
        if (st.loupeAnim) {
          const la = st.loupeAnim;
          const u = Math.min(1, (now - la.startMs) / Math.max(la.durationMs, 1));
          const k = applyEase(u, la.ease);
          st.wipe = {
            ...st.wipe,
            x: la.fromX + (la.toX - la.fromX) * k,
            y: la.fromY + (la.toY - la.fromY) * k,
          };
          if (u >= 1) {
            st.loupeAnim = null;
            la.resolve();
          }
        }
        if (st.dimAnim) {
          const da = st.dimAnim;
          const u = Math.min(1, (now - da.startMs) / Math.max(da.durationMs, 1));
          const k = applyEase(u, 'ease-in-out');
          st.shaderFx = {
            ...st.shaderFx,
            backdropDim: da.from + (da.to - da.from) * k,
          };
          if (u >= 1) st.dimAnim = null;
        }
        if (st.spotAnim) {
          const sa = st.spotAnim;
          const u = Math.min(1, (now - sa.startMs) / Math.max(sa.durationMs, 1));
          const k = applyEase(u, 'ease-in-out');
          st.focusSpot = {
            x: sa.from.x + (sa.to.x - sa.from.x) * k,
            y: sa.from.y + (sa.to.y - sa.from.y) * k,
            radius: sa.from.radius + (sa.to.radius - sa.from.radius) * k,
            strength: sa.from.strength + (sa.to.strength - sa.from.strength) * k,
          };
          if (u >= 1) {
            if (sa.clearOnDone) st.focusSpot = null;
            st.spotAnim = null;
          }
        }
        if (st.timeScaleAnim) {
          const ta = st.timeScaleAnim;
          const u = Math.min(1, (now - ta.startMs) / Math.max(ta.durationMs, 1));
          const k = applyEase(u, 'ease-in-out');
          st.timeScale = ta.from + (ta.to - ta.from) * k;
          if (u >= 1) st.timeScaleAnim = null;
        }
        if (st.camAnim) {
          const ca = st.camAnim;
          const u = Math.min(1, (now - ca.startMs) / Math.max(ca.durationMs, 1));
          const k = applyEase(u, ca.ease);
          st.camera = {
            zoom: ca.from.zoom + (ca.to.zoom - ca.from.zoom) * k,
            panX: ca.from.panX + (ca.to.panX - ca.from.panX) * k,
            panY: ca.from.panY + (ca.to.panY - ca.from.panY) * k,
          };
          if (u >= 1) {
            st.camAnim = null;
            ca.resolve();
          }
        }

        // Wall-clock BPM-locked dye pulse modulation (stays locked to soundtrack even during slow-mo!)
        const rake = st.shaderFx.smokeRake;
        if (rake.enabled && (rake.pulsePeriodSec ?? 0) > 0.1) {
          const period = rake.pulsePeriodSec!;
          const phase = ((now - st.pulseOriginMs) / 1000 + (rake.pulsePhaseOffsetSec ?? 0)) % period;
          const normPhase = ((phase % period) + period) % period;
          const frac = normPhase / period;
          // Crisp bright downbeat burst across first 28% of bar, soft base stream between beats
          const gain = frac < 0.28 ? 1.35 - (frac / 0.28) * 0.65 : 0.22;
          engine.setSmokeRakePulse(gain);
        }

        // Director Showcase automatic choreography
        if (st.directorActive) {
          const elapsed = (now - st.directorStart) / 1000;
          const totalDur = 21.0;
          const tLoop = elapsed % totalDur;
          let cueIdx = 0;
          for (let i = 0; i < DIRECTOR_SCRIPT.length; i++) {
            if (tLoop >= DIRECTOR_SCRIPT[i].atSec) cueIdx = i;
          }
          if (cueIdx !== st.directorCueIdx) {
            st.directorCueIdx = cueIdx;
            const cue = DIRECTOR_SCRIPT[cueIdx];
            setDirectorCaption(cue.label);
            if (cue.viewMode) setViewMode(cue.viewMode);
            if (cue.theme) setTheme(cue.theme);
            if (cue.toggleDoorOpen !== undefined) {
              const target = cue.toggleDoorOpen;
              setFixtures((prev) =>
                prev.map((f) => (f.kind === 'door' ? { ...f, openRatio: target } : f))
              );
            }
            if (cue.acEnabled !== undefined) {
              const en = cue.acEnabled;
              setFixtures((prev) =>
                prev.map((f) => (f.kind === 'ac' ? { ...f, enabled: en } : f))
              );
            }
          }
        }

        // Fixed-timestep physics accumulation (honors smooth timeScale for micro-slowmo beats)
        if (!st.paused && !st.importOpen) {
          const effSpeed = st.simSpeed * st.timeScale;
          accumulator += rawDt * effSpeed;
          const maxSteps = Math.max(2, Math.ceil(effSpeed * 2) + 1);
          let steps = 0;
          while (accumulator >= FIXED_DT && steps < maxSteps) {
            engine.step(FIXED_DT, 1);
            accumulator -= FIXED_DT;
            steps++;
          }
          if (accumulator > FIXED_DT * 3) accumulator = 0;
        }

        // Size canvases cleanly to DPR (capped at 2 for 120Hz fluidity)
        const stage = stageRef.current;
        if (stage) {
          const rect = stage.getBoundingClientRect();
          const cssW = Math.max(200, Math.floor(rect.width));
          const cssH = Math.max(200, Math.floor(rect.height));
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const pixW = Math.floor(cssW * dpr);
          const pixH = Math.floor(cssH * dpr);

          if (gpuCanvas.width !== pixW || gpuCanvas.height !== pixH) {
            gpuCanvas.width = pixW;
            gpuCanvas.height = pixH;
          }
          if (overlayCanvas.width !== pixW || overlayCanvas.height !== pixH) {
            overlayCanvas.width = pixW;
            overlayCanvas.height = pixH;
          }

          // Sync loaded Plush Comic backdrop image into WebGPU texture (no-op if unchanged)
          rendererRef.current?.syncBackdropImage(
            st.backdropUrl ? backdropImgRef.current : null,
            st.backdropUrl
          );

          // Render WebGPU (or Canvas 2D fallback) fluid field + 49k particles
          const { fieldA, fieldB, fieldC, indoorMask } = engine.fieldViews();
          const curStats = engine.readStats();
          const [tMin, tMax] = st.fixedTempRange ?? [
            Math.min(st.env.outdoorTemp, 12, curStats.minTemp - 1),
            Math.max(st.env.outdoorTemp + 2, Math.min(54, Math.max(34, curStats.maxTemp + 1))),
          ];

          rendererRef.current?.render(pixW, pixH, fieldA, fieldB, fieldC, indoorMask, {
            dt: st.paused ? 0.0001 : rawDt * st.timeScale,
            time: curStats.simTime,
            viewMode: st.viewMode,
            theme: st.theme,
            domainWidthM: st.env.domainWidthM,
            particleOpacity: st.particleOpacity,
            contourStrength: st.contourStrength,
            trailDecay: st.trailDecay,
            tempMin: tMin,
            tempMax: tMax,
            windSpeed: st.env.windSpeed,
            windAngle: st.env.windAngle,
            backdropMode: Boolean(st.backdropUrl),
            wallAlpha: WALL_VISIBILITY_ALPHA[st.wallVisibility],
            fieldOpacity: st.fieldOpacity,
            outdoorTemp: st.env.outdoorTemp,
            wipe: st.wipe,
            fx: st.shaderFx,
            focusSpot: st.focusSpot,
            camera: st.camera,
          });

          // Live hover sample
          if (st.hoverPos) {
            st.hoverSample = engine.samplePoint(st.hoverPos.x, st.hoverPos.y);
          }

          // Sample probes every frame for crisp pin pills
          for (const pr of st.probes) {
            st.probeSamples.set(pr.id, engine.samplePoint(pr.x, pr.y));
          }

          // Throttle React UI telemetry updates to ~5 Hz; canvas reads DOM-committed hudStats/hudProbeSamples 1:1
          if (now - lastStatsTs > 190) {
            lastStatsTs = now;
            setStats({ ...curStats });
            setHoverSample(st.hoverSample ? { ...st.hoverSample } : null);
            setProbeSamples(new Map(st.probeSamples));
            if (recorderRef.current) {
              setRecordSec(Math.floor((now - recordStartRef.current) / 1000));
            }
            if (!st.paused && st.probes.length > 0) {
              setProbes((prev) =>
                prev.map((p) => {
                  const sp = st.probeSamples.get(p.id);
                  if (!sp) return p;
                  return {
                    ...p,
                    historyTemp: [...p.historyTemp.slice(-(MAX_HISTORY - 1)), sp.temp],
                    historyRh: [...p.historyRh.slice(-(MAX_HISTORY - 1)), sp.rh],
                    historySpeed: [...p.historySpeed.slice(-(MAX_HISTORY - 1)), sp.speed],
                  };
                })
              );
            }
          }

          // Render crisp vector architectural overlay (uses DOM-committed stats & probes for 0-frame desync!)
          const octx = overlayCanvas.getContext('2d');
          if (octx) {
            drawOverlay(octx, {
              width: cssW,
              height: cssH,
              dpr,
              gridW: engine.nx,
              gridH: engine.ny,
              simTime: curStats.simTime,
              theme: st.theme,
              viewMode: st.viewMode,
              units: st.units,
              camera: st.camera,
              env: st.env,
              stats: st.hudStats,
              windTunnel: st.windTunnel,
              rollingRoad: st.rollingRoad,
              solidGroundY: st.solidGroundY,
              solidCeilingY: st.solidCeilingY,
              wheels: st.wheels,
              forceAnchor: st.forceAnchor ?? undefined,
              reducedMotion: st.reducedMotion,
              fixtures: st.fixtures,
              selectedId: st.selectedId,
              hoveredId: st.hoveredId,
              probes: st.probes,
              probeSamples: st.hudProbeSamples.size > 0 ? st.hudProbeSamples : st.probeSamples,
              rooms: st.rooms,
              decor: st.decor,
              hoverPos: st.hoverPos,
              hoverSample: st.hoverSample,
              wallDraft: st.wallDraft,
              floorplanImage: importedImageRef.current
                ? st.theme === 'light'
                  ? importedImageRef.current.inkLight
                  : importedImageRef.current.inkDark
                : null,
              floorplanOpacity: st.importConfig.overlayOpacity,
              floorplanMargin: st.importConfig.margin,
              cinemaMode: st.cinemaMode,
              showLabels: st.showLabels,
              showPills: st.showPills,
              pillScale: st.pillScale,
              showFixtures: st.showFixtures,
              showDecor: st.showDecor,
            });
          }

          // Composite frame into active broadcast recorder (synchronously right after WebGPU submit!)
          if (recorderRef.current) {
            const cap =
              st.directorCaption ||
              `${VIEW_MODES.find((m) => m.id === st.viewMode)?.label ?? 'Flow'} · ${curStats.avgTemp.toFixed(1)}°C · ${Math.round(curStats.avgRh)}% RH`;
            recorderRef.current.pushFrame(
              gpuCanvas,
              overlayCanvas,
              cap,
              st.backdropUrl ? backdropImgRef.current : null
            );
          }
        }
      };

      rafId = requestAnimationFrame(frame);
    }

    boot();

    return () => {
      alive = false;
      cancelAnimationFrame(rafId);
      rendererRef.current?.dispose();
      rendererRef.current = null;
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, [gridDims.nx, gridDims.ny]);

  // Expose deterministic automation & telemetry API on window.__windStudio
  useEffect(() => {
    const readSnapshot = (): WindStudioSnapshot => {
      const eng = engineRef.current;
      const st = stateRef.current;
      const curStats = eng ? { ...eng.readStats() } : { ...DEFAULT_STATS };
      const probeList: WindStudioProbeSnapshot[] = [];
      const nextMap = new Map<number, PointSample>();
      for (const pr of st.probes) {
        const sp = eng ? eng.samplePoint(pr.x, pr.y) : st.probeSamples.get(pr.id);
        if (sp) {
          nextMap.set(pr.id, sp);
          probeList.push({
            id: pr.id,
            label: pr.label,
            temp: sp.temp,
            rh: sp.rh,
            speed: sp.speed,
            dewPoint: sp.dewPoint,
            dewRisk: sp.dewRisk,
          });
        }
      }
      st.probeSamples = nextMap;
      return {
        simTime: curStats.simTime,
        stats: curStats,
        probes: probeList,
      };
    };

    const stepSync = (steps: number, dt = FIXED_DT): WindStudioSnapshot => {
      const eng = engineRef.current;
      if (eng) {
        const count = Math.max(0, Math.round(steps));
        for (let i = 0; i < count; i++) {
          eng.step(dt, 1);
        }
      }
      const snap = readSnapshot();
      stateRef.current.hudStats = snap.stats;
      setStats(snap.stats);
      setProbeSamples(new Map(stateRef.current.probeSamples));
      return snap;
    };

    const applyTheme = (t: VisualTheme) => {
      if (!VALID_THEMES.includes(t)) return;
      stateRef.current.theme = t;
      setTheme(t);
    };

    const pushCue = (event: string, detail?: Record<string, unknown>) => {
      const st = stateRef.current;
      const now = performance.now();
      const simTime = engineRef.current ? engineRef.current.readStats().simTime : 0;
      st.cueLog.push({
        tSec: Math.round(((now - st.cueOriginMs) / 1000) * 1000) / 1000,
        simTime: Math.round(simTime * 1000) / 1000,
        event,
        detail,
      });
    };

    const syncRakeToEngine = (rake: SmokeRakeOptions) => {
      const eng = engineRef.current;
      if (!eng) return;
      eng.setSmokeRake({
        mode: rake.enabled ? (rake.mode === 'indoor' ? 2 : 1) : 0,
        bands: rake.bands ?? 7,
        x: rake.x ?? 0.5,
        y: rake.y ?? 0.5,
        length: rake.length ?? 0.25,
        angle: rake.angle ?? Math.PI * 0.5,
        intensity: rake.intensity ?? 0.85,
        pulseGain: 1.0,
        tempDelta: rake.tempDelta ?? 0,
      });
    };

    const api: WindStudioHandle = {
      ready: () =>
        engineRef.current !== null &&
        rendererRef.current !== null &&
        engineRef.current.nx === gridDimsRef.current.nx &&
        engineRef.current.ny === gridDimsRef.current.ny,
      getGridSize: () => ({
        nx: engineRef.current?.nx ?? gridDimsRef.current.nx,
        ny: engineRef.current?.ny ?? gridDimsRef.current.ny,
        aspect: gridDimsRef.current.aspect,
      }),
      listPresets: () => PRESET_SCENES.map((p) => p.id),
      loadPreset: (id) => loadPreset(id, false),
      loadScene: (scene) => loadScene(scene),
      setViewMode: (v) => {
        if (!VALID_VIEWS.includes(v)) return;
        stateRef.current.viewMode = v;
        stateRef.current.wipe = { ...stateRef.current.wipe, mode: 'off', progress: 0 };
        setViewMode(v);
        pushCue('setViewMode', { viewMode: v });
      },
      setTheme: applyTheme,
      setVisualTheme: applyTheme,
      setCinema: (b) => {
        stateRef.current.cinemaMode = b;
        setCinemaMode(b);
      },
      setInspectorOpen: (open) => setInspectorOpen(open),
      setShowChrome: (show) => {
        stateRef.current.showChrome = show;
        setShowChrome(show);
        if (!show) {
          stateRef.current.selectedId = null;
          setSelectedId(null);
        }
      },
      setShowPills: (show, scale) => {
        stateRef.current.showPills = show;
        setShowPills(show);
        if (typeof scale === 'number' && Number.isFinite(scale)) {
          const clamped = Math.max(0.6, Math.min(3.5, scale));
          stateRef.current.pillScale = clamped;
          setPillScale(clamped);
        }
      },
      setShowLabels: (show) => {
        stateRef.current.showLabels = show;
        setShowLabels(show);
      },
      setShowFixtures: (show) => {
        stateRef.current.showFixtures = show;
        setShowFixtures(show);
      },
      setShowDecor: (show) => {
        stateRef.current.showDecor = show;
        setShowDecor(show);
      },
      setBackdrop: (url, opts) => {
        const nextUrl = url && url.trim() ? url.trim() : null;
        stateRef.current.backdropUrl = nextUrl;
        setBackdropUrl(nextUrl);
        if (opts?.wallVisibility && VALID_WALL_VIS.includes(opts.wallVisibility)) {
          stateRef.current.wallVisibility = opts.wallVisibility;
          setWallVisibility(opts.wallVisibility);
        } else if (!nextUrl && !opts?.wallVisibility) {
          stateRef.current.wallVisibility = 'solid';
          setWallVisibility('solid');
        }
        if (typeof opts?.fieldOpacity === 'number' && Number.isFinite(opts.fieldOpacity)) {
          const clamped = Math.max(0, Math.min(1, opts.fieldOpacity));
          stateRef.current.fieldOpacity = clamped;
          setFieldOpacity(clamped);
        }
        if (opts?.showFixtures !== undefined) {
          stateRef.current.showFixtures = opts.showFixtures;
          setShowFixtures(opts.showFixtures);
        }
        if (opts?.showDecor !== undefined) {
          stateRef.current.showDecor = opts.showDecor;
          setShowDecor(opts.showDecor);
        }
      },
      setWallVisibility: (mode) => {
        if (!VALID_WALL_VIS.includes(mode)) return;
        stateRef.current.wallVisibility = mode;
        setWallVisibility(mode);
      },
      setSelectedId: (id) => {
        stateRef.current.selectedId = id;
        setSelectedId(id);
      },
      setPaused: (b) => {
        stateRef.current.paused = b;
        setPaused(b);
      },
      setSimSpeed: (s) => {
        stateRef.current.simSpeed = s;
        setSimSpeed(s);
      },
      setTimeScale: (scale, rampMs = 0) => {
        const clamped = Math.max(0.1, Math.min(4.0, scale));
        const st = stateRef.current;
        pushCue('setTimeScale', { scale: clamped, rampMs });
        if (rampMs > 16) {
          st.timeScaleAnim = {
            startMs: performance.now(),
            durationMs: rampMs,
            from: st.timeScale,
            to: clamped,
          };
        } else {
          st.timeScaleAnim = null;
          st.timeScale = clamped;
        }
      },
      setUnits: (nextUnits) => {
        const u: UnitSystem = nextUnits === 'imperial' ? 'imperial' : 'metric';
        stateRef.current.units = u;
        setUnits(u);
      },
      setFixedTempRange: (range) => {
        const next: [number, number] | null =
          range && Number.isFinite(range[0]) && Number.isFinite(range[1]) && range[1] > range[0]
            ? [range[0], range[1]]
            : null;
        stateRef.current.fixedTempRange = next;
        setFixedTempRange(next);
      },
      setThermalRange: (minC, maxC) => {
        const next: [number, number] | null =
          typeof minC === 'number' &&
          typeof maxC === 'number' &&
          Number.isFinite(minC) &&
          Number.isFinite(maxC) &&
          maxC > minC
            ? [minC, maxC]
            : null;
        stateRef.current.fixedTempRange = next;
        setFixedTempRange(next);
      },
      setDisplay: (patch) => {
        if (patch.particleOpacity !== undefined) {
          stateRef.current.particleOpacity = patch.particleOpacity;
          setParticleOpacity(patch.particleOpacity);
        }
        if (patch.trailDecay !== undefined) {
          stateRef.current.trailDecay = patch.trailDecay;
          setTrailDecay(patch.trailDecay);
        }
        if (patch.contourStrength !== undefined) {
          stateRef.current.contourStrength = patch.contourStrength;
          setContourStrength(patch.contourStrength);
        }
        if (patch.fieldOpacity !== undefined) {
          const clamped = Math.max(0, Math.min(1, patch.fieldOpacity));
          stateRef.current.fieldOpacity = clamped;
          setFieldOpacity(clamped);
        }
      },
      setWipe: (patch) => {
        const st = stateRef.current;
        st.wipeAnim = null;
        const targetView =
          patch.targetView && VALID_WIPE_VIEWS.includes(patch.targetView)
            ? patch.targetView
            : st.wipe.targetView;
        st.wipe = {
          ...st.wipe,
          ...patch,
          targetView,
          progress:
            patch.progress !== undefined
              ? Math.max(0, Math.min(1, patch.progress))
              : st.wipe.progress,
        };
      },
      animateWipe: (opts) => {
        const st = stateRef.current;
        const targetView: WipeViewMode = VALID_WIPE_VIEWS.includes(opts.toView)
          ? opts.toView
          : 'thermal';
        const mode = opts.mode ?? 'curtain';
        const durationMs = Math.max(80, opts.durationMs ?? 720);
        const stopAt = Math.max(0, Math.min(1, opts.stopAt ?? 1.0));
        const ease = opts.ease ?? 'ease-in-out';
        // Seamless continuation when resuming an active split-wipe on the same (mode, targetView)
        const continuing = st.wipe.mode === mode && st.wipe.targetView === targetView;
        const from =
          opts.from !== undefined
            ? Math.max(0, Math.min(1, opts.from))
            : continuing
              ? st.wipe.progress
              : 0;
        st.wipe = {
          ...st.wipe,
          mode,
          targetView,
          angle: opts.angle ?? st.wipe.angle,
          x: opts.origin ? opts.origin[0] : st.wipe.x,
          y: opts.origin ? opts.origin[1] : st.wipe.y,
          radius: opts.radius ?? st.wipe.radius,
          progress: from,
        };
        pushCue('animateWipe', { toView: targetView, mode, durationMs, from, stopAt, ease });
        return new Promise<void>((resolve) => {
          if (st.wipeAnim) st.wipeAnim.resolve();
          st.wipeAnim = {
            startMs: performance.now(),
            durationMs,
            from,
            to: stopAt,
            targetView,
            mode,
            ease,
            commitOnDone: stopAt >= 0.999 && targetView !== 'raw',
            resolve,
          };
        });
      },
      animateLoupe: (opts) => {
        const st = stateRef.current;
        const targetView: WipeViewMode =
          opts.targetView && VALID_WIPE_VIEWS.includes(opts.targetView)
            ? opts.targetView
            : 'thermal';
        const durationMs = Math.max(100, opts.durationMs ?? 1600);
        const ease = opts.ease ?? 'ease-in-out';
        st.wipe = {
          ...st.wipe,
          mode: 'loupe',
          targetView,
          progress: 1.0,
          x: opts.from[0],
          y: opts.from[1],
          radius: opts.radius ?? 0.22,
        };
        pushCue('animateLoupe', { from: opts.from, to: opts.to, targetView, durationMs });
        return new Promise<void>((resolve) => {
          if (st.loupeAnim) st.loupeAnim.resolve();
          st.loupeAnim = {
            startMs: performance.now(),
            durationMs,
            fromX: opts.from[0],
            fromY: opts.from[1],
            toX: opts.to[0],
            toY: opts.to[1],
            ease,
            resolve,
          };
        });
      },
      setShaderFx: (patch) => {
        const st = stateRef.current;
        const nextRake = patch.smokeRake
          ? { ...st.shaderFx.smokeRake, ...patch.smokeRake }
          : st.shaderFx.smokeRake;
        st.shaderFx = {
          ...st.shaderFx,
          ...patch,
          smokeRake: nextRake,
        };
        if (patch.smokeRake) {
          syncRakeToEngine(nextRake);
        }
      },
      applyShaderPreset: (preset) => {
        if (!VALID_SHADER_PRESETS.includes(preset)) return;
        const st = stateRef.current;
        const p = SHADER_PRESETS[preset];
        const nextRake: SmokeRakeOptions = {
          ...DEFAULT_SHADER_FX.smokeRake,
          ...(p.smokeRake ?? {}),
        };
        st.shaderFx = {
          ...DEFAULT_SHADER_FX,
          ...p,
          smokeRake: nextRake,
        };
        syncRakeToEngine(nextRake);
        pushCue('applyShaderPreset', { preset });
      },
      setBackdropDim: (amount, durationMs = 0) => {
        const clamped = Math.max(0, Math.min(0.55, amount));
        const st = stateRef.current;
        pushCue('setBackdropDim', { amount: clamped, durationMs });
        if (durationMs > 16) {
          st.dimAnim = {
            startMs: performance.now(),
            durationMs,
            from: st.shaderFx.backdropDim,
            to: clamped,
          };
        } else {
          st.dimAnim = null;
          st.shaderFx = { ...st.shaderFx, backdropDim: clamped };
        }
      },
      setFocusSpot: (spot, durationMs = 280) => {
        const st = stateRef.current;
        const cur: FocusSpotConfig = st.focusSpot ?? {
          x: spot?.x ?? 0.5,
          y: spot?.y ?? 0.5,
          radius: spot?.radius ?? 0.28,
          strength: 0,
        };
        const target: FocusSpotConfig = spot
          ? {
              x: Math.max(0, Math.min(1, spot.x ?? cur.x)),
              y: Math.max(0, Math.min(1, spot.y ?? cur.y)),
              radius: Math.max(0.08, Math.min(0.65, spot.radius ?? cur.radius)),
              strength: Math.max(0, Math.min(0.65, spot.strength ?? 0.42)),
            }
          : { ...cur, strength: 0 };
        pushCue('setFocusSpot', { spot: spot ? target : null, durationMs });
        if (durationMs > 16) {
          st.spotAnim = {
            startMs: performance.now(),
            durationMs,
            from: cur,
            to: target,
            clearOnDone: !spot,
          };
        } else {
          st.spotAnim = null;
          st.focusSpot = spot ? target : null;
        }
      },
      setSmokeRake: (opts) => {
        const st = stateRef.current;
        const nextRake: SmokeRakeOptions = { ...st.shaderFx.smokeRake, ...opts };
        st.shaderFx = { ...st.shaderFx, smokeRake: nextRake };
        syncRakeToEngine(nextRake);
        pushCue('setSmokeRake', {
          enabled: nextRake.enabled,
          mode: nextRake.mode ?? 'upwind',
          bands: nextRake.bands ?? 7,
          pulsePeriodSec: nextRake.pulsePeriodSec ?? 0,
          pulsePhaseOffsetSec: nextRake.pulsePhaseOffsetSec ?? 0,
        });
      },
      resetPulseClock: () => {
        stateRef.current.pulseOriginMs = performance.now();
        pushCue('resetPulseClock');
      },
      triggerDyePulse: (opts) => {
        const intensity = opts?.intensity ?? 1.0;
        const x = opts?.x ?? -1;
        const y = opts?.y ?? -1;
        const radiusCells = opts?.radiusCells ?? 8.0;
        const tempDelta = opts?.tempDelta ?? 0;
        engineRef.current?.triggerDyePulse(intensity, x, y, radiusCells, tempDelta);
        pushCue('triggerDyePulse', { intensity, x, y });
      },
      setCamera: (cam) => {
        const st = stateRef.current;
        st.camAnim = null;
        st.camera = {
          zoom: Math.max(1, Math.min(3, cam.zoom ?? st.camera.zoom)),
          panX: Math.max(0, Math.min(1, cam.panX ?? st.camera.panX)),
          panY: Math.max(0, Math.min(1, cam.panY ?? st.camera.panY)),
        };
      },
      animateCamera: (opts) => {
        const st = stateRef.current;
        const durationMs = Math.max(80, opts.durationMs ?? 700);
        const ease = opts.ease ?? 'ease-in-out';
        const from = { ...st.camera };
        const to: CameraState = {
          zoom: Math.max(1, Math.min(3, opts.zoom ?? from.zoom)),
          panX: Math.max(0, Math.min(1, opts.panX ?? from.panX)),
          panY: Math.max(0, Math.min(1, opts.panY ?? from.panY)),
        };
        pushCue('animateCamera', { to, durationMs, ease });
        return new Promise<void>((resolve) => {
          if (st.camAnim) st.camAnim.resolve();
          st.camAnim = {
            startMs: performance.now(),
            durationMs,
            from,
            to,
            ease,
            resolve,
          };
        });
      },
      getCueLog: () => stateRef.current.cueLog.map((c) => ({ ...c })),
      resetCueLog: () => {
        stateRef.current.cueOriginMs = performance.now();
        stateRef.current.cueLog = [];
      },
      setEnv: (patch) => {
        const next = { ...stateRef.current.env, ...patch };
        stateRef.current.env = next;
        setEnv(next);
        engineRef.current?.setEnvironment(next);
      },
      getEnv: () => ({ ...stateRef.current.env }),
      setRollingRoad: (enabled) => {
        const next = Boolean(enabled);
        stateRef.current.rollingRoad = next;
        setRollingRoad(next);
        engineRef.current?.setMovingGround(next);
      },
      getRollingRoad: () => stateRef.current.rollingRoad,
      setFixture: (idOrLabel, patch) => {
        let matched = false;
        const targetLower = typeof idOrLabel === 'string' ? idOrLabel.toLowerCase() : '';
        const next = stateRef.current.fixtures.map((f) => {
          const isMatch =
            typeof idOrLabel === 'number'
              ? f.id === idOrLabel
              : f.label.toLowerCase() === targetLower;
          if (!isMatch) return f;
          matched = true;
          return { ...f, ...patch };
        });
        if (!matched) return false;
        stateRef.current.fixtures = next;
        setFixtures(next);
        engineRef.current?.setFixtures(next);
        return true;
      },
      setFixtures: (next) => {
        const cloned = next.map((f) => ({ ...f }));
        stateRef.current.fixtures = cloned;
        setFixtures(cloned);
        engineRef.current?.setFixtures(cloned);
      },
      getFixtures: () => stateRef.current.fixtures.map((f) => ({ ...f })),
      warmup: (seconds) => stepSync(Math.round(Math.max(0, seconds) * 60), FIXED_DT),
      prewarm: (simSeconds, trailFrames = 24) => {
        const snap = stepSync(Math.round(Math.max(0, simSeconds) * 60), FIXED_DT);
        const eng = engineRef.current;
        const ren = rendererRef.current;
        const canvas = gpuCanvasRef.current;
        const st = stateRef.current;
        if (eng && ren && canvas) {
          const { fieldA, fieldB, fieldC, indoorMask } = eng.fieldViews();
          const curStats = eng.readStats();
          const [tMin, tMax] = st.fixedTempRange ?? [
            Math.min(st.env.outdoorTemp, 12, curStats.minTemp - 1),
            Math.max(st.env.outdoorTemp + 2, Math.min(54, Math.max(34, curStats.maxTemp + 1))),
          ];
          ren.syncBackdropImage(st.backdropUrl ? backdropImgRef.current : null, st.backdropUrl);
          const nFrames = Math.max(1, Math.min(90, Math.round(trailFrames)));
          const fallbackW = eng.nx >= eng.ny ? 960 : 600;
          const fallbackH = eng.nx >= eng.ny ? 600 : 1066;
          for (let k = 0; k < nFrames; k++) {
            ren.render(canvas.width || fallbackW, canvas.height || fallbackH, fieldA, fieldB, fieldC, indoorMask, {
              dt: FIXED_DT,
              time: curStats.simTime + k * FIXED_DT,
              viewMode: st.viewMode,
              theme: st.theme,
              domainWidthM: st.env.domainWidthM,
              particleOpacity: st.particleOpacity,
              contourStrength: st.contourStrength,
              trailDecay: st.trailDecay,
              tempMin: tMin,
              tempMax: tMax,
              windSpeed: st.env.windSpeed,
              windAngle: st.env.windAngle,
              backdropMode: Boolean(st.backdropUrl),
              wallAlpha: WALL_VISIBILITY_ALPHA[st.wallVisibility],
              fieldOpacity: st.fieldOpacity,
              outdoorTemp: st.env.outdoorTemp,
              wipe: st.wipe,
              fx: st.shaderFx,
              focusSpot: st.focusSpot,
              camera: st.camera,
            });
          }
        }
        return snap;
      },
      stepSim: (steps, dt = FIXED_DT) => stepSync(steps, dt),
      resetFluid: (clearTrails = true) => {
        const curEnv = stateRef.current.env;
        engineRef.current?.resetFields(curEnv.indoorInitTemp, curEnv.indoorInitRh);
        if (clearTrails) rendererRef.current?.clearTrails();
        const snap = readSnapshot();
        setStats(snap.stats);
        setProbeSamples(new Map(stateRef.current.probeSamples));
      },
      clearTrails: () => rendererRef.current?.clearTrails(),
      getStats: () => (engineRef.current ? { ...engineRef.current.readStats() } : { ...DEFAULT_STATS }),
      getSnapshot: readSnapshot,
      samplePoint: (x, y) => engineRef.current?.samplePoint(x, y) ?? null,
      injectPointer: (nx, ny, vx, vy, radiusCells = 6.5, addSmoke = 0.45, tempDelta = 0) => {
        engineRef.current?.injectPointer(nx, ny, vx, vy, radiusCells, addSmoke, tempDelta);
      },
    };

    window.__windStudio = api;
    return () => {
      if (window.__windStudio === api) {
        delete window.__windStudio;
      }
    };
  }, [loadPreset, loadScene]);

  // Selected fixture helper
  const selectedFixture = useMemo(
    () => fixtures.find((f) => f.id === selectedId) ?? null,
    [fixtures, selectedId]
  );

  const updateSelectedFixture = useCallback(
    (patch: Partial<Fixture>) => {
      if (selectedId === null) return;
      setFixtures((prev) => prev.map((f) => (f.id === selectedId ? { ...f, ...patch } : f)));
    },
    [selectedId]
  );

  const deleteSelectedFixture = useCallback(() => {
    if (selectedId === null) return;
    setFixtures((prev) => prev.filter((f) => f.id !== selectedId));
    setSelectedId(null);
  }, [selectedId]);

  // Toggle recording
  const toggleRecording = useCallback(async () => {
    if (recorderRef.current) {
      const rec = recorderRef.current;
      recorderRef.current = null;
      setIsRecording(false);
      const blob = await rec.stop();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const ext = blob.type.includes('mp4') ? 'mp4' : 'webm';
      a.href = url;
      a.download = `bebou-wind-${presetId}-${Date.now()}.${ext}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 3000);
    } else {
      const gpuCanvas = gpuCanvasRef.current;
      if (!gpuCanvas) return;
      const rec = startCanvasRecording(gpuCanvas.width, gpuCanvas.height);
      if (!rec) return;
      recorderRef.current = rec;
      recordStartRef.current = performance.now();
      setRecordSec(0);
      setIsRecording(true);
    }
  }, [presetId]);

  // Toggle Director Showcase
  const toggleDirector = useCallback(() => {
    setDirectorActive((prev) => {
      const next = !prev;
      if (next) {
        stateRef.current.directorStart = performance.now();
        stateRef.current.directorCueIdx = -1;
        setPaused(false);
      } else {
        setDirectorCaption('');
      }
      return next;
    });
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLSelectElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      const k = e.key.toLowerCase();
      if (k === ' ') {
        e.preventDefault();
        setPaused((p) => !p);
      } else if (k === '1') {
        setViewMode('composite');
      } else if (k === '2') {
        setViewMode('thermal');
      } else if (k === '3') {
        setViewMode('airflow');
      } else if (k === '4') {
        setViewMode('humidity');
      } else if (k === '5') {
        setViewMode('comfort');
      } else if (k === 'c') {
        setCinemaMode((c) => !c);
      } else if (k === 'l') {
        setTheme((t) => (t === 'light' ? 'tunnel' : 'light'));
      } else if (k === 'd') {
        setFixtures((prev) => {
          const anyOpen = prev.some((f) => f.kind === 'door' && f.openRatio > 0.5);
          return prev.map((f) =>
            f.kind === 'door' ? { ...f, openRatio: anyOpen ? 0 : 1 } : f
          );
        });
      } else if (k === 'w') {
        setFixtures((prev) => {
          const anyOpen = prev.some((f) => f.kind === 'window' && f.openRatio > 0.5);
          return prev.map((f) =>
            f.kind === 'window' ? { ...f, openRatio: anyOpen ? 0 : 1 } : f
          );
        });
      } else if (k === 'r') {
        engineRef.current?.resetFields(env.indoorInitTemp, env.indoorInitRh);
        rendererRef.current?.clearTrails();
      } else if (k === 'delete' || k === 'backspace') {
        if (selectedId !== null) {
          deleteSelectedFixture();
        }
      } else if (k === '?') {
        setShowShortcuts((s) => !s);
      } else if (k === 'escape') {
        setCinemaMode(false);
        setShowShortcuts(false);
        setImportOpen(false);
        setTool('interact');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [deleteSelectedFixture, env.indoorInitRh, env.indoorInitTemp, selectedId]);

  // Canvas pointer interaction handlers
  const getCanvasCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const nx = Math.max(0.01, Math.min(0.99, px / Math.max(rect.width, 1)));
    const ny = Math.max(0.01, Math.min(0.99, py / Math.max(rect.height, 1)));
    return { px, py, nx, ny, width: rect.width, height: rect.height };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const { px, py, nx, ny, width, height } = getCanvasCoords(e);

    if (tool === 'wall' || tool === 'eraseWall') {
      dragRef.current = {
        active: true,
        hit: null,
        startPx: px,
        startPy: py,
        lastNx: nx,
        lastNy: ny,
        lastTs: performance.now(),
        moved: false,
        wallOrigin: { x: nx, y: ny },
      };
      stateRef.current.wallDraft = {
        x0: nx,
        y0: ny,
        x1: nx,
        y1: ny,
        erase: tool === 'eraseWall',
      };
      return;
    }

    if (tool === 'wand') {
      dragRef.current = {
        active: true,
        hit: null,
        startPx: px,
        startPy: py,
        lastNx: nx,
        lastNy: ny,
        lastTs: performance.now(),
        moved: false,
        wallOrigin: null,
      };
      engineRef.current?.injectPointer(nx, ny, 0, 0, 7, 0.72, 0);
      return;
    }

    if (tool === 'probe') {
      const id = nextIdRef.current++;
      setProbes((prev) => [
        ...prev.slice(-5),
        {
          id,
          label: `P${prev.length + 1}`,
          x: nx,
          y: ny,
          historyTemp: [],
          historyRh: [],
          historySpeed: [],
        },
      ]);
      setTool('interact');
      return;
    }

    if (tool !== 'interact') {
      // Place a new HVAC / architectural fixture immediately!
      const id = nextIdRef.current++;
      const f = createFixture(tool as FixtureKind, id, nx, ny);
      setFixtures((prev) => [...prev, f]);
      setSelectedId(id);
      setTool('interact');
      return;
    }

    // Interact mode: hit-test fixtures / handles / probes
    const hit = hitTestCanvas(px, py, width, height, fixtures, probes, selectedId);
    dragRef.current = {
      active: true,
      hit,
      startPx: px,
      startPy: py,
      lastNx: nx,
      lastNy: ny,
      lastTs: performance.now(),
      moved: false,
      wallOrigin: null,
    };

    if (hit?.type === 'fixture') {
      setSelectedId(hit.id);
    } else if (!hit) {
      setSelectedId(null);
      // Even in Select mode, dragging empty air gently stirs a puff of breeze
      engineRef.current?.injectPointer(nx, ny, 0, 0, 5.0, 0.22, 0);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { px, py, nx, ny, width, height } = getCanvasCoords(e);
    stateRef.current.hoverPos = { x: nx, y: ny };

    const d = dragRef.current;
    if (!d.active) {
      const hit = hitTestCanvas(px, py, width, height, fixtures, probes, selectedId);
      stateRef.current.hoveredId = hit?.type === 'fixture' ? hit.id : null;
      return;
    }

    if (Math.hypot(px - d.startPx, py - d.startPy) > 5) {
      d.moved = true;
    }

    if (d.wallOrigin) {
      const snapped = snapWallEnd(d.wallOrigin.x, d.wallOrigin.y, nx, ny, e.shiftKey);
      stateRef.current.wallDraft = {
        x0: d.wallOrigin.x,
        y0: d.wallOrigin.y,
        x1: snapped.x1,
        y1: snapped.y1,
        erase: tool === 'eraseWall',
      };
      return;
    }

    if (tool === 'wand' || !d.hit) {
      const now = performance.now();
      const dtSec = Math.max(0.006, Math.min(0.05, (now - d.lastTs) / 1000 || 0.016));
      const rateScale = Math.min(1.5, dtSec / 0.016);
      const vx = ((nx - d.lastNx) * env.domainWidthM) / dtSec;
      const vy = ((ny - d.lastNy) * env.domainWidthM * (height / Math.max(width, 1))) / dtSec;
      const clampedVx = Math.max(-7, Math.min(7, vx * 0.45));
      const clampedVy = Math.max(-7, Math.min(7, vy * 0.45));
      engineRef.current?.injectPointer(
        nx,
        ny,
        clampedVx,
        clampedVy,
        tool === 'wand' ? 7.5 : 5.0,
        (tool === 'wand' ? 0.65 : 0.16) * rateScale,
        0
      );
      d.lastNx = nx;
      d.lastNy = ny;
      d.lastTs = now;
      return;
    }

    if (d.hit.type === 'probe') {
      const pid = d.hit.id;
      setProbes((prev) => prev.map((p) => (p.id === pid ? { ...p, x: nx, y: ny } : p)));
      return;
    }

    if (d.hit.type === 'fixture') {
      const fid = d.hit.id;
      const handle = d.hit.handle;
      setFixtures((prev) =>
        prev.map((f) => {
          if (f.id !== fid) return f;
          if (handle === 'rotate') {
            const ang = Math.atan2(ny - f.y, nx - f.x);
            return { ...f, angle: ang };
          }
          if (handle === 'resize') {
            const nextW = Math.max(0.06, Math.min(0.65, Math.abs(nx - f.x) * 2));
            const nextH = Math.max(0.06, Math.min(0.7, Math.abs(ny - f.y) * 2));
            return { ...f, width: nextW, height: nextH };
          }
          return { ...f, x: nx, y: ny };
        })
      );
    }
  };

  const handlePointerUp = () => {
    const d = dragRef.current;
    if (!d.active) return;

    if (d.wallOrigin && stateRef.current.wallDraft) {
      const wd = stateRef.current.wallDraft;
      const len = Math.hypot(wd.x1 - wd.x0, wd.y1 - wd.y0);
      if (len > 0.01) {
        engineRef.current?.paintWallSegment(
          wd.x0,
          wd.y0,
          wd.x1,
          wd.y1,
          wd.erase ? 3.0 : 1.6,
          !wd.erase
        );
        if (!wd.erase) {
          setWalls((prev) => [...prev, { x0: wd.x0, y0: wd.y0, x1: wd.x1, y1: wd.y1, thickness: 1.6 }]);
        }
      }
      stateRef.current.wallDraft = null;
    } else if (!d.moved && d.hit?.type === 'fixture') {
      // Single click on a Door or Window instantaneously toggles Open / Ajar / Closed!
      const fid = d.hit.id;
      const target = fixtures.find((f) => f.id === fid);
      if (target && (target.kind === 'door' || target.kind === 'window')) {
        setFixtures((prev) =>
          prev.map((f) => (f.id === fid ? { ...f, openRatio: cycleOpenRatio(f.openRatio) } : f))
        );
      }
    }

    dragRef.current.active = false;
    dragRef.current.wallOrigin = null;
  };

  const handleDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const hit = hitTestCanvas(px, py, rect.width, rect.height, fixtures, probes, selectedId);
    if (hit?.type === 'fixture') {
      const fid = hit.id;
      setFixtures((prev) =>
        prev.map((f) =>
          f.id === fid && f.kind !== 'door' && f.kind !== 'window'
            ? { ...f, enabled: !f.enabled }
            : f
        )
      );
    }
  };

  // JSON scene export / import
  const handleExportJson = () => {
    const json = serializeScene(presetId, env, walls, fixtures, probes, rooms, decor, {
      solidGroundY,
      solidCeilingY,
      windTunnel,
      rollingRoad,
      preserveAirGapCells,
      wheels,
      forceAnchor: forceAnchor ?? undefined,
    });
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `wind-scene-${presetId}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };

  const handleImportJsonFile = (file: File) => {
    file.text().then((txt) => {
      const parsed = parseSerializedScene(txt);
      if (!parsed) return;
      loadScene(parsed);
    });
  };

  // Color scale bar legend for active ViewMode
  const legendSpec = useMemo(() => {
    const [rawMin, rawMax] = fixedTempRange ?? [
      Math.min(env.outdoorTemp, 12, stats.minTemp - 1),
      Math.max(env.outdoorTemp + 2, Math.min(54, Math.max(34, stats.maxTemp + 1))),
    ];
    const tMin = Math.round(rawMin);
    const tMax = Math.round(rawMax);
    const maxFlowRef = Math.max(3.5, env.windSpeed * 1.15);
    switch (viewMode) {
      case 'thermal':
        return {
          title: 'Thermal IR',
          min: formatTempShort(tMin, units),
          mid: formatTempShort((tMin + tMax) * 0.5, units),
          max: formatTempShort(tMax, units),
          grad: backdropUrl
            ? 'linear-gradient(90deg, #1A8FF5, #42CCF5, #E0F0EB, #FFB838, #F5425C, #FFED8F)'
            : 'linear-gradient(90deg, #0D0A2E, #381A8A, #AD2673, #F07024, #FCD640, #FCFCE0)',
        };
      case 'airflow':
        return {
          title: 'Airflow Speed',
          min: units === 'imperial' ? '0 mph' : '0 m/s',
          mid: formatSpeed(maxFlowRef * 0.5, units, 1),
          max: `${formatSpeed(maxFlowRef, units, 1)}+`,
          grad:
            theme === 'light'
              ? 'linear-gradient(90deg, #F7F7FA, #D9EDFA, #8ACCF0, #FAC757, #E64270)'
              : 'linear-gradient(90deg, #0D121C, #12385C, #0F85AD, #F0B838, #F54770)',
        };
      case 'humidity':
        return {
          title: 'Relative Humidity',
          min: '15% Dry',
          mid: '55% RH',
          max: '95% Dew',
          grad: 'linear-gradient(90deg, #F5E6D0, #D9EDF8, #5CB5F0, #6B57D1, #F03D85)',
        };
      case 'comfort':
        return {
          title: 'Thermal Comfort',
          min: 'Cold',
          mid: `Ideal ${formatTemp(21.5, units, 1)}`,
          max: 'Warm / Muggy',
          grad: 'linear-gradient(90deg, #4B9BF5, #6EE7B7, #F9735B)',
        };
      default:
        return {
          title: 'Airflow + Temp',
          min: formatTempShort(tMin, units),
          mid: formatTempShort((tMin + tMax) * 0.5, units),
          max: formatTempShort(tMax, units),
          grad:
            theme === 'light'
              ? 'linear-gradient(90deg, #AEDDFC, #CCF0F2, #F5F5FA, #FCDBB8, #FAAB94)'
              : 'linear-gradient(90deg, #124294, #10768F, #1E3848, #9E4C1E, #E0382E)',
        };
    }
  }, [backdropUrl, env.outdoorTemp, env.windSpeed, fixedTempRange, stats.maxTemp, stats.minTemp, theme, units, viewMode]);

  const formatTimer = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  return (
    <div
      className="wind-shell"
      data-look={theme}
      data-cinema={cinemaMode ? 'true' : 'false'}
      data-aspect={gridDims.aspect}
      suppressHydrationWarning
    >
      {/* Top Studio Bar */}
      {!cinemaMode && (
        <header className="topbar">
          <div className="topbar-left">
            <div className="brand">
              <img src="/favicon.svg" alt="Bebou Wind logo" width={28} height={28} />
              <div className="brand-copy">
                <strong>Wind</strong>
              </div>
            </div>

            <select
              className="preset-select"
              aria-label="Floor plan preset"
              value={presetId}
              onChange={(e) => {
                if (e.target.value !== 'imported' && e.target.value !== 'custom') {
                  loadPreset(e.target.value);
                }
              }}
            >
              <optgroup label="Home & HVAC">
                {PRESET_SCENES.filter((p) => (p.category ?? 'home') === 'home').map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Wind Tunnel">
                {PRESET_SCENES.filter((p) => Boolean(p.windTunnel)).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Physics & Landmarks">
                {PRESET_SCENES.filter((p) => p.category === 'physics' && !p.windTunnel).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </optgroup>
              {presetId === 'imported' && <option value="imported">Imported Floor Plan</option>}
              {presetId === 'custom' && <option value="custom">Custom Scene</option>}
            </select>
          </div>

          <nav className="seg view-seg" aria-label="Visualization mode">
            {VIEW_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={viewMode === m.id}
                onClick={() => setViewMode(m.id)}
                title={`${m.label} (${m.keyHint})`}
              >
                {m.label}
              </button>
            ))}
          </nav>

          <div className="topbar-right">
            <div className="seg look-seg" role="group" aria-label="Visual look">
              <button
                type="button"
                aria-pressed={theme === 'light'}
                onClick={() => setTheme('light')}
                title="Studio Light look"
              >
                Light
              </button>
              <button
                type="button"
                aria-pressed={theme === 'tunnel'}
                onClick={() => setTheme('tunnel')}
                title="Dark Wind Tunnel look"
              >
                Tunnel
              </button>
            </div>

            <button
              type="button"
              className="btn"
              onClick={() => setImportOpen(true)}
              title="Import your own house floor plan (PNG, JPG, SVG)"
            >
              Import Plan
            </button>

            <button
              type="button"
              className={`btn ${directorActive ? 'active-chip' : ''}`}
              onClick={toggleDirector}
              title="Play choreographed multi-view demo sequence"
            >
              {directorActive ? 'Stop Demo' : 'Demo'}
            </button>

            <button
              type="button"
              className={`btn ${isRecording ? 'rec-live' : 'primary'}`}
              onClick={toggleRecording}
              title="Record 60fps broadcast video clip"
            >
              {isRecording ? `● ${formatTimer(recordSec)}` : 'Record'}
            </button>

            <button
              type="button"
              className="btn"
              onClick={() => setCinemaMode(true)}
              title="Cinema / Broadcast Mode (C)"
            >
              Cinema
            </button>

            <button
              type="button"
              className="btn inspector-toggle"
              aria-pressed={inspectorOpen}
              onClick={() => setInspectorOpen((v) => !v)}
              title="Toggle inspector panel"
            >
              Panel
            </button>

            <div className="top-links">
              <a href="https://bebou.app" className="author-link">
                bebou.app
              </a>
              <a
                href="https://x.com/pierre_paci"
                target="_blank"
                rel="noopener noreferrer"
                className="author-link"
              >
                @pierre_paci
              </a>
            </div>
          </div>
        </header>
      )}

      {/* Main Studio Workspace */}
      <div className="workspace">
        {/* Left Tactile Tool Dock */}
        {!cinemaMode && (
          <aside className="tool-dock" aria-label="Architectural and HVAC tools">
            <div className="tool-group">
              {TOOLS.filter((t) => t.group === 'edit').map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className="tool-btn"
                  aria-pressed={tool === t.id}
                  onClick={() => setTool(t.id)}
                  title={t.label}
                >
                  <ToolGlyph id={t.id} />
                  <span>{t.label}</span>
                </button>
              ))}
            </div>
            <div className="tool-divider" />
            <div className="tool-group">
              {TOOLS.filter((t) => t.group === 'hvac').map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className="tool-btn"
                  aria-pressed={tool === t.id}
                  onClick={() => setTool(t.id)}
                  title={`Place ${t.label}`}
                >
                  <ToolGlyph id={t.id} />
                  <span>{t.label}</span>
                </button>
              ))}
            </div>
          </aside>
        )}

        {/* Center Live WebGPU Fluid Stage */}
        <main
          className="stage-shell"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f && f.type.startsWith('image/')) {
              handleImportFile(f);
              setImportOpen(true);
            }
          }}
        >
          <div className="stage-wrap">
            {/* Top-Left High-Contrast Telemetry Anchor Card */}
            {showChrome && (
              <div
                className={`hud-anchor ${windTunnel ? 'hud-aero' : ''}`}
                aria-label={windTunnel ? 'Aerodynamic telemetry summary' : 'Indoor climate summary'}
              >
                {windTunnel ? (
                  (() => {
                    const liftDir = liftDirectionLabel(stats.cl);
                    const liftClass =
                      liftDir === 'Lift'
                        ? 'hud-lift'
                        : liftDir === 'Downforce'
                          ? 'hud-downforce'
                          : '';
                    return (
                      <>
                        <div className="hud-metric">
                          <span className="hud-k">DRAG Cd</span>
                          <strong className="hud-v">{formatAeroCoeff(stats.cd)}</strong>
                          <span className="hud-sub">
                            Front {formatAeroCoeff(stats.cdFront)} · Rear {formatAeroCoeff(stats.cdRear)}
                          </span>
                        </div>
                        <div className="hud-sep" />
                        <div className={`hud-metric ${liftClass}`}>
                          <span className="hud-k">VERTICAL Cl</span>
                          <strong className="hud-v">{formatAeroCoeff(stats.cl, true)}</strong>
                          <span className="hud-sub">
                            {liftDir === 'Lift'
                              ? '↑ Lift'
                              : liftDir === 'Downforce'
                                ? '↓ Downforce'
                                : 'Neutral'}
                          </span>
                        </div>
                        <div className="hud-sep" />
                        <div className="hud-metric">
                          <span className="hud-k">AIRSPEED</span>
                          <strong className="hud-v">{formatSpeed(env.windSpeed, units, 1)}</strong>
                          <span className="hud-sub">
                            {rollingRoad ? 'Rolling road' : 'Fixed ground'}
                          </span>
                        </div>
                      </>
                    );
                  })()
                ) : (
                  <>
                    <div className="hud-metric">
                      <span className="hud-k">INDOOR</span>
                      <strong className="hud-v">{formatTemp(stats.avgTemp, units, 1)}</strong>
                    </div>
                    <div className="hud-sep" />
                    <div className="hud-metric">
                      <span className="hud-k">HUMIDITY</span>
                      <strong className="hud-v">{Math.round(stats.avgRh)}%</strong>
                    </div>
                    <div className="hud-sep" />
                    <div className="hud-metric">
                      <span className="hud-k">PEAK AIR</span>
                      <strong className="hud-v">{formatSpeed(stats.maxSpeed, units, 1)}</strong>
                    </div>
                    <div className="hud-sep" />
                    <div className="hud-metric">
                      <span className="hud-k">COMFORT</span>
                      <strong className="hud-v">{Math.round(stats.comfortPct)}%</strong>
                    </div>
                    {stats.condensationPct > 1.5 && (
                      <>
                        <div className="hud-sep" />
                        <div className="hud-metric hud-alert">
                          <span className="hud-k">DEW RISK</span>
                          <strong className="hud-v">{Math.round(stats.condensationPct)}%</strong>
                        </div>
                      </>
                    )}
                  </>
                )}
              </div>
            )}

            <div ref={stageRef} className="stage-frame">
              {backdropUrl && (
                <img
                  ref={backdropImgRef}
                  src={backdropUrl}
                  alt=""
                  className="stage-backdrop"
                />
              )}
              <canvas ref={gpuCanvasRef} className="canvas-layer fluid-canvas" />
              <canvas
                ref={overlayCanvasRef}
                className="canvas-layer overlay-canvas"
                data-tool={tool}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerLeave={() => {
                  stateRef.current.hoverPos = null;
                  setHoverSample(null);
                }}
                onDoubleClick={handleDoubleClick}
              />

              {/* Top-Right Cinema Controls when Cinema Mode is active */}
              {cinemaMode && showChrome && (
                <div className="cinema-bar">
                  {VIEW_MODES.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      className={`cin-btn ${viewMode === m.id ? 'is-on' : ''}`}
                      onClick={() => setViewMode(m.id)}
                    >
                      {m.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className={`cin-btn ${isRecording ? 'is-rec' : ''}`}
                    onClick={toggleRecording}
                  >
                    {isRecording ? `● ${formatTimer(recordSec)}` : 'Record'}
                  </button>
                  <button
                    type="button"
                    className="cin-btn"
                    onClick={() => setCinemaMode(false)}
                  >
                    Exit
                  </button>
                </div>
              )}

              {/* Director Caption Pill */}
              {directorActive && directorCaption && (
                <div className="director-pill">{directorCaption}</div>
              )}

              {/* Honest read-only 2D Cross-Section badge in wind-tunnel mode (desktop + mobile) */}
              {windTunnel && showChrome && !cinemaMode && (
                <span className="aero-badge" role="note" aria-label="2D cross-section wind tunnel">
                  2D CROSS-SECTION
                </span>
              )}

              {/* Bottom-Left Scientific Color Scale Bar */}
              {showChrome && (
                <div className="scale-bar" aria-label="Color scale legend">
                  <div className="scale-head">
                    <span>{legendSpec.title}</span>
                    <span>
                      {windTunnel
                        ? '2D Wind Tunnel'
                        : env.gravityMode
                          ? 'Vertical Buoyancy'
                          : 'Top-Down Plan'}
                    </span>
                  </div>
                  <div className="scale-grad" style={{ background: legendSpec.grad }} />
                  <div className="scale-ticks">
                    <span>{legendSpec.min}</span>
                    <span>{legendSpec.mid}</span>
                    <span>{legendSpec.max}</span>
                  </div>
                </div>
              )}

              {/* Top-Right Live Hover Psychrometric Readout */}
              {!cinemaMode && hoverSample && !hoverSample.isSolid && (
                <div className={`hover-pill ${windTunnel ? 'hover-pill-below-badge' : ''}`}>
                  <span>
                    <b>{formatTemp(hoverSample.temp, units, 1)}</b>
                  </span>
                  <span>{Math.round(hoverSample.rh)}% RH</span>
                  <span>Dew {formatTemp(hoverSample.dewPoint, units, 1)}</span>
                  <span>{formatSpeed(hoverSample.speed, units, 2)}</span>
                </div>
              )}
            </div>

            {/* Bottom-Right (desktop) / Below-canvas (mobile) Playback & Quick Toggle Bar */}
            {!cinemaMode && (
              <div className="playbar">
                <button
                  type="button"
                  className="play-btn"
                  onClick={() => setPaused((p) => !p)}
                  title="Play / Pause (Space)"
                >
                  {paused ? 'Play' : 'Pause'}
                </button>
                <div className="speed-pills">
                  {([1, 2, 4] as const).map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      aria-pressed={simSpeed === sp}
                      onClick={() => setSimSpeed(sp)}
                    >
                      {sp}×
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="play-btn"
                  onClick={() => {
                    engineRef.current?.resetFields(env.indoorInitTemp, env.indoorInitRh);
                    rendererRef.current?.clearTrails();
                  }}
                  title="Reset airflow and temperature (R)"
                >
                  Reset
                </button>
                {(!windTunnel || fixtures.some((f) => f.kind === 'door')) && (
                  <button
                    type="button"
                    className="play-btn"
                    onClick={() =>
                      setFixtures((prev) => {
                        const anyOpen = prev.some((f) => f.kind === 'door' && f.openRatio > 0.5);
                        return prev.map((f) =>
                          f.kind === 'door' ? { ...f, openRatio: anyOpen ? 0 : 1 } : f
                        );
                      })
                    }
                    title="Toggle all doors (D)"
                  >
                    Doors
                  </button>
                )}
                {(!windTunnel || fixtures.some((f) => f.kind === 'window')) && (
                  <button
                    type="button"
                    className="play-btn"
                    onClick={() =>
                      setFixtures((prev) => {
                        const anyOpen = prev.some((f) => f.kind === 'window' && f.openRatio > 0.5);
                        return prev.map((f) =>
                          f.kind === 'window' ? { ...f, openRatio: anyOpen ? 0 : 1 } : f
                        );
                      })
                    }
                    title="Toggle all windows (W)"
                  >
                    Windows
                  </button>
                )}
                <button
                  type="button"
                  className="play-btn"
                  onClick={() => setShowShortcuts((s) => !s)}
                  title="Keyboard shortcuts (?)"
                >
                  ?
                </button>
              </div>
            )}
          </div>
        </main>

        {/* Right Precision Inspector Panel */}
        {!cinemaMode && inspectorOpen && (
          <aside className="inspector" aria-label="Simulation controls">
            {/* Wind Tunnel Ground Boundary & Quick A/B Controls */}
            {windTunnel && (
              <section className="panel-sec" aria-label="Wind tunnel controls">
                <div className="sec-head">
                  <h2>Wind Tunnel</h2>
                </div>
                <div className="ctrl-stack">
                  <div className="seg ground-seg" role="group" aria-label="Ground boundary">
                    <button
                      type="button"
                      aria-pressed={rollingRoad}
                      onClick={() => setRollingRoad(true)}
                    >
                      Rolling Road
                    </button>
                    <button
                      type="button"
                      aria-pressed={!rollingRoad}
                      onClick={() => setRollingRoad(false)}
                    >
                      Fixed Ground
                    </button>
                  </div>
                  <p className="hint">
                    {rollingRoad
                      ? 'Ground belt matches tunnel airspeed.'
                      : 'Stationary floor slows underbody air.'}
                  </p>
                  <div className="row-btns wt-presets">
                    <button
                      type="button"
                      className={`btn sm ${presetId === 'roof-box-fwd' ? 'active-chip' : ''}`}
                      onClick={() => loadPreset('roof-box-fwd')}
                    >
                      Box Forward
                    </button>
                    <button
                      type="button"
                      className={`btn sm ${presetId === 'roof-box-bwd' ? 'active-chip' : ''}`}
                      onClick={() => loadPreset('roof-box-bwd')}
                    >
                      Box Backwards
                    </button>
                    <button
                      type="button"
                      className={`btn sm ${presetId === 'rear-wing-downforce' ? 'active-chip' : ''}`}
                      onClick={() => loadPreset('rear-wing-downforce')}
                    >
                      Car Wing
                    </button>
                  </div>
                </div>
              </section>
            )}

            {/* Selected Fixture Inspector (hidden on clean wind-tunnel presets until a fixture is placed) */}
            {(!windTunnel || selectedFixture !== null || fixtures.length > 0) && (
            <section className="panel-sec">
              <div className="sec-head">
                <h2>{selectedFixture ? selectedFixture.label : 'Fixture Inspector'}</h2>
                {selectedFixture && (
                  <button
                    type="button"
                    className="del-btn"
                    onClick={deleteSelectedFixture}
                    title="Delete selected fixture"
                  >
                    Remove
                  </button>
                )}
              </div>

              {!selectedFixture ? (
                <p className="hint">
                  Click any window, door, AC, heater, or floor zone to inspect. Click doors/windows to snap open or closed.
                </p>
              ) : (
                <div className="ctrl-stack">
                  {(selectedFixture.kind === 'window' || selectedFixture.kind === 'door') && (
                    <>
                      <div className="seg">
                        {[
                          { label: 'Closed', val: 0 },
                          {
                            label: selectedFixture.kind === 'door' ? 'Ajar' : 'Cracked',
                            val: 0.45,
                          },
                          { label: 'Open', val: 1 },
                        ].map((opt) => (
                          <button
                            key={opt.label}
                            type="button"
                            aria-pressed={
                              Math.abs(selectedFixture.openRatio - opt.val) < 0.22
                            }
                            onClick={() => updateSelectedFixture({ openRatio: opt.val })}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>

                      <label className="ctrl-row">
                        <span>
                          Opening ({openStateLabel(selectedFixture.kind, selectedFixture.openRatio)})
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={selectedFixture.openRatio}
                          onChange={(e) =>
                            updateSelectedFixture({ openRatio: parseFloat(e.target.value) })
                          }
                        />
                      </label>

                      <label className="ctrl-row">
                        <span>
                          Width (
                          {units === 'imperial'
                            ? `${(selectedFixture.width * env.domainWidthM * 3.28084).toFixed(1)} ft`
                            : `${(selectedFixture.width * env.domainWidthM).toFixed(1)} m`}
                          )
                        </span>
                        <input
                          type="range"
                          min={0.05}
                          max={0.32}
                          step={0.01}
                          value={selectedFixture.width}
                          onChange={(e) =>
                            updateSelectedFixture({ width: parseFloat(e.target.value) })
                          }
                        />
                      </label>

                      <div className="row-btns">
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => updateSelectedFixture({ angle: 0 })}
                        >
                          Horizontal
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => updateSelectedFixture({ angle: Math.PI * 0.5 })}
                        >
                          Vertical
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() =>
                            updateSelectedFixture({ angle: selectedFixture.angle + Math.PI / 6 })
                          }
                        >
                          +30°
                        </button>
                      </div>
                    </>
                  )}

                  {selectedFixture.kind !== 'window' && selectedFixture.kind !== 'door' && (
                    <div className="seg">
                      <button
                        type="button"
                        aria-pressed={selectedFixture.enabled}
                        onClick={() => updateSelectedFixture({ enabled: true })}
                      >
                        Power On
                      </button>
                      <button
                        type="button"
                        aria-pressed={!selectedFixture.enabled}
                        onClick={() => updateSelectedFixture({ enabled: false })}
                      >
                        Off
                      </button>
                    </div>
                  )}

                  {selectedFixture.kind === 'ac' && (
                    <>
                      <div className="seg">
                        {(['cool', 'heat', 'dry', 'fan'] as AcMode[]).map((mode) => (
                          <button
                            key={mode}
                            type="button"
                            aria-pressed={selectedFixture.acMode === mode}
                            onClick={() => updateSelectedFixture({ acMode: mode })}
                          >
                            {mode[0].toUpperCase() + mode.slice(1)}
                          </button>
                        ))}
                      </div>
                      <label className="ctrl-row">
                        <span>Target Temp ({formatTempShort(selectedFixture.targetTemp, units)})</span>
                        <input
                          type="range"
                          min={16}
                          max={30}
                          step={0.5}
                          value={selectedFixture.targetTemp}
                          onChange={(e) =>
                            updateSelectedFixture({ targetTemp: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                      <label className="ctrl-row">
                        <span>Jet Speed ({formatSpeed(selectedFixture.power, units, 1)})</span>
                        <input
                          type="range"
                          min={0.8}
                          max={5.5}
                          step={0.2}
                          value={selectedFixture.power}
                          onChange={(e) =>
                            updateSelectedFixture({ power: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                      <label className="check-row">
                        <input
                          type="checkbox"
                          checked={selectedFixture.autoSwing}
                          onChange={(e) =>
                            updateSelectedFixture({ autoSwing: e.target.checked })
                          }
                        />
                        <span>Auto-swing louvers</span>
                      </label>
                    </>
                  )}

                  {selectedFixture.kind === 'heater' && (
                    <>
                      <label className="ctrl-row">
                        <span>Radiator Temp ({formatTempShort(selectedFixture.targetTemp, units)})</span>
                        <input
                          type="range"
                          min={30}
                          max={120}
                          step={1}
                          value={selectedFixture.targetTemp}
                          onChange={(e) =>
                            updateSelectedFixture({ targetTemp: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                      <label className="ctrl-row">
                        <span>Heat Output ({selectedFixture.power.toFixed(1)}×)</span>
                        <input
                          type="range"
                          min={0.4}
                          max={2.6}
                          step={0.1}
                          value={selectedFixture.power}
                          onChange={(e) =>
                            updateSelectedFixture({ power: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                    </>
                  )}

                  {selectedFixture.kind === 'floorHeat' && (
                    <>
                      <label className="ctrl-row">
                        <span>Surface Temp ({formatTempShort(selectedFixture.targetTemp, units)})</span>
                        <input
                          type="range"
                          min={22}
                          max={50}
                          step={0.5}
                          value={selectedFixture.targetTemp}
                          onChange={(e) =>
                            updateSelectedFixture({ targetTemp: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                      <div className="row-btns">
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => updateSelectedFixture({ angle: 0 })}
                        >
                          Floor (0°)
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => updateSelectedFixture({ angle: Math.PI * 0.5 })}
                        >
                          Wall (90°)
                        </button>
                      </div>
                      <label className="ctrl-row">
                        <span>Zone Width ({Math.round(selectedFixture.width * 100)}%)</span>
                        <input
                          type="range"
                          min={0.08}
                          max={0.65}
                          step={0.02}
                          value={selectedFixture.width}
                          onChange={(e) =>
                            updateSelectedFixture({ width: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                      <label className="ctrl-row">
                        <span>Zone Height ({Math.round(selectedFixture.height * 100)}%)</span>
                        <input
                          type="range"
                          min={0.06}
                          max={0.7}
                          step={0.02}
                          value={selectedFixture.height}
                          onChange={(e) =>
                            updateSelectedFixture({ height: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                    </>
                  )}

                  {(selectedFixture.kind === 'humidifier' ||
                    selectedFixture.kind === 'exhaustFan') && (
                    <>
                      <label className="ctrl-row">
                        <span>
                          {selectedFixture.kind === 'humidifier' ? 'Steam Rate' : 'Fan Flow'} (
                          {selectedFixture.power.toFixed(1)})
                        </span>
                        <input
                          type="range"
                          min={0.5}
                          max={6.5}
                          step={0.1}
                          value={selectedFixture.power}
                          onChange={(e) =>
                            updateSelectedFixture({ power: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                      {selectedFixture.kind === 'humidifier' && (
                        <label className="ctrl-row">
                          <span>Vapor Temp ({formatTempShort(selectedFixture.targetTemp, units)})</span>
                          <input
                            type="range"
                            min={14}
                            max={48}
                            step={1}
                            value={selectedFixture.targetTemp}
                            onChange={(e) =>
                              updateSelectedFixture({ targetTemp: parseFloat(e.target.value) })
                            }
                          />
                        </label>
                      )}
                      <label className="ctrl-row">
                        <span>Aim Direction</span>
                        <input
                          type="range"
                          min={-Math.PI}
                          max={Math.PI}
                          step={0.1}
                          value={selectedFixture.angle}
                          onChange={(e) =>
                            updateSelectedFixture({ angle: parseFloat(e.target.value) })
                          }
                        />
                      </label>
                    </>
                  )}
                </div>
              )}
            </section>
            )}

            {/* Outdoor Weather / Tunnel Airflow */}
            <section className="panel-sec">
              <div className="sec-head">
                <h2>{windTunnel ? 'Tunnel Airflow' : 'Outdoor Weather'}</h2>
              </div>

              {windTunnel ? (
                <div className="weather-chips">
                  {[
                    { label: 'City 6 m/s', speed: 6 },
                    { label: 'Cruise 12 m/s', speed: 12 },
                    { label: 'Max 15 m/s', speed: 15 },
                  ].map((tp) => (
                    <button
                      key={tp.label}
                      type="button"
                      className={`btn sm ${Math.abs(env.windSpeed - tp.speed) < 0.3 ? 'active-chip' : ''}`}
                      onClick={() =>
                        setEnv((prev) => ({
                          ...prev,
                          windSpeed: tp.speed,
                          windAngle: 0,
                        }))
                      }
                    >
                      {tp.label}
                    </button>
                  ))}
                </div>
              ) : (
                <>
                  <div className="weather-chips">
                    {WEATHER_PRESETS.map((wp) => (
                      <button
                        key={wp.id}
                        type="button"
                        className="btn sm"
                        onClick={() =>
                          setEnv((prev) => ({
                            ...prev,
                            outdoorTemp: wp.outdoorTemp,
                            outdoorRh: wp.outdoorRh,
                            windSpeed: wp.windSpeed,
                            windAngle: wp.windAngle,
                          }))
                        }
                      >
                        {wp.name}
                      </button>
                    ))}
                  </div>

                  <WindCompass
                    angle={env.windAngle}
                    speed={env.windSpeed}
                    units={units}
                    onChangeAngle={(windAngle) => setEnv((prev) => ({ ...prev, windAngle }))}
                  />
                </>
              )}

              <div className="ctrl-stack">
                <label className="ctrl-row">
                  <span>
                    {windTunnel ? 'Tunnel Airspeed' : 'Wind Speed'} ({formatSpeed(env.windSpeed, units, 1)})
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={15}
                    step={0.2}
                    value={env.windSpeed}
                    onChange={(e) =>
                      setEnv((prev) => ({ ...prev, windSpeed: parseFloat(e.target.value) }))
                    }
                  />
                </label>

                {!windTunnel && (
                  <>
                    <label className="ctrl-row">
                      <span>Outdoor Temp ({formatTempShort(env.outdoorTemp, units)})</span>
                      <input
                        type="range"
                        min={-12}
                        max={44}
                        step={1}
                        value={env.outdoorTemp}
                        onChange={(e) =>
                          setEnv((prev) => ({ ...prev, outdoorTemp: parseFloat(e.target.value) }))
                        }
                      />
                    </label>

                    <label className="ctrl-row">
                      <span>Outdoor Humidity ({Math.round(env.outdoorRh)}%)</span>
                      <input
                        type="range"
                        min={15}
                        max={98}
                        step={1}
                        value={env.outdoorRh}
                        onChange={(e) =>
                          setEnv((prev) => ({ ...prev, outdoorRh: parseFloat(e.target.value) }))
                        }
                      />
                    </label>
                  </>
                )}
              </div>
            </section>

            {/* Live Room / Tunnel Probes & Sparklines */}
            <section className="panel-sec">
              <div className="sec-head">
                <h2>{windTunnel ? 'Tunnel Probes' : 'Room Probes'}</h2>
                <button type="button" className="btn sm" onClick={() => setTool('probe')}>
                  + Pin
                </button>
              </div>
              <ProbeSparklines
                probes={probes}
                samples={probeSamples}
                units={units}
                windTunnel={windTunnel}
                maxSpeedRef={Math.max(5, env.windSpeed * 1.45)}
                onRemove={(id) => setProbes((prev) => prev.filter((p) => p.id !== id))}
              />
            </section>

            {/* Physics & Display Tuning */}
            <section className="panel-sec">
              <details>
                <summary>Physics & Display</summary>
                <div className="ctrl-stack adv-stack">
                  <label className="ctrl-row">
                    <span>Air Ribbons ({Math.round(particleOpacity * 100)}%)</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={particleOpacity}
                      onChange={(e) => setParticleOpacity(parseFloat(e.target.value))}
                    />
                  </label>
                  <label className="ctrl-row">
                    <span>Ribbon Trails ({Math.round(trailDecay * 100)}%)</span>
                    <input
                      type="range"
                      min={0.78}
                      max={0.96}
                      step={0.01}
                      value={trailDecay}
                      onChange={(e) => setTrailDecay(parseFloat(e.target.value))}
                    />
                  </label>
                  <label className="ctrl-row">
                    <span>Contours ({Math.round(contourStrength * 100)}%)</span>
                    <input
                      type="range"
                      min={0}
                      max={1.4}
                      step={0.1}
                      value={contourStrength}
                      onChange={(e) => setContourStrength(parseFloat(e.target.value))}
                    />
                  </label>
                  <label className="ctrl-row">
                    <span>Air Swirl ({env.vorticity.toFixed(1)})</span>
                    <input
                      type="range"
                      min={0}
                      max={3.5}
                      step={0.15}
                      value={env.vorticity}
                      onChange={(e) =>
                        setEnv((prev) => ({ ...prev, vorticity: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="ctrl-row">
                    <span>Wall Insulation ({Math.round(env.insulation * 100)}%)</span>
                    <input
                      type="range"
                      min={0.1}
                      max={0.96}
                      step={0.04}
                      value={env.insulation}
                      onChange={(e) =>
                        setEnv((prev) => ({ ...prev, insulation: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="check-row">
                    <input
                      type="checkbox"
                      checked={env.gravityMode}
                      onChange={(e) =>
                        setEnv((prev) => ({ ...prev, gravityMode: e.target.checked }))
                      }
                    />
                    <span>Gravity buoyancy (hot air rises)</span>
                  </label>
                  <label className="check-row">
                    <input
                      type="checkbox"
                      checked={showLabels}
                      onChange={(e) => setShowLabels(e.target.checked)}
                    />
                    <span>Room labels</span>
                  </label>
                  {(backdropUrl || hasImportedPlan) && (
                    <>
                      <div className="ctrl-row">
                        <span>Walls</span>
                        <div className="seg" role="group" aria-label="Wall visibility">
                          {(['solid', 'ghost', 'hidden'] as const).map((mode) => (
                            <button
                              key={mode}
                              type="button"
                              aria-pressed={wallVisibility === mode}
                              onClick={() => setWallVisibility(mode)}
                            >
                              {mode === 'solid' ? 'Solid' : mode === 'ghost' ? 'Ghost' : 'Hidden'}
                            </button>
                          ))}
                        </div>
                      </div>
                      {backdropUrl && (
                        <label className="ctrl-row">
                          <span>Color Overlay ({Math.round(fieldOpacity * 100)}%)</span>
                          <input
                            type="range"
                            min={0.06}
                            max={0.5}
                            step={0.02}
                            value={fieldOpacity}
                            onChange={(e) => setFieldOpacity(parseFloat(e.target.value))}
                          />
                        </label>
                      )}
                    </>
                  )}

                  <div className="row-btns">
                    <button type="button" className="btn sm" onClick={handleExportJson}>
                      Save JSON
                    </button>
                    <button
                      type="button"
                      className="btn sm"
                      onClick={() => jsonInputRef.current?.click()}
                    >
                      Load JSON
                    </button>
                    <input
                      ref={jsonInputRef}
                      type="file"
                      accept="application/json"
                      hidden
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) handleImportJsonFile(f);
                        e.target.value = '';
                      }}
                    />
                  </div>
                  {backendLabel === 'Canvas 2D' && (
                    <div className="hint" style={{ marginTop: 4 }}>
                      Compatibility renderer — WebGPU unavailable
                    </div>
                  )}
                </div>
              </details>
            </section>
          </aside>
        )}
      </div>

      {/* Floorplan Image Importer Modal */}
      <ImportPlanModal
        open={importOpen}
        hasImage={hasImportedPlan}
        fileName={importFileName}
        detectedThreshold={importDetectedThresh}
        config={importConfig}
        onClose={() => setImportOpen(false)}
        onSelectFile={handleImportFile}
        onLoadSampleBlueprint={handleLoadSampleBlueprint}
        onUpdateConfig={handleUpdateImportConfig}
        onClearPlanImage={() => {
          importedImageRef.current = null;
          setHasImportedPlan(false);
          setImportFileName('');
        }}
      />

      {/* Keyboard Shortcuts Modal */}
      {showShortcuts && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Keyboard shortcuts"
          onClick={() => setShowShortcuts(false)}
        >
          <div className="modal-card sm-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h2>Shortcuts</h2>
              <button type="button" className="btn" onClick={() => setShowShortcuts(false)}>
                Close
              </button>
            </div>
            <dl className="shortcut-list">
              <dt>1 – 5</dt>
              <dd>Switch Flow / Thermal IR / Airflow / Humidity / Comfort</dd>
              <dt>Space</dt>
              <dd>Play / Pause simulation</dd>
              <dt>C</dt>
              <dd>Toggle Cinema / Broadcast mode</dd>
              <dt>L</dt>
              <dd>Switch Studio Light / Wind Tunnel look</dd>
              <dt>D / W</dt>
              <dd>Open or close all doors / all windows</dd>
              <dt>R</dt>
              <dd>Reset air fields</dd>
              <dt>Click door / window</dt>
              <dd>Snap Open / Ajar / Closed</dd>
              <dt>Double-click HVAC</dt>
              <dd>Toggle AC / Heater / Floor Heat power</dd>
            </dl>
          </div>
        </div>
      )}
    </div>
  );
}
