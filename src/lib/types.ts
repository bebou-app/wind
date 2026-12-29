export type DomainAspect = '16:10' | '9:16';

export type FixtureKind =
  | 'window'
  | 'door'
  | 'ac'
  | 'heater'
  | 'floorHeat'
  | 'humidifier'
  | 'exhaustFan';

export const FIXTURE_KIND_CODE: Record<FixtureKind, number> = {
  window: 0,
  door: 1,
  ac: 2,
  heater: 3,
  floorHeat: 4,
  humidifier: 5,
  exhaustFan: 6,
};

export type AcMode = 'cool' | 'heat' | 'dry' | 'fan';

export const AC_MODE_CODE: Record<AcMode, number> = {
  cool: 0,
  heat: 1,
  dry: 2,
  fan: 3,
};

export interface WallSegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  thickness?: number;
}

export interface Fixture {
  id: number;
  kind: FixtureKind;
  label: string;
  /** Center normalized [0..1] */
  x: number;
  y: number;
  /** Width/length normalized to grid width [0..1] */
  width: number;
  /** Height normalized to grid height [0..1] (used by floorHeat) */
  height: number;
  /** Radians: tangent angle for window/door; jet direction for AC/heater/humidifier/exhaust; OBB angle for floorHeat */
  angle: number;
  enabled: boolean;
  /** [0..1]: 0 = closed, 0.4 = cracked/ajar, 1 = wide open */
  openRatio: number;
  /** Target temperature (°C) */
  targetTemp: number;
  /** Output power / jet speed (m/s for AC/fan, relative power for heater/floor/steam) */
  power: number;
  acMode: AcMode;
  autoSwing: boolean;
}

export interface SensorProbe {
  id: number;
  label: string;
  x: number;
  y: number;
  historyTemp: number[];
  historyRh: number[];
  historySpeed: number[];
}

export interface EnvSettings {
  domainWidthM: number;
  outdoorTemp: number;
  outdoorRh: number;
  windSpeed: number;
  /** Direction wind blows TOWARD in radians (0 = East, PI/2 = South) */
  windAngle: number;
  vorticity: number;
  insulation: number;
  gravityMode: boolean;
  thermalSpeed: number;
  indoorInitTemp: number;
  indoorInitRh: number;
}

export type ViewMode = 'composite' | 'thermal' | 'airflow' | 'humidity' | 'comfort';

export type WipeViewMode = ViewMode | 'raw';

export const VIEW_MODE_CODE: Record<ViewMode, number> = {
  composite: 0,
  thermal: 1,
  airflow: 2,
  humidity: 3,
  comfort: 4,
};

export const WIPE_VIEW_CODE: Record<WipeViewMode, number> = {
  composite: 0,
  thermal: 1,
  airflow: 2,
  humidity: 3,
  comfort: 4,
  raw: 5,
};

export type VisualTheme = 'light' | 'tunnel';

export const VISUAL_THEME_CODE: Record<VisualTheme, number> = {
  light: 0,
  tunnel: 1,
};

export type UnitSystem = 'metric' | 'imperial';

export type WipeMode = 'off' | 'curtain' | 'loupe' | 'radial';

export interface WipeState {
  mode: WipeMode;
  targetView: WipeViewMode;
  /** 0 = pure primary view, 1 = full target view */
  progress: number;
  /** Curtain angle in radians (0 = left-to-right vertical bar) */
  angle: number;
  /** Center X [0..1] for loupe or radial iris */
  x: number;
  /** Center Y [0..1] for loupe or radial iris */
  y: number;
  /** Normalized radius for loupe mode [0.05..0.55] */
  radius: number;
}

export interface SmokeRakeOptions {
  enabled: boolean;
  /** 'upwind' = domain upwind edge, 'indoor' = line/point emitter at (x, y) */
  mode?: 'upwind' | 'indoor';
  bands?: number;
  x?: number;
  y?: number;
  length?: number;
  angle?: number;
  intensity?: number;
  /** Wall-clock pulse period in seconds (e.g. (60 / bpm) * 4 for 1-bar pulse); 0 = steady */
  pulsePeriodSec?: number;
  /** Phase offset in seconds for exact BPM downbeat alignment */
  pulsePhaseOffsetSec?: number;
  /** Optional dye temperature tint offset (°C) */
  tempDelta?: number;
}

export interface FocusSpotConfig {
  /** Center X [0..1] */
  x: number;
  /** Center Y [0..1] */
  y: number;
  /** Normalized soft spotlight radius [0.08..0.6] */
  radius: number;
  /** Dim strength outside spotlight [0..0.65] */
  strength: number;
}

export interface CameraState {
  /** Native GPU zoom factor [1..3] */
  zoom: number;
  /** Normalized pan center X [0..1] (0.5 = centered) */
  panX: number;
  /** Normalized pan center Y [0..1] (0.5 = centered) */
  panY: number;
}

export type RibbonStyle = 'auto' | 'ink' | 'silk';

export type ShaderPresetId = 'baseline' | 'aero_rake' | 'mold_bloom' | 'schlieren' | 'xray_wipe';

export interface ShaderFxConfig {
  /** Backlit volumetric smoke intensity [0..1.5], default 1.0 */
  smokePlume: number;
  /** Localized Schlieren optical shimmer [0..1.5], default 0.35 (full mirage at 1.0) */
  schlieren: number;
  /** Pressure cushion / suction rim intensity [0..1.5], default 0.55 in airflow */
  pressureRim: number;
  /** Wall-damped free-eddy vorticity glow [0..1.5], default 0.55 in airflow */
  vortexGlow: number;
  /** Surface condensation / frost / mold bloom [0..1.5], default 1.0 in humidity */
  condensation: number;
  /** Indoor stagnant dead-air pocket haze [0..1.5], default 0.7 in comfort/humidity */
  deadZone: number;
  /** Backdrop stage dim [0..0.55] for "Watch the air" spotlight beats */
  backdropDim: number;
  /** Ribbon rendering style: 'auto' uses ink-cased comets in backdrop/light, silk in tunnel */
  ribbonStyle: RibbonStyle;
  /** Keep exterior sky/snow spotless on indoor scenes (undefined = auto on when windSpeed < 0.8 in backdropMode) */
  maskExterior?: boolean;
  /** Ambient particle multiplier [0..1] (lowered in aero_rake so spaced F1 smoke filaments & pressure cushions pop) */
  ambientParticles?: number;
  /** Optional smoke rake emitter config */
  smokeRake: SmokeRakeOptions;
}

export interface CueLogEntry {
  /** Wall-clock seconds since resetCueLog() */
  tSec: number;
  /** Simulation time in seconds */
  simTime: number;
  event: string;
  detail?: Record<string, unknown>;
}

export type WallVisibility = 'solid' | 'ghost' | 'hidden';

export const WALL_VISIBILITY_ALPHA: Record<WallVisibility, number> = {
  solid: 1.0,
  ghost: 0.18,
  hidden: 0.0,
};

export type ToolId =
  | 'interact'
  | 'wand'
  | 'wall'
  | 'eraseWall'
  | 'window'
  | 'door'
  | 'ac'
  | 'heater'
  | 'floorHeat'
  | 'humidifier'
  | 'exhaustFan'
  | 'probe';

export interface SimStats {
  avgTemp: number;
  minTemp: number;
  maxTemp: number;
  avgRh: number;
  maxRh: number;
  avgSpeed: number;
  maxSpeed: number;
  comfortPct: number;
  condensationPct: number;
  simTime: number;
  indoorCells: number;
  avgDewPoint: number;
  moldRiskPct: number;
  stagnantPct: number;
  smokeAvg: number;
  wakeDragProxy: number;
  /** Total integrated pressure drag coefficient (cdFront + cdRear) */
  cd: number;
  /** Windward front stagnation contribution to Cd */
  cdFront: number;
  /** Leeward rear wake suction contribution to Cd */
  cdRear: number;
  /** Vertical lift/downforce coefficient (+ upward lift, - downforce) */
  cl: number;
  /** Net streamwise drag force per unit span (N/m) */
  forceX: number;
  /** Net vertical force per unit span (N/m; + lift, - downforce) */
  forceY: number;
  /** Measured minimum open vertical air-gap channel height in grid cells */
  minAirGapCells: number;
  /** Effective tangential rolling-road ground speed (m/s; 0 when stationary) */
  movingGroundSpeed: number;
}

export interface PointSample {
  u: number;
  v: number;
  speed: number;
  temp: number;
  rh: number;
  dewPoint: number;
  comfort: number;
  isIndoor: boolean;
  isSolid: boolean;
  dewRisk: number;
}

export interface RoomLabel {
  name: string;
  x: number;
  y: number;
}

export type DecorKind = 'closedDoorElevation' | 'table' | 'person' | 'carSeats';

export interface SceneDecor {
  kind: DecorKind;
  /** Normalized anchor X [0..1] (center for all kinds) */
  x: number;
  /** Normalized anchor Y [0..1] (floor base for standing/elevation items; cabin center for carSeats) */
  y: number;
  /** Optional normalized width [0..1] relative to canvas width */
  width?: number;
  /** Optional normalized height [0..1] relative to canvas height */
  height?: number;
  /** Optional architectural pose/style variant */
  variant?: 'seated' | 'standing' | 'desk';
  /** Optional horizontal mirror */
  flip?: boolean;
}

export interface WheelAnchor {
  /** Normalized wheel center X [0..1] */
  cx: number;
  /** Normalized wheel center Y [0..1] */
  cy: number;
  /** Normalized wheel radius relative to canvas height [0..1] */
  r: number;
}

export interface ForceAnchor {
  /** Normalized aerodynamic force arrow anchor X [0..1] */
  x: number;
  /** Normalized aerodynamic force arrow anchor Y [0..1] */
  y: number;
}

export interface PresetScene {
  id: string;
  name: string;
  subtitle: string;
  category?: 'home' | 'physics';
  aspect?: DomainAspect;
  solidGroundY?: number;
  solidCeilingY?: number;
  windTunnel?: boolean;
  rollingRoad?: boolean;
  preserveAirGapCells?: number;
  wheels?: WheelAnchor[];
  forceAnchor?: ForceAnchor;
  env: EnvSettings;
  defaultView: ViewMode;
  walls: WallSegment[];
  fixtures: Fixture[];
  probes: Array<{ id: number; label: string; x: number; y: number }>;
  rooms: RoomLabel[];
  decor?: SceneDecor[];
  backdropUrl?: string;
  defaultWallVisibility?: WallVisibility;
}

export interface FloorplanImportConfig {
  threshold: number; // 0 = auto Otsu
  invert: boolean;
  cleanLevel: number;
  thicken: number;
  margin: number;
  overlayOpacity: number;
}

export interface WeatherPreset {
  id: string;
  name: string;
  outdoorTemp: number;
  outdoorRh: number;
  windSpeed: number;
  windAngle: number;
}

export interface SerializedScene {
  version: 1;
  name: string;
  aspect?: DomainAspect;
  solidGroundY?: number;
  solidCeilingY?: number;
  windTunnel?: boolean;
  rollingRoad?: boolean;
  preserveAirGapCells?: number;
  wheels?: WheelAnchor[];
  forceAnchor?: ForceAnchor;
  env: EnvSettings;
  walls: WallSegment[];
  fixtures: Fixture[];
  probes: Array<{ id: number; label: string; x: number; y: number }>;
  rooms: RoomLabel[];
  decor?: SceneDecor[];
  backdropUrl?: string;
  defaultWallVisibility?: WallVisibility;
}
