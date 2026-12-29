import { describe, expect, it } from 'vitest';
import {
  computeWheelAngle,
  countEnclosedSolidHoles,
  formatAeroCoeff,
  liftDirectionLabel,
  measurePresetVerticalGapCells,
  parseSerializedScene,
  serializeScene,
} from './helpers';
import { PRESET_SCENES } from './presets';
import { parseStatsBuffer } from './wasm';

describe('Wind tunnel aero telemetry, presets & rolling-road invariants', () => {
  it('parses full 24-float stats_buf cleanly and sanitizes legacy/non-finite entries', () => {
    const buf = new Float32Array(24);
    buf[0] = 20.5;
    buf[6] = 14.2;
    buf[15] = 0.42;
    buf[16] = 0.64; // cd
    buf[17] = 0.39; // cd_front
    buf[18] = 0.25; // cd_rear
    buf[19] = -0.31; // cl (downforce)
    buf[20] = 48.5; // force_x
    buf[21] = -23.4; // force_y
    buf[22] = 5; // min_air_gap_cells
    buf[23] = 12.0; // moving_ground_speed

    const stats = parseStatsBuffer(buf);
    expect(stats.avgTemp).toBeCloseTo(20.5, 4);
    expect(stats.wakeDragProxy).toBeCloseTo(0.42, 4);
    expect(stats.cd).toBeCloseTo(0.64, 4);
    expect(stats.cdFront).toBeCloseTo(0.39, 4);
    expect(stats.cdRear).toBeCloseTo(0.25, 4);
    expect(stats.cl).toBeCloseTo(-0.31, 4);
    expect(stats.forceX).toBeCloseTo(48.5, 4);
    expect(stats.forceY).toBeCloseTo(-23.4, 4);
    expect(stats.minAirGapCells).toBe(5);
    expect(stats.movingGroundSpeed).toBeCloseTo(12.0, 4);

    // Legacy 16-float buffer defaults new aero fields to 0
    const legacy = new Float32Array(16);
    legacy[0] = 22;
    const legacyStats = parseStatsBuffer(legacy);
    expect(legacyStats.cd).toBe(0);
    expect(legacyStats.cl).toBe(0);
    expect(legacyStats.movingGroundSpeed).toBe(0);

    // NaN / Infinity values are sanitized to 0
    const bad = new Float32Array(24);
    bad[16] = Number.NaN;
    bad[19] = Number.POSITIVE_INFINITY;
    bad[23] = Number.NEGATIVE_INFINITY;
    const safeStats = parseStatsBuffer(bad);
    expect(safeStats.cd).toBe(0);
    expect(safeStats.cl).toBe(0);
    expect(safeStats.movingGroundSpeed).toBe(0);
  });

  it('formats Cd/Cl coefficients and lift/downforce direction labels cleanly', () => {
    expect(formatAeroCoeff(0.624)).toBe('0.62');
    expect(formatAeroCoeff(0.184, true)).toBe('+0.18');
    expect(formatAeroCoeff(-0.246, true)).toBe('-0.25');
    expect(formatAeroCoeff(-0.0001, true)).toBe('0.00');
    expect(formatAeroCoeff(Number.NaN, true)).toBe('0.00');

    expect(liftDirectionLabel(0.18)).toBe('Lift');
    expect(liftDirectionLabel(-0.22)).toBe('Downforce');
    expect(liftDirectionLabel(0.01)).toBe('Neutral');
    expect(liftDirectionLabel(-0.02)).toBe('Neutral');
    expect(liftDirectionLabel(Number.NaN)).toBe('Neutral');
  });

  it('rotates wheels only when rolling-road is active and motion is enabled', () => {
    // Stationary ground -> 0 rad
    expect(computeWheelAngle(2.5, 0, 12, 0.048, 1.6, false)).toBe(0);
    // Reduced motion -> 0 rad even with nonzero ground speed
    expect(computeWheelAngle(2.5, 12, 12, 0.048, 1.6, true)).toBe(0);

    // Positive ground speed (wind left-to-right, car facing left) -> counter-clockwise (-rad)
    const a1 = computeWheelAngle(0.05, 12, 12, 0.048, 1.6, false);
    const a2 = computeWheelAngle(0.1, 12, 12, 0.048, 1.6, false);
    expect(a1).toBeLessThan(0);
    expect(a2).toBeLessThan(a1);

    // Reversed flow -> clockwise (+rad)
    const rev = computeWheelAngle(0.05, -12, 12, 0.048, 1.6, false);
    expect(rev).toBeGreaterThan(0);
  });

  it('preserves a >= 4-cell open crossbar air-gap on roof-box presets at both web and studio grids', () => {
    for (const id of ['roof-box-fwd', 'roof-box-bwd'] as const) {
      const preset = PRESET_SCENES.find((p) => p.id === id);
      expect(preset).toBeDefined();
      expect(preset!.windTunnel).toBe(true);
      expect(preset!.rollingRoad).toBe(true);
      expect(preset!.preserveAirGapCells).toBeGreaterThanOrEqual(3);
      expect(preset!.solidGroundY).toBeCloseTo(0.8, 3);
      expect(preset!.wheels?.length).toBe(2);
      // Wheels rest cleanly on the rolling-road plane
      for (const wh of preset!.wheels!) {
        expect(wh.cy + wh.r).toBeCloseTo(preset!.solidGroundY!, 2);
      }
      // Force arrow anchor stays well above roof box so gap & vehicle stay unobstructed
      expect(preset!.forceAnchor).toBeDefined();
      expect(preset!.forceAnchor!.y).toBeLessThan(0.35);

      // Standard web grid (240x150): crossbar air-gap between box bottom (0.478) and car roof (0.545)
      const webGap = measurePresetVerticalGapCells(preset!.walls, 240, 150, 0.44, 0.61, 0.43, 0.6);
      expect(webGap.stackedColumns).toBeGreaterThan(25);
      expect(webGap.bridgedColumns).toBe(0);
      expect(webGap.minGapCells).toBeGreaterThanOrEqual(4);

      // High-res studio grid (288x512): crossbar channel between box base (0.478) and roof (0.545) stays wide open
      const studioGap = measurePresetVerticalGapCells(
        preset!.walls,
        288,
        512,
        0.44,
        0.61,
        0.476,
        0.552
      );
      expect(studioGap.bridgedColumns).toBe(0);
      expect(studioGap.minGapCells).toBeGreaterThanOrEqual(24);
    }
  });

  it('seals all wind-tunnel vehicle and airfoil silhouettes with zero enclosed interior cavities', () => {
    for (const id of ['roof-box-fwd', 'roof-box-bwd', 'rear-wing-downforce'] as const) {
      const preset = PRESET_SCENES.find((p) => p.id === id);
      expect(preset).toBeDefined();
      expect(countEnclosedSolidHoles(preset!.walls, 240, 150)).toBe(0);
    }
  });

  it('keeps wind-tunnel preset names compact and round-trips aero metadata in JSON', () => {
    const wtPresets = PRESET_SCENES.filter((p) => p.windTunnel);
    expect(wtPresets.length).toBeGreaterThanOrEqual(3);
    for (const p of wtPresets) {
      expect(p.name.length).toBeLessThanOrEqual(22);
      expect(p.solidGroundY).toBeDefined();
      expect(p.solidGroundY!).toBeLessThan(1.0);
    }

    const fwd = PRESET_SCENES.find((p) => p.id === 'roof-box-fwd')!;
    const json = serializeScene(
      fwd.name,
      fwd.env,
      fwd.walls,
      fwd.fixtures,
      fwd.probes.map((p) => ({ ...p, historyTemp: [], historyRh: [], historySpeed: [] })),
      fwd.rooms,
      fwd.decor,
      {
        solidGroundY: fwd.solidGroundY,
        windTunnel: fwd.windTunnel,
        rollingRoad: fwd.rollingRoad,
        preserveAirGapCells: fwd.preserveAirGapCells,
        wheels: fwd.wheels,
        forceAnchor: fwd.forceAnchor,
      }
    );
    const parsed = parseSerializedScene(json);
    expect(parsed).not.toBeNull();
    expect(parsed!.windTunnel).toBe(true);
    expect(parsed!.rollingRoad).toBe(true);
    expect(parsed!.solidGroundY).toBeCloseTo(0.8, 3);
    expect(parsed!.preserveAirGapCells).toBe(4);
    expect(parsed!.wheels?.length).toBe(2);
    expect(parsed!.forceAnchor).toEqual(fwd.forceAnchor);
  });
});
