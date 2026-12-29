import { describe, expect, it } from 'vitest';
import {
  DEFAULT_SHADER_FX,
  SHADER_PRESETS,
  createFixture,
  cycleOpenRatio,
  formatSpeed,
  formatTemp,
  formatTempShort,
  hitTestCanvas,
  parseSerializedScene,
  serializeScene,
  snapWallEnd,
  windCompassCardinal,
} from './helpers';
import { PRESET_SCENES } from './presets';
import { WALL_VISIBILITY_ALPHA } from './types';
import { packFixtures } from './wasm';

describe('Wind helpers and presets', () => {
  it('provides 5 home presets and 10 viral physics & landmark presets with valid geometry', () => {
    expect(PRESET_SCENES.length).toBeGreaterThanOrEqual(15);
    const ids = new Set(PRESET_SCENES.map((s) => s.id));
    expect(ids.size).toBe(PRESET_SCENES.length);

    for (const expectedId of [
      'haussmann',
      'winter-home',
      'steam-suite',
      'loft',
      'passive-section',
      'notre-dame',
      'castle-hearth',
      'castle-hypocaust',
      'car-city',
      'car-highway',
      'fan-bernoulli',
      'radiator-window',
      'badgir-tower',
      'badgir-tower-9x16',
      'ceiling-fan-9x16',
      'freezer-duel-9x16',
      'air-curtain-9x16',
      'pantheon-oculus',
      'roof-box-fwd',
      'roof-box-bwd',
      'rear-wing-downforce',
    ]) {
      expect(ids.has(expectedId)).toBe(true);
    }

    const physicsScenes = PRESET_SCENES.filter((s) => s.category === 'physics');
    expect(physicsScenes.length).toBeGreaterThanOrEqual(15);

    for (const scene of PRESET_SCENES) {
      expect(scene.walls.length).toBeGreaterThanOrEqual(4);
      if (!scene.windTunnel) {
        expect(scene.fixtures.length).toBeGreaterThanOrEqual(3);
      }
      expect(scene.probes.length).toBeGreaterThanOrEqual(2);
      expect(scene.env.domainWidthM).toBeGreaterThan(5);
      expect(scene.env.windSpeed).toBeGreaterThanOrEqual(0);
      expect(scene.env.windSpeed).toBeLessThanOrEqual(15);
    }
  });

  it('packs fixtures into 12-float strides matching Rust WASM layout', () => {
    const f1 = createFixture('ac', 7, 0.3, 0.4);
    const f2 = createFixture('floorHeat', 8, 0.5, 0.6);
    const packed = packFixtures([f1, f2]);
    expect(packed.length).toBe(24);
    expect(packed[0]).toBe(7);
    expect(packed[1]).toBe(2); // AC code
    expect(packed[11]).toBe(16); // cool(0) + autoSwing(16)
    expect(packed[12]).toBe(8);
    expect(packed[13]).toBe(4); // floorHeat code
  });

  it('cycles window/door opening states cleanly', () => {
    expect(cycleOpenRatio(0)).toBe(1.0);
    expect(cycleOpenRatio(1.0)).toBe(0.45);
    expect(cycleOpenRatio(0.45)).toBe(0.0);
  });

  it('hit-tests fixtures, handles, and probes accurately', () => {
    const ac = createFixture('ac', 1, 0.5, 0.5);
    ac.angle = 0;
    const fh = createFixture('floorHeat', 2, 0.5, 0.5);
    const probes = [
      { id: 9, label: 'P1', x: 0.2, y: 0.2, historyTemp: [], historyRh: [], historySpeed: [] },
    ];

    // Rotate handle of selected AC sits +32px along angle=0
    expect(hitTestCanvas(532, 300, 1000, 600, [ac, fh], probes, 1)).toEqual({
      type: 'fixture',
      id: 1,
      handle: 'rotate',
    });

    // Body hit prefers AC on top of floorHeat
    expect(hitTestCanvas(500, 300, 1000, 600, [ac, fh], probes, null)).toEqual({
      type: 'fixture',
      id: 1,
      handle: 'body',
    });

    // Probe hit
    expect(hitTestCanvas(200, 120, 1000, 600, [ac, fh], probes, null)).toEqual({
      type: 'probe',
      id: 9,
    });

    // Rotated vertical FloorHeat OBB hit-testing (90 deg rotation swaps width/height axes)
    const wallHeat = createFixture('floorHeat', 3, 0.5, 0.5);
    wallHeat.width = 0.3; // 300px tall once rotated 90 deg
    wallHeat.height = 0.05; // 30px wide once rotated 90 deg
    wallHeat.angle = Math.PI * 0.5;
    expect(hitTestCanvas(500, 200, 1000, 600, [wallHeat], [], null)).toEqual({
      type: 'fixture',
      id: 3,
      handle: 'body',
    });
    expect(hitTestCanvas(600, 300, 1000, 600, [wallHeat], [], null)).toBeNull();
  });

  it('snaps walls orthogonally/45deg unless freeAngle is set', () => {
    const snapped = snapWallEnd(0.2, 0.2, 0.6, 0.22, false);
    expect(Math.abs(snapped.y1 - 0.2)).toBeLessThan(0.001);
    const free = snapWallEnd(0.2, 0.2, 0.6, 0.22, true);
    expect(free.y1).toBeCloseTo(0.22, 4);
  });

  it('round-trips serialized scene JSON cleanly with and without optional decor', () => {
    const base = PRESET_SCENES[0];
    const jsonWithoutDecor = serializeScene(
      base.name,
      base.env,
      base.walls,
      base.fixtures,
      base.probes.map((p) => ({ ...p, historyTemp: [], historyRh: [], historySpeed: [] })),
      base.rooms
    );
    const restoredLegacy = parseSerializedScene(jsonWithoutDecor);
    expect(restoredLegacy).not.toBeNull();
    expect(restoredLegacy?.name).toBe(base.name);
    expect(restoredLegacy?.fixtures.length).toBe(base.fixtures.length);
    expect(restoredLegacy?.decor).toBeUndefined();

    const rad = PRESET_SCENES.find((p) => p.id === 'radiator-window')!;
    const jsonWithDecor = serializeScene(
      rad.name,
      rad.env,
      rad.walls,
      rad.fixtures,
      rad.probes.map((p) => ({ ...p, historyTemp: [], historyRh: [], historySpeed: [] })),
      rad.rooms,
      rad.decor
    );
    const restoredWithDecor = parseSerializedScene(jsonWithDecor);
    expect(restoredWithDecor?.decor?.length).toBe(rad.decor?.length);
  });

  it('configures perspective-accurate architectural anchors & probes on priority presets', () => {
    const rad = PRESET_SCENES.find((p) => p.id === 'radiator-window')!;
    expect(rad.env.gravityMode).toBe(true);
    expect(rad.env.windSpeed).toBe(0);
    const radDoor = rad.decor?.find((d) => d.kind === 'closedDoorElevation');
    expect(radDoor).toBeDefined();
    expect(radDoor!.x).toBeLessThan(0.7);
    expect(rad.decor?.some((d) => d.kind === 'person')).toBe(true);
    const radHeaters = rad.fixtures.filter((f) => f.kind === 'heater');
    expect(radHeaters.length).toBe(2);
    // Wall-mounted off floor (y ~ 0.71) facing into room (angle 0 / PI)
    for (const h of radHeaters) {
      expect(h.y).toBeLessThan(0.75);
      expect(Math.abs(Math.sin(h.angle))).toBeLessThan(0.05);
    }

    const hearth = PRESET_SCENES.find((p) => p.id === 'castle-hearth')!;
    const hypo = PRESET_SCENES.find((p) => p.id === 'castle-hypocaust')!;
    expect(hearth.env.indoorInitTemp).toBe(12);
    expect(hypo.env.indoorInitTemp).toBe(12);
    // Hypocaust hall is symmetric (x in [0.19..0.81]) with zero chimney tower walls
    // and shares the exact same open right-wall drafty window (y=0.75, width=0.11, openRatio=0.85)
    expect(hypo.walls.every((w) => w.x0 >= 0.19 && w.x1 <= 0.81)).toBe(true);
    const hypoDraftWin = hypo.fixtures.find(
      (f) => f.kind === 'window' && Math.abs(f.y - 0.75) < 0.01 && f.openRatio >= 0.8
    );
    expect(hypoDraftWin).toBeDefined();
    expect(hypoDraftWin!.width).toBeCloseTo(0.11, 2);
    expect(hypoDraftWin!.openRatio).toBeCloseTo(0.85, 2);
    for (const c of [hearth, hypo]) {
      expect(c.env.gravityMode).toBe(true);
      expect(c.decor?.some((d) => d.kind === 'table')).toBe(true);
      expect(c.decor?.some((d) => d.kind === 'person' && d.variant === 'seated')).toBe(true);
    }

    for (const [carId, expectedWind] of [
      ['car-city', 1.5],
      ['car-highway', 13.5],
    ] as const) {
      const car = PRESET_SCENES.find((p) => p.id === carId)!;
      expect(car.env.gravityMode).toBe(false);
      expect(car.env.windSpeed).toBe(expectedWind);
      expect(car.env.outdoorTemp).toBe(34);
      expect(car.env.indoorInitTemp).toBe(44);
      expect(car.decor?.some((d) => d.kind === 'carSeats')).toBe(true);
      expect(car.probes.map((p) => p.label)).toEqual(['Driver', 'Passenger', 'Rear']);
      expect(car.fixtures.filter((f) => f.kind === 'ac').length).toBeGreaterThanOrEqual(2);
    }
  });

  it('maps wind angle radians to compass cardinals', () => {
    expect(windCompassCardinal(0)).toBe('E');
    expect(windCompassCardinal(Math.PI * 0.5)).toBe('S');
    expect(windCompassCardinal(Math.PI)).toBe('W');
    expect(windCompassCardinal(-Math.PI * 0.5)).toBe('N');
  });

  it('maps wall visibility modes to expected shader alpha values and validates illustrated backdrops', () => {
    expect(WALL_VISIBILITY_ALPHA.solid).toBe(1.0);
    expect(WALL_VISIBILITY_ALPHA.ghost).toBeCloseTo(0.18, 2);
    expect(WALL_VISIBILITY_ALPHA.hidden).toBe(0.0);
    const expectedBackdrops: Record<string, string> = {
      haussmann: '/backdrops/haussmann.png',
      'steam-suite': '/backdrops/steam-suite.png',
      'passive-section': '/backdrops/passive-section.png',
      'notre-dame': '/backdrops/notre-dame.png',
      'castle-hearth': '/backdrops/castle-hearth.png',
      'castle-hypocaust': '/backdrops/castle-hypocaust.png',
      'car-city': '/backdrops/car-topdown.png',
      'car-highway': '/backdrops/car-topdown.png',
      'fan-bernoulli': '/backdrops/fan-1m.png',
      'radiator-window': '/backdrops/radiator-under.png',
      'badgir-tower': '/backdrops/badgir-tower.png',
      'badgir-tower-9x16': '/backdrops/badgir-tower-9x16.png',
      'ceiling-fan-9x16': '/backdrops/ceiling-fan-9x16.png',
      'freezer-duel-9x16': '/backdrops/freezer-duel-9x16.png',
      'air-curtain-9x16': '/backdrops/air-curtain-9x16.png',
      'pantheon-oculus': '/backdrops/pantheon-oculus.png',
    };
    for (const scene of PRESET_SCENES) {
      const expected = expectedBackdrops[scene.id];
      if (expected) {
        expect(scene.backdropUrl).toBe(expected);
        expect(scene.defaultWallVisibility).toBe('hidden');
      } else {
        expect(scene.backdropUrl).toBeUndefined();
      }
    }
  });

  it('formats metric & imperial units cleanly and exposes canonical shader presets', () => {
    expect(formatTemp(20, 'metric', 1)).toBe('20.0°C');
    expect(formatTemp(20, 'imperial', 1)).toBe('68.0°F');
    expect(formatTempShort(0, 'imperial')).toBe('32°F');
    expect(formatSpeed(10, 'metric', 1)).toBe('10.0 m/s');
    expect(formatSpeed(10, 'imperial', 1)).toBe('22.4 mph');

    expect(createFixture('exhaustFan', 4, 0.2, 0.3).label).toBe('Exhaust Fan 4');
    expect(DEFAULT_SHADER_FX.smokeRake.enabled).toBe(false);
    expect(Object.keys(SHADER_PRESETS).sort()).toEqual([
      'aero_rake',
      'baseline',
      'mold_bloom',
      'schlieren',
      'xray_wipe',
    ]);
    expect(SHADER_PRESETS.aero_rake.smokeRake?.enabled).toBe(true);
  });
});
