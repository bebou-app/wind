/**
 * High-DPI Architectural & Telemetry Overlay Renderer.
 * Draws crisp vector fixtures (doors with swing arcs, windows with breeze chevrons,
 * AC mini-splits with live oscillating louvers, finned radiators, radiant floor coils,
 * humidifiers, spinning exhaust fans), room labels, sensor probes, hover wind vane,
 * and optional imported floorplan trace image.
 */
import type {
  CameraState,
  EnvSettings,
  Fixture,
  ForceAnchor,
  PointSample,
  RoomLabel,
  SceneDecor,
  SensorProbe,
  SimStats,
  UnitSystem,
  ViewMode,
  VisualTheme,
  WheelAnchor,
} from './types';
import {
  computeWheelAngle,
  formatAeroCoeff,
  formatSpeed,
  formatTemp,
  formatTempShort,
  liftDirectionLabel,
} from './helpers';

export interface OverlayState {
  width: number;
  height: number;
  dpr: number;
  gridW?: number;
  gridH?: number;
  simTime: number;
  theme: VisualTheme;
  viewMode?: ViewMode;
  units?: UnitSystem;
  camera?: CameraState;
  env: EnvSettings;
  stats?: SimStats;
  windTunnel?: boolean;
  rollingRoad?: boolean;
  solidGroundY?: number;
  solidCeilingY?: number;
  wheels?: WheelAnchor[];
  forceAnchor?: ForceAnchor;
  reducedMotion?: boolean;
  fixtures: Fixture[];
  selectedId: number | null;
  hoveredId: number | null;
  probes: SensorProbe[];
  probeSamples: Map<number, PointSample>;
  rooms: RoomLabel[];
  decor?: SceneDecor[];
  hoverPos: { x: number; y: number } | null;
  hoverSample: PointSample | null;
  wallDraft: { x0: number; y0: number; x1: number; y1: number; erase: boolean } | null;
  floorplanImage: HTMLCanvasElement | HTMLImageElement | null;
  floorplanOpacity: number;
  floorplanMargin: number;
  cinemaMode: boolean;
  showLabels: boolean;
  showPills?: boolean;
  pillScale?: number;
  showFixtures?: boolean;
  showDecor?: boolean;
}

export function drawOverlay(ctx: CanvasRenderingContext2D, s: OverlayState): void {
  const { width, height, dpr, theme } = s;
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  // Apply matching native GPU camera zoom/pan transform so fixtures & probe pills stay locked 1:1
  const zoom = s.camera ? Math.max(1, Math.min(3, s.camera.zoom)) : 1;
  if (zoom > 1.001) {
    const panX = s.camera?.panX ?? 0.5;
    const panY = s.camera?.panY ?? 0.5;
    ctx.translate(width * 0.5, height * 0.5);
    ctx.scale(zoom, zoom);
    ctx.translate(-panX * width, -panY * height);
  }

  const units: UnitSystem = s.units ?? 'metric';
  const dark = theme !== 'light';
  const darkField = dark || s.viewMode === 'thermal';
  const sideView = s.env.gravityMode;
  const hasCarDecor = Boolean(s.decor?.some((d) => d.kind === 'carSeats'));
  const compact = width < 520;
  const responsivePillScale = compact ? 0.68 : 1;
  const allowFixturePills = !compact && s.showPills !== false;

  // 1. Optional faint imported floorplan ink trace overlay (exact domain match with plan.rs!)
  if (s.floorplanImage && s.floorplanOpacity > 0.01) {
    const img = s.floorplanImage;
    const m = s.floorplanMargin;
    // Match plan.rs aspect-preserving fit inside the active simulation grid
    const gridW = s.gridW ?? 240;
    const gridH = s.gridH ?? 150;
    const availW = gridW * (1 - 2 * m);
    const availH = gridH * (1 - 2 * m);
    const scale = Math.min(availW / img.width, availH / img.height);
    const dstGridW = img.width * scale;
    const dstGridH = img.height * scale;
    const offGridX = (gridW - dstGridW) * 0.5;
    const offGridY = (gridH - dstGridH) * 0.5;
    const dx = (offGridX / gridW) * width;
    const dy = (offGridY / gridH) * height;
    const dw = (dstGridW / gridW) * width;
    const dh = (dstGridH / gridH) * height;
    ctx.save();
    ctx.globalAlpha = s.floorplanOpacity;
    ctx.drawImage(img, dx, dy, dw, dh);
    ctx.restore();
  }

  // 2. Subtle human-scale architectural spatial anchors (underneath fixtures & streamlines focus)
  if (s.showDecor !== false && s.decor && s.decor.length > 0) {
    drawSceneDecor(ctx, s.decor, width, height, dark);
  }

  // 2b. Wind-tunnel rolling-road belt ticks & spinning/stationary vehicle wheels
  if (s.windTunnel && s.showDecor !== false) {
    const effectiveGroundSpeed = s.rollingRoad
      ? Math.abs(s.stats?.movingGroundSpeed ?? 0) > 0.01
        ? s.stats!.movingGroundSpeed
        : s.env.windSpeed * Math.cos(s.env.windAngle)
      : 0;
    if (typeof s.solidGroundY === 'number' && s.solidGroundY < 0.99) {
      drawRoadSurfaceCue(
        ctx,
        width,
        height,
        s.solidGroundY,
        Boolean(s.rollingRoad),
        effectiveGroundSpeed,
        s.simTime,
        s.env.domainWidthM,
        darkField,
        Boolean(s.reducedMotion)
      );
    }
    if (s.wheels && s.wheels.length > 0) {
      drawVehicleWheels(
        ctx,
        s.wheels,
        width,
        height,
        Boolean(s.rollingRoad),
        effectiveGroundSpeed,
        s.simTime,
        s.env.domainWidthM,
        darkField,
        Boolean(s.reducedMotion)
      );
    }
  }

  // 3. Crisp architectural room labels with readability halo (boosted over Tunnel LIC & Thermal IR)
  if (s.showLabels) {
    ctx.save();
    ctx.font = '700 10px ui-rounded, "SF Pro Rounded", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.lineWidth = darkField ? 3.8 : 3.2;
    ctx.strokeStyle = darkField ? 'rgba(13, 16, 22, 0.88)' : 'rgba(255, 255, 255, 0.90)';
    ctx.fillStyle = darkField ? 'rgba(248, 250, 255, 0.92)' : 'rgba(43, 26, 16, 0.72)';
    for (const r of s.rooms) {
      ctx.strokeText(r.name, r.x * width, r.y * height);
      ctx.fillText(r.name, r.x * width, r.y * height);
    }
    ctx.restore();
  }

  // 4. Outdoor wind direction indicator arrows along perimeter edges (suppressed when fixtures=0)
  if (s.showFixtures !== false && s.env.windSpeed > 0.25) {
    drawOutdoorWindChevrons(
      ctx,
      width,
      height,
      s.env.windAngle,
      s.env.windSpeed,
      s.simTime,
      darkField,
      s.solidGroundY ?? 1.0,
      s.solidCeilingY ?? 0.0
    );
  }

  // 5. Floor Heating zones first (underneath other fixtures)
  if (s.showFixtures !== false) {
    for (const f of s.fixtures) {
      if (f.kind === 'floorHeat') {
        drawFloorHeat(
          ctx,
          f,
          width,
          height,
          s.selectedId === f.id,
          s.hoveredId === f.id,
          dark,
          allowFixturePills,
          sideView,
          units
        );
      }
    }

    // 6. All other architectural & HVAC fixtures
    for (const f of s.fixtures) {
      if (f.kind === 'floorHeat') continue;
      const selected = s.selectedId === f.id;
      const hovered = s.hoveredId === f.id;
      switch (f.kind) {
        case 'window':
          drawWindow(
            ctx,
            f,
            width,
            height,
            selected,
            hovered,
            dark,
            s.simTime,
            s.env.windSpeed,
            allowFixturePills,
            sideView || hasCarDecor || /car|side window|windshield|oculus|skylight/i.test(f.label)
          );
          break;
        case 'door':
          drawDoor(ctx, f, width, height, selected, hovered, dark, allowFixturePills, sideView);
          break;
        case 'ac':
          drawAcUnit(ctx, f, width, height, selected, hovered, dark, s.simTime, allowFixturePills, units);
          break;
        case 'heater':
          drawHeater(
            ctx,
            f,
            width,
            height,
            selected,
            hovered,
            dark,
            allowFixturePills,
            sideView,
            s.simTime,
            units
          );
          break;
        case 'humidifier':
          drawHumidifier(ctx, f, width, height, selected, hovered, dark, s.simTime, allowFixturePills);
          break;
        case 'exhaustFan':
          drawExhaustFan(ctx, f, width, height, selected, hovered, dark, s.simTime, allowFixturePills);
          break;
      }
    }
  }

  // 6. Live interactive wall-drawing rubberband with metric length
  if (s.wallDraft) {
    const { x0, y0, x1, y1, erase } = s.wallDraft;
    const px0 = x0 * width;
    const py0 = y0 * height;
    const px1 = x1 * width;
    const py1 = y1 * height;
    ctx.save();
    ctx.strokeStyle = erase ? '#E11D48' : '#FFD23F';
    ctx.lineWidth = erase ? 6 : 4;
    ctx.lineCap = 'round';
    ctx.setLineDash(erase ? [6, 5] : []);
    ctx.beginPath();
    ctx.moveTo(px0, py0);
    ctx.lineTo(px1, py1);
    ctx.stroke();

    // Metric length pill
    const dxM = (x1 - x0) * s.env.domainWidthM;
    const dyM = (y1 - y0) * s.env.domainWidthM * (height / Math.max(width, 1));
    const lenM = Math.hypot(dxM, dyM);
    if (lenM > 0.15) {
      const mx = (px0 + px1) * 0.5;
      const my = (py0 + py1) * 0.5 - 14;
      const lenStr = units === 'imperial' ? `${(lenM * 3.28084).toFixed(1)} ft` : `${lenM.toFixed(1)} m`;
      drawPill(ctx, mx, my, `${erase ? 'Erase ' : ''}${lenStr}`, '#18181B', '#FFFFFF');
    }
    ctx.restore();
  }

  // 7. Placeable Room Sensor Probes
  if (s.showPills !== false) {
    const pillScale = Math.max(0.5, Math.min(3.5, (s.pillScale ?? 1) * responsivePillScale));
    for (const probe of s.probes) {
      const sample = s.probeSamples.get(probe.id);
      drawProbePin(ctx, probe, sample, width, height, dark, pillScale, units, Boolean(s.windTunnel));
    }
  }

  // 7b. Wind-tunnel live aerodynamic force & vertical stability vector (F_x, F_y)
  if (s.windTunnel && s.stats && s.env.windSpeed > 0.25) {
    drawAeroForceVector(
      ctx,
      width,
      height,
      s.stats,
      s.forceAnchor ?? { x: 0.52, y: 0.27 },
      darkField,
      compact
    );
  }

  // 8. Hover cursor wind-vane compass (hidden in Cinema Mode)
  if (!s.cinemaMode && s.hoverPos && s.hoverSample && !s.hoverSample.isSolid) {
    drawHoverReticle(ctx, s.hoverPos.x * width, s.hoverPos.y * height, s.hoverSample, dark);
  }

  ctx.restore();
}

function drawSceneDecor(
  ctx: CanvasRenderingContext2D,
  decor: SceneDecor[],
  w: number,
  h: number,
  dark: boolean
) {
  ctx.save();
  const halo = dark ? 'rgba(9, 12, 17, 0.76)' : 'rgba(255, 255, 255, 0.82)';
  const ink = dark ? 'rgba(248, 250, 252, 0.68)' : 'rgba(24, 24, 27, 0.58)';
  const inkSoft = dark ? 'rgba(248, 250, 252, 0.48)' : 'rgba(24, 24, 27, 0.38)';
  const fillSoft = dark ? 'rgba(248, 250, 252, 0.16)' : 'rgba(24, 24, 27, 0.12)';
  const fillMid = dark ? 'rgba(248, 250, 252, 0.24)' : 'rgba(24, 24, 27, 0.19)';

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Two-pass halo + crisp architectural ink stroke so silhouettes stay legible over bright FLIR heat
  const strokeWithHalo = (color: string, lineWidth: number) => {
    ctx.strokeStyle = halo;
    ctx.lineWidth = lineWidth + 2.2;
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  };

  for (const d of decor) {
    ctx.save();
    switch (d.kind) {
      case 'closedDoorElevation': {
        const cx = d.x * w;
        const by = d.y * h;
        const dw = (d.width ?? 0.115) * w;
        const dh = (d.height ?? 0.44) * h;
        const frame = Math.max(4, Math.min(7, dw * 0.07));
        const x0 = cx - dw * 0.5;
        const y0 = by - dh;

        // Subtle architectural door leaf & jamb fill
        ctx.fillStyle = fillSoft;
        ctx.fillRect(x0, y0, dw, dh);

        // Outer molded casing (left, top, right resting on floor)
        ctx.beginPath();
        ctx.moveTo(x0, by);
        ctx.lineTo(x0, y0);
        ctx.lineTo(x0 + dw, y0);
        ctx.lineTo(x0 + dw, by);
        strokeWithHalo(ink, 1.8);

        // Inner door leaf border
        ctx.beginPath();
        ctx.rect(x0 + frame, y0 + frame, dw - frame * 2, dh - frame);
        strokeWithHalo(inkSoft, 1.25);

        // Classic recessed architectural upper & lower panels
        const padX = frame + dw * 0.12;
        const panW = dw - padX * 2;
        if (panW > 8 && dh > 44) {
          const topY = y0 + frame + dh * 0.08;
          const topH = dh * 0.44;
          const botY = topY + topH + dh * 0.08;
          const botH = dh * 0.24;
          ctx.beginPath();
          ctx.rect(x0 + padX, topY, panW, topH);
          ctx.rect(x0 + padX, botY, panW, botH);
          strokeWithHalo(inkSoft, 1.2);
        }

        // Subtle door handle knob & escutcheon
        const handleX = d.flip ? x0 + frame + dw * 0.12 : x0 + dw - frame - dw * 0.12;
        const handleY = by - dh * 0.46;
        ctx.beginPath();
        ctx.arc(handleX, handleY, Math.max(2.6, dw * 0.036), 0, Math.PI * 2);
        ctx.fillStyle = ink;
        ctx.fill();
        strokeWithHalo(ink, 1.0);
        break;
      }

      case 'table': {
        const cx = d.x * w;
        const by = d.y * h;
        const tw = (d.width ?? 0.19) * w;
        const th = (d.height ?? 0.105) * h;
        const slabH = Math.max(4.5, th * 0.17);
        const legInset = tw * 0.34;
        const legW = Math.max(4, tw * 0.048);

        // Trestle legs & lower stretcher beam
        ctx.fillStyle = fillSoft;
        ctx.beginPath();
        ctx.rect(cx - legInset - legW * 0.5, by - th + slabH, legW, th - slabH);
        ctx.rect(cx + legInset - legW * 0.5, by - th + slabH, legW, th - slabH);
        ctx.fill();
        strokeWithHalo(ink, 1.6);

        // Tabletop slab
        ctx.fillStyle = fillMid;
        roundRect(ctx, cx - tw * 0.5, by - th, tw, slabH, 2);
        ctx.fill();
        strokeWithHalo(ink, 1.75);

        // Horizontal stretcher crossbar
        const barY = by - th * 0.32;
        ctx.beginPath();
        ctx.moveTo(cx - legInset, barY);
        ctx.lineTo(cx + legInset, barY);
        strokeWithHalo(inkSoft, 1.5);

        // Flanking low wooden banquet benches (left & right) unless desk variant
        if (d.variant !== 'desk') {
          const benchW = tw * 0.2;
          const benchH = th * 0.54;
          const benchSlab = Math.max(3.5, benchH * 0.2);
          for (const dir of [-1, 1]) {
            const bx = cx + dir * (tw * 0.5 + benchW * 0.58);
            ctx.fillStyle = fillMid;
            roundRect(ctx, bx - benchW * 0.5, by - benchH, benchW, benchSlab, 1.5);
            ctx.fill();
            strokeWithHalo(ink, 1.5);
            ctx.beginPath();
            ctx.moveTo(bx - benchW * 0.32, by - benchH + benchSlab);
            ctx.lineTo(bx - benchW * 0.32, by);
            ctx.moveTo(bx + benchW * 0.32, by - benchH + benchSlab);
            ctx.lineTo(bx + benchW * 0.32, by);
            strokeWithHalo(ink, 1.45);
          }
        }
        break;
      }

      case 'person': {
        const cx = d.x * w;
        const by = d.y * h;
        const ph = (d.height ?? 0.28) * h;
        const variant = d.variant ?? 'standing';

        ctx.translate(cx, by);
        if (d.flip) {
          ctx.scale(-1, 1);
        }

        if (variant === 'desk') {
          // Minimal human-scale workstation: compact desk + chair + seated figure
          const dw = (d.width ?? 0.15) * w;
          const deskH = ph * 0.5;
          const deskLeft = -dw * 0.08;
          const deskW = dw * 0.58;
          const slab = Math.max(3.5, deskH * 0.11);

          // Desk top & legs
          ctx.fillStyle = fillMid;
          roundRect(ctx, deskLeft, -deskH, deskW, slab, 1.5);
          ctx.fill();
          strokeWithHalo(ink, 1.65);

          ctx.beginPath();
          ctx.moveTo(deskLeft + 4, -deskH + slab);
          ctx.lineTo(deskLeft + 4, 0);
          ctx.moveTo(deskLeft + deskW - 4, -deskH + slab);
          ctx.lineTo(deskLeft + deskW - 4, 0);
          strokeWithHalo(ink, 1.55);

          // Subtle laptop/monitor silhouette on desk
          ctx.beginPath();
          ctx.moveTo(deskLeft + deskW * 0.26, -deskH);
          ctx.lineTo(deskLeft + deskW * 0.52, -deskH);
          ctx.lineTo(deskLeft + deskW * 0.62, -deskH - ph * 0.16);
          strokeWithHalo(inkSoft, 1.5);

          // Minimal architectural chair on left facing right toward desk
          const seatY = -ph * 0.31;
          const chairX = -dw * 0.34;
          const seatW = ph * 0.24;
          ctx.beginPath();
          ctx.moveTo(chairX - seatW * 0.45, seatY - ph * 0.28);
          ctx.lineTo(chairX - seatW * 0.4, seatY);
          ctx.lineTo(chairX + seatW * 0.55, seatY);
          ctx.moveTo(chairX - seatW * 0.35, seatY);
          ctx.lineTo(chairX - seatW * 0.42, 0);
          ctx.moveTo(chairX + seatW * 0.4, seatY);
          ctx.lineTo(chairX + seatW * 0.45, 0);
          strokeWithHalo(inkSoft, 1.55);

          // Seated human figure on chair facing right
          drawSeatedFigure(ctx, chairX + seatW * 0.05, ph, ink, fillMid, strokeWithHalo);
        } else if (variant === 'seated') {
          drawSeatedFigure(ctx, 0, ph, ink, fillMid, strokeWithHalo);
        } else {
          // Standing architectural scale silhouette
          const headR = ph * 0.08;
          const headY = -ph + headR;
          const neckY = headY + headR * 1.15;
          const hipY = -ph * 0.46;

          ctx.fillStyle = fillMid;
          ctx.beginPath();
          ctx.arc(0, headY, headR, 0, Math.PI * 2);
          ctx.fill();
          strokeWithHalo(ink, 1.65);

          // Tapered torso silhouette
          ctx.beginPath();
          ctx.moveTo(-ph * 0.085, neckY + ph * 0.03);
          ctx.quadraticCurveTo(0, neckY - ph * 0.01, ph * 0.085, neckY + ph * 0.03);
          ctx.lineTo(ph * 0.065, hipY);
          ctx.lineTo(-ph * 0.065, hipY);
          ctx.closePath();
          ctx.fill();
          strokeWithHalo(ink, 1.65);

          // Legs down to floor
          ctx.beginPath();
          ctx.moveTo(-ph * 0.035, hipY);
          ctx.lineTo(-ph * 0.045, 0);
          ctx.moveTo(ph * 0.035, hipY);
          ctx.lineTo(ph * 0.045, 0);
          strokeWithHalo(ink, 1.8);
        }
        break;
      }

      case 'carSeats': {
        // Top-down car cabin seats, steering wheel, center console & exterior side mirrors
        // aligned with CAR_SILHOUETTE_WALLS and Driver (0.43, 0.43), Passenger (0.43, 0.57), Rear (0.57, 0.50)
        const drawBucketSeat = (sx: number, sy: number) => {
          const sw = 0.085 * w;
          const sh = 0.095 * h;
          const bx = sx * w - sw * 0.5;
          const by = sy * h - sh * 0.5;

          // Seat cushion outline
          ctx.fillStyle = fillSoft;
          roundRect(ctx, bx, by, sw, sh, Math.min(sw, sh) * 0.24);
          ctx.fill();
          strokeWithHalo(ink, 1.65);

          // Side bolster stitch lines
          ctx.beginPath();
          ctx.moveTo(bx + sw * 0.14, by + sh * 0.19);
          ctx.lineTo(bx + sw * 0.72, by + sh * 0.19);
          ctx.moveTo(bx + sw * 0.14, by + sh * 0.81);
          ctx.lineTo(bx + sw * 0.72, by + sh * 0.81);
          strokeWithHalo(inkSoft, 1.15);

          // Backrest bolster (toward rear/+x of car)
          ctx.fillStyle = fillMid;
          roundRect(ctx, bx + sw * 0.72, by + sh * 0.06, sw * 0.25, sh * 0.88, 3);
          ctx.fill();
          strokeWithHalo(ink, 1.45);

          // Compact oval headrest
          ctx.beginPath();
          ctx.ellipse(bx + sw * 0.85, sy * h, sw * 0.095, sh * 0.23, 0, 0, Math.PI * 2);
          ctx.fill();
          strokeWithHalo(ink, 1.35);
        };

        // Compact exterior side mirrors sticking out from the front doors (instant top-down car cue)
        for (const dir of [-1, 1]) {
          const mx = 0.352 * w;
          const my = (0.5 + dir * 0.214) * h;
          const mw = 0.018 * w;
          const mh = 0.026 * h;
          ctx.fillStyle = fillMid;
          ctx.beginPath();
          ctx.ellipse(mx, my, mw * 0.65, mh * 0.55, dir * 0.22, 0, Math.PI * 2);
          ctx.fill();
          strokeWithHalo(ink, 1.5);
        }

        // Steering wheel + steering column in front of Driver (car faces West/-x)
        const stX = 0.365 * w;
        const stY = 0.43 * h;
        const stR = Math.max(8.5, 0.033 * h);
        ctx.beginPath();
        ctx.moveTo(0.328 * w, stY);
        ctx.lineTo(stX - stR * 0.15, stY);
        strokeWithHalo(ink, 1.8);
        ctx.beginPath();
        ctx.ellipse(stX, stY, stR * 0.34, stR, 0, 0, Math.PI * 2);
        strokeWithHalo(ink, 2.2);

        // Subtle center console / armrest between front seats
        ctx.fillStyle = fillSoft;
        roundRect(ctx, 0.365 * w, 0.482 * h, 0.115 * w, 0.036 * h, 4);
        ctx.fill();
        strokeWithHalo(inkSoft, 1.3);

        // Driver (top/left of car) & Front Passenger (bottom/right of car)
        drawBucketSeat(0.435, 0.43);
        drawBucketSeat(0.435, 0.57);

        // Rear 3-seat bench aligned with Rear probe (0.57, 0.50)
        const rw = 0.09 * w;
        const rh = 0.285 * h;
        const rx = 0.545 * w;
        const ry = 0.5 * h - rh * 0.5;
        ctx.fillStyle = fillSoft;
        roundRect(ctx, rx, ry, rw, rh, 6);
        ctx.fill();
        strokeWithHalo(ink, 1.65);

        // Rear backrest strip
        ctx.fillStyle = fillMid;
        roundRect(ctx, rx + rw * 0.72, ry + 3, rw * 0.25, rh - 6, 3);
        ctx.fill();
        strokeWithHalo(ink, 1.45);

        // Bench 3-seat division lines + headrests
        ctx.beginPath();
        ctx.moveTo(rx + 3, ry + rh * 0.34);
        ctx.lineTo(rx + rw * 0.72, ry + rh * 0.34);
        ctx.moveTo(rx + 3, ry + rh * 0.66);
        ctx.lineTo(rx + rw * 0.72, ry + rh * 0.66);
        strokeWithHalo(inkSoft, 1.2);

        ctx.fillStyle = fillMid;
        for (const hyFrac of [0.18, 0.5, 0.82]) {
          ctx.beginPath();
          ctx.ellipse(rx + rw * 0.85, ry + rh * hyFrac, rw * 0.09, rh * 0.082, 0, 0, Math.PI * 2);
          ctx.fill();
          strokeWithHalo(ink, 1.35);
        }
        break;
      }
    }
    ctx.restore();
  }
  ctx.restore();
}

function drawSeatedFigure(
  ctx: CanvasRenderingContext2D,
  offsetX: number,
  ph: number,
  ink: string,
  fill: string,
  strokeWithHalo: (color: string, lineWidth: number) => void
) {
  const headR = ph * 0.115;
  const headX = offsetX + ph * 0.04;
  const headY = -ph * 0.82;
  const shoulderX = offsetX - ph * 0.01;
  const shoulderY = -ph * 0.66;
  const hipX = offsetX - ph * 0.05;
  const hipY = -ph * 0.34;
  const kneeX = offsetX + ph * 0.22;
  const kneeY = -ph * 0.34;
  const footX = offsetX + ph * 0.24;

  // Head
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.arc(headX, headY, headR, 0, Math.PI * 2);
  ctx.fill();
  strokeWithHalo(ink, 1.65);

  // Clean torso silhouette
  ctx.beginPath();
  ctx.moveTo(shoulderX - ph * 0.06, shoulderY);
  ctx.quadraticCurveTo(shoulderX + ph * 0.06, shoulderY - ph * 0.03, shoulderX + ph * 0.09, shoulderY + ph * 0.04);
  ctx.lineTo(hipX + ph * 0.11, hipY);
  ctx.lineTo(hipX - ph * 0.05, hipY);
  ctx.closePath();
  ctx.fill();
  strokeWithHalo(ink, 1.65);

  // Upper leg -> knee -> lower leg down to floor
  ctx.beginPath();
  ctx.moveTo(hipX + ph * 0.03, hipY);
  ctx.lineTo(kneeX, kneeY);
  ctx.lineTo(footX, -1);
  strokeWithHalo(ink, 2.2);

  // Forearm reaching forward to desk / banquet table height
  ctx.beginPath();
  ctx.moveTo(shoulderX + ph * 0.05, shoulderY + ph * 0.06);
  ctx.lineTo(offsetX + ph * 0.11, -ph * 0.49);
  ctx.lineTo(offsetX + ph * 0.28, -ph * 0.51);
  strokeWithHalo(ink, 1.85);
}

function drawOutdoorWindChevrons(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  angle: number,
  speed: number,
  time: number,
  dark: boolean,
  solidGroundY = 1.0,
  solidCeilingY = 0.0
) {
  ctx.save();
  const dx = Math.cos(angle);
  const dy = Math.sin(angle);
  const pulse = (time * (0.4 + speed * 0.15)) % 1;
  ctx.strokeStyle = dark ? 'rgba(148, 210, 255, 0.34)' : 'rgba(20, 90, 175, 0.28)';
  ctx.lineWidth = 1.6;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const anchors = [
    [0.04, 0.22],
    [0.04, 0.5],
    [0.04, 0.78],
    [0.96, 0.22],
    [0.96, 0.5],
    [0.96, 0.78],
    [0.32, 0.045],
    [0.68, 0.045],
    [0.32, 0.955],
    [0.68, 0.955],
  ];

  for (const [ax, ay] of anchors) {
    if (ay >= solidGroundY - 0.025 || ay <= solidCeilingY + 0.025) continue;
    const cx = ax * w + dx * (pulse - 0.5) * 14;
    const cy = ay * h + dy * (pulse - 0.5) * 14;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.moveTo(-7, 0);
    ctx.lineTo(7, 0);
    ctx.moveTo(2.5, -4);
    ctx.lineTo(7, 0);
    ctx.lineTo(2.5, 4);
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();
}

function drawFloorHeat(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  showPill = true,
  sideView = false,
  units: UnitSystem = 'metric'
) {
  const cx = f.x * w;
  const cy = f.y * h;
  const rw = f.width * w;
  const rh = f.height * h;
  const x0 = -rw * 0.5;
  const y0 = -rh * 0.5;
  const isRotated = Math.abs(f.angle) > 0.01;
  const isVerticalFlue = Math.abs(Math.sin(f.angle)) > 0.7;

  ctx.save();
  ctx.translate(cx, cy);
  if (isRotated) {
    ctx.rotate(f.angle);
  }
  const strokeMain = f.enabled
    ? selected
      ? '#FFD23F'
      : dark
        ? 'rgba(255, 166, 77, 0.58)'
        : 'rgba(218, 92, 24, 0.45)'
    : dark
      ? 'rgba(180, 190, 205, 0.25)'
      : 'rgba(110, 93, 100, 0.28)';
  const strokeCoil = f.enabled
    ? dark
      ? 'rgba(255, 148, 66, 0.50)'
      : 'rgba(224, 96, 28, 0.42)'
    : 'rgba(140, 140, 155, 0.22)';

  if (sideView) {
    // Side cross-section: sub-floor hypocaust / radiant pipe loops or vertical wall-flue channels
    ctx.fillStyle = f.enabled
      ? dark
        ? 'rgba(249, 115, 22, 0.11)'
        : 'rgba(234, 88, 12, 0.08)'
      : 'rgba(148, 163, 184, 0.06)';
    ctx.fillRect(x0, y0, rw, rh);

    ctx.strokeStyle = strokeMain;
    ctx.lineWidth = selected ? 2.2 : hovered ? 1.8 : 1.15;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(x0, y0, rw, rh);
    ctx.setLineDash([]);

    if (isVerticalFlue) {
      // In-wall vertical flue channel bars (in rotated local coords, x runs vertically along wall)
      const ductGap = Math.max(4, rh * 0.26);
      ctx.strokeStyle = strokeCoil;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x0 + 6, -ductGap);
      ctx.lineTo(x0 + rw - 6, -ductGap);
      ctx.moveTo(x0 + 6, ductGap);
      ctx.lineTo(x0 + rw - 6, ductGap);
      ctx.stroke();

      // Subtle flue masonry tie-bars along channel
      const ties = Math.max(3, Math.floor(rw / 24));
      ctx.lineWidth = 1.1;
      for (let i = 1; i < ties; i++) {
        const tx = x0 + (rw * i) / ties;
        ctx.beginPath();
        ctx.moveTo(tx, -ductGap);
        ctx.lineTo(tx, ductGap);
        ctx.stroke();
      }
    } else {
      // Sub-floor hypocaust / radiant pipe cross-section loops
      const pipeCount = Math.max(4, Math.min(18, Math.floor(rw / 26)));
      const pipeR = Math.max(2.4, Math.min(5.2, rh * 0.18));
      const pipeY = y0 + rh * 0.56;

      // Subtle continuous manifold pipe line connecting the pipe loops
      ctx.strokeStyle = strokeCoil;
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      ctx.moveTo(x0 + 8, pipeY);
      ctx.lineTo(x0 + rw - 8, pipeY);
      ctx.stroke();

      // Evenly spaced circular pipe cross-sections + subtle top-edge radiant ticks
      ctx.fillStyle = f.enabled
        ? dark
          ? 'rgba(255, 166, 77, 0.28)'
          : 'rgba(234, 88, 12, 0.22)'
        : 'rgba(148, 163, 184, 0.14)';
      for (let i = 0; i < pipeCount; i++) {
        const px = x0 + ((i + 0.5) / pipeCount) * rw;
        ctx.beginPath();
        ctx.arc(px, pipeY, pipeR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Short subtle radiant warmth tick rising from top of slab
        if (f.enabled && i % 2 === 0) {
          ctx.beginPath();
          ctx.moveTo(px, y0 + 2);
          ctx.lineTo(px, y0 - 4);
          ctx.stroke();
        }
      }
    }
  } else {
    ctx.strokeStyle = strokeMain;
    ctx.lineWidth = selected ? 2.2 : hovered ? 1.8 : 1.25;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x0, y0, rw, rh);
    ctx.setLineDash([]);

    // Architectural hydronic serpentine coil loops inside zone (top-down view)
    const pad = Math.min(8, Math.min(rw, rh) * 0.22);
    const innerW = Math.max(rw - pad * 2, 8);
    const innerH = Math.max(rh - pad * 2, 6);
    const rows = Math.max(2, Math.min(8, Math.floor(innerH / 12) + 1));
    const stepY = innerH / Math.max(rows - 1, 1);

    ctx.beginPath();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = strokeCoil;
    for (let r = 0; r < rows; r++) {
      const py = y0 + pad + r * stepY;
      const leftX = x0 + pad;
      const rightX = x0 + pad + innerW;
      if (r === 0) {
        ctx.moveTo(leftX, py);
        ctx.lineTo(rightX, py);
      } else if (r % 2 === 1) {
        ctx.arc(rightX, py - stepY * 0.5, stepY * 0.5, -Math.PI * 0.5, Math.PI * 0.5, false);
        ctx.lineTo(leftX, py);
      } else {
        ctx.arc(leftX, py - stepY * 0.5, stepY * 0.5, -Math.PI * 0.5, Math.PI * 0.5, true);
        ctx.lineTo(rightX, py);
      }
    }
    ctx.stroke();
  }

  if (selected || hovered) {
    // Corner resize handle
    ctx.fillStyle = '#FFD23F';
    ctx.strokeStyle = '#18181B';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x0 + rw, y0 + rh, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  if (showPill && (selected || hovered)) {
    const extY =
      Math.abs(Math.sin(f.angle)) * rw * 0.5 + Math.abs(Math.cos(f.angle)) * rh * 0.5;
    const tag = isRotated ? 'Wall Heat' : 'Floor';
    drawPill(
      ctx,
      cx,
      cy - extY - 11,
      f.enabled ? `${tag} ${formatTempShort(f.targetTemp, units)}` : `${tag} Off`,
      '#18181B',
      '#FFD23F'
    );
  }
}

function drawWindow(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  simTime: number,
  windSpeed: number,
  showPill = true,
  sideView = false
) {
  const cx = f.x * w;
  const cy = f.y * h;
  const half = 0.5 * f.width * w;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(f.angle);

  if (sideView) {
    // Architectural side cross-section window (double-pane glass bar + sill/head jamb ticks, ZERO top-down swing arcs!)
    const frameColor = selected ? '#FFD23F' : hovered ? '#C42C61' : dark ? '#94A3B8' : '#334155';
    const glassColor = selected ? '#FFD23F' : hovered ? '#C42C61' : '#38BDF8';
    const sillW = 6.5;

    // Outer & inner sill / head jamb caps at -half and +half
    ctx.fillStyle = dark ? '#1E293B' : '#FFFFFF';
    ctx.strokeStyle = frameColor;
    ctx.lineWidth = selected ? 2.2 : 1.6;
    ctx.fillRect(-half - 2, -sillW, 5, sillW * 2);
    ctx.strokeRect(-half - 2, -sillW, 5, sillW * 2);
    ctx.fillRect(half - 3, -sillW, 5, sillW * 2);
    ctx.strokeRect(half - 3, -sillW, 5, sillW * 2);

    if (f.openRatio < 0.08) {
      // Closed double-pane glass section embedded cleanly in the wall cut
      ctx.fillStyle = dark ? 'rgba(56, 189, 248, 0.22)' : 'rgba(14, 165, 233, 0.16)';
      ctx.fillRect(-half + 3, -4, half * 2 - 6, 8);

      ctx.strokeStyle = glassColor;
      ctx.lineWidth = selected ? 2.2 : 1.75;
      ctx.beginPath();
      ctx.moveTo(-half + 3, -1.8);
      ctx.lineTo(half - 3, -1.8);
      ctx.moveTo(-half + 3, 1.8);
      ctx.lineTo(half - 3, 1.8);
      ctx.stroke();

      // Subtle inner/outer frame rails
      ctx.strokeStyle = frameColor;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(-half + 3, -4.5);
      ctx.lineTo(half - 3, -4.5);
      ctx.moveTo(-half + 3, 4.5);
      ctx.lineTo(half - 3, 4.5);
      ctx.stroke();
    } else {
      // Open / sliding gap in section (matches fluid.rs open_ratio gap cleanly)
      const closedFrac = f.openRatio < 0.85 ? (1 - f.openRatio) * 0.5 : 0.08;
      const sashLen = Math.max(4, half * 2 * closedFrac);

      // Subtle dashed opening tracks along wall thickness
      ctx.strokeStyle = dark ? 'rgba(148, 163, 184, 0.35)' : 'rgba(51, 65, 85, 0.3)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(-half + 3, -4.2);
      ctx.lineTo(half - 3, -4.2);
      ctx.moveTo(-half + 3, 4.2);
      ctx.lineTo(half - 3, 4.2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Retracted double-pane sash portions at both ends
      ctx.fillStyle = dark ? 'rgba(56, 189, 248, 0.24)' : 'rgba(14, 165, 233, 0.18)';
      ctx.strokeStyle = glassColor;
      ctx.lineWidth = 1.7;
      for (const sx of [-half + 3, half - 3 - sashLen]) {
        ctx.fillRect(sx, -3.5, sashLen, 7);
        ctx.beginPath();
        ctx.moveTo(sx, -1.5);
        ctx.lineTo(sx + sashLen, -1.5);
        ctx.moveTo(sx, 1.5);
        ctx.lineTo(sx + sashLen, 1.5);
        ctx.stroke();
      }

      // Gentle animated breeze arrows passing straight through the open section gap
      if (windSpeed > 0.25) {
        const p = (simTime * 1.45) % 1;
        const gapHalf = Math.max(6, half - sashLen - 6);
        const yPos = (p - 0.5) * 14;
        ctx.strokeStyle = dark ? 'rgba(125, 211, 252, 0.78)' : 'rgba(2, 132, 199, 0.72)';
        ctx.lineWidth = 1.5;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        for (const k of [-0.45, 0, 0.45]) {
          const ax = k * gapHalf;
          ctx.beginPath();
          ctx.moveTo(ax, yPos - 4);
          ctx.lineTo(ax, yPos + 4);
          ctx.moveTo(ax - 2.6, yPos + 1.4);
          ctx.lineTo(ax, yPos + 4);
          ctx.lineTo(ax + 2.6, yPos + 1.4);
          ctx.stroke();
        }
      }
    }
  } else {
    // Top-down floor-plan window with casement swing leaves
    // Frame sill
    ctx.fillStyle = dark ? '#1E293B' : '#FFFFFF';
    ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : '#38BDF8';
    ctx.lineWidth = selected ? 2.6 : 2;
    ctx.fillRect(-half, -4, half * 2, 8);
    ctx.strokeRect(-half, -4, half * 2, 8);

    if (f.openRatio < 0.08) {
      // Closed double glazing center line
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(-half + 3, 0);
      ctx.lineTo(half - 3, 0);
      ctx.stroke();
    } else {
      // Casement leaves swung open by openRatio
      const swing = f.openRatio * 1.15;
      const leafLen = half * 0.86;
      ctx.strokeStyle = '#0EA5E9';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(-half, 0);
      ctx.lineTo(-half + Math.cos(swing) * leafLen, Math.sin(swing) * leafLen);
      ctx.moveTo(half, 0);
      ctx.lineTo(half - Math.cos(swing) * leafLen, Math.sin(swing) * leafLen);
      ctx.stroke();

      // Subtle animated airflow dots passing through open window
      if (windSpeed > 0.3) {
        const p = (simTime * 1.8) % 1;
        ctx.fillStyle = dark ? 'rgba(125, 211, 252, 0.75)' : 'rgba(2, 132, 199, 0.7)';
        for (let k = -1; k <= 1; k++) {
          ctx.beginPath();
          ctx.arc(k * half * 0.42, (p - 0.5) * 16, 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  ctx.restore();

  if (showPill && (selected || hovered)) {
    const state =
      f.openRatio < 0.08 ? 'Closed' : f.openRatio < 0.85 ? 'Cracked' : 'Open';
    drawPill(ctx, cx, cy - 18, `${f.label} · ${state}`, '#18181B', '#FFFFFF');
  }
}

function drawDoor(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  showPill = true,
  sideView = false
) {
  const cx = f.x * w;
  const cy = f.y * h;
  const len = f.width * w;
  const half = len * 0.5;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(f.angle);

  if (sideView) {
    // Architectural side-section doorway / closed door elevation (ZERO top-down 90deg swing arc!)
    const frameColor = selected ? '#FFD23F' : hovered ? '#C42C61' : dark ? '#CBD5E1' : '#475569';
    const leafColor = selected ? '#FFD23F' : hovered ? '#C42C61' : dark ? '#D97706' : '#92400E';

    // Top lintel & floor threshold frame caps
    ctx.fillStyle = dark ? '#1E293B' : '#FFFFFF';
    ctx.strokeStyle = frameColor;
    ctx.lineWidth = selected ? 2.2 : 1.7;
    ctx.fillRect(-half - 2, -6, 5, 12);
    ctx.strokeRect(-half - 2, -6, 5, 12);
    ctx.fillRect(half - 3, -6, 5, 12);
    ctx.strokeRect(half - 3, -6, 5, 12);

    if (f.openRatio < 0.08) {
      // Closed vertical wooden/slate door slab with subtle handle dots
      ctx.fillStyle = dark ? 'rgba(217, 119, 6, 0.34)' : 'rgba(146, 64, 14, 0.22)';
      ctx.strokeStyle = leafColor;
      ctx.lineWidth = 2;
      ctx.fillRect(-half + 3, -3.5, len - 6, 7);
      ctx.strokeRect(-half + 3, -3.5, len - 6, 7);

      // Subtle door handle dots on both faces
      ctx.fillStyle = selected ? '#FFD23F' : dark ? '#FDE68A' : '#78350F';
      ctx.beginPath();
      ctx.arc(half * 0.12, -5.2, 2, 0, Math.PI * 2);
      ctx.arc(half * 0.12, 5.2, 2, 0, Math.PI * 2);
      ctx.fill();
    } else if (f.openRatio < 0.85) {
      // Partially open doorway in section: retracted panel + clear center passage
      const stub = Math.max(5, len * (1 - f.openRatio) * 0.45);
      ctx.strokeStyle = dark ? 'rgba(203, 213, 225, 0.35)' : 'rgba(71, 85, 105, 0.32)';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(-half + 3, -4.5);
      ctx.lineTo(half - 3, -4.5);
      ctx.moveTo(-half + 3, 4.5);
      ctx.lineTo(half - 3, 4.5);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = dark ? 'rgba(217, 119, 6, 0.32)' : 'rgba(146, 64, 14, 0.24)';
      ctx.strokeStyle = leafColor;
      ctx.lineWidth = 1.8;
      ctx.fillRect(-half + 3, -3, stub, 6);
      ctx.strokeRect(-half + 3, -3, stub, 6);
      ctx.fillRect(half - 3 - stub, -3, stub, 6);
      ctx.strokeRect(half - 3 - stub, -3, stub, 6);
    } else {
      // Open passage frame: crisp subtle jamb lines leaving the doorway clear
      ctx.strokeStyle = dark ? 'rgba(203, 213, 225, 0.32)' : 'rgba(71, 85, 105, 0.28)';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(-half + 3, -4.5);
      ctx.lineTo(half - 3, -4.5);
      ctx.moveTo(-half + 3, 4.5);
      ctx.lineTo(half - 3, 4.5);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  } else {
    const openAngle = f.openRatio * (Math.PI * 0.48);

    // Subtle architectural swing arc (top-down floor plan)
    ctx.strokeStyle = dark ? 'rgba(251, 191, 36, 0.35)' : 'rgba(138, 79, 0, 0.32)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(-half, 0, len, 0, Math.PI * 0.48);
    ctx.stroke();
    ctx.setLineDash([]);

    // Hinge pivot
    ctx.fillStyle = selected ? '#FFD23F' : '#B45309';
    ctx.beginPath();
    ctx.arc(-half, 0, 3.2, 0, Math.PI * 2);
    ctx.fill();

    // Door leaf
    ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : dark ? '#F59E0B' : '#92400E';
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-half, 0);
    ctx.lineTo(-half + Math.cos(openAngle) * len, Math.sin(openAngle) * len);
    ctx.stroke();
  }

  ctx.restore();

  if (showPill && (selected || hovered)) {
    const state = f.openRatio < 0.08 ? 'Closed' : f.openRatio < 0.85 ? 'Ajar' : 'Open';
    drawPill(ctx, cx, cy - 18, `${f.label} · ${state}`, '#18181B', '#FFD23F');
  }
}

function drawAcUnit(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  simTime: number,
  showPill = true,
  units: UnitSystem = 'metric'
) {
  const cx = f.x * w;
  const cy = f.y * h;
  const span = Math.max(30, f.width * w);
  const swing = f.autoSwing && f.enabled ? Math.sin(simTime * 1.15 + f.id * 0.7) * 0.46 : 0;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(f.angle);

  // Live airflow louver cone preview when active
  if (f.enabled) {
    const coneColor =
      f.acMode === 'heat'
        ? 'rgba(249, 115, 22, 0.24)'
        : f.acMode === 'dry'
          ? 'rgba(139, 92, 246, 0.24)'
          : 'rgba(56, 189, 248, 0.24)';
    ctx.save();
    ctx.rotate(swing);
    ctx.fillStyle = coneColor;
    ctx.beginPath();
    ctx.moveTo(6, -span * 0.34);
    ctx.lineTo(36, -span * 0.62);
    ctx.lineTo(36, span * 0.62);
    ctx.lineTo(6, span * 0.34);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Sleek Dieter-Rams AC housing (long axis perpendicular to jet direction)
  const bw = 13;
  const bh = span;
  ctx.fillStyle = dark ? '#1E293B' : '#FFFFFF';
  ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : dark ? '#94A3B8' : '#2B1A10';
  ctx.lineWidth = selected ? 2.4 : 1.6;
  roundRect(ctx, -bw * 0.5, -bh * 0.5, bw, bh, 4);
  ctx.fill();
  ctx.stroke();

  // Mode status LED
  const led = !f.enabled
    ? '#94A3B8'
    : f.acMode === 'heat'
      ? '#F97316'
      : f.acMode === 'dry'
        ? '#A855F7'
        : f.acMode === 'fan'
          ? '#10B981'
          : '#0EA5E9';
  ctx.fillStyle = led;
  ctx.beginPath();
  ctx.arc(1.5, -bh * 0.28, 2.6, 0, Math.PI * 2);
  ctx.fill();

  // Rotation aim handle when selected
  if (selected) {
    ctx.strokeStyle = '#FFD23F';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(bw * 0.5, 0);
    ctx.lineTo(32, 0);
    ctx.stroke();
    ctx.fillStyle = '#FFD23F';
    ctx.strokeStyle = '#18181B';
    ctx.beginPath();
    ctx.arc(32, 0, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();

  if (showPill && (selected || hovered || f.enabled)) {
    const tLabel = formatTempShort(f.targetTemp, units);
    const modeTag =
      f.acMode === 'cool'
        ? tLabel
        : f.acMode === 'heat'
          ? `Heat ${tLabel}`
          : f.acMode === 'dry'
            ? 'Dry'
            : 'Fan';
    drawPill(
      ctx,
      cx,
      cy - 18,
      f.enabled ? `AC ${modeTag}` : 'AC Off',
      '#18181B',
      f.enabled ? '#7DD3FC' : '#94A3B8'
    );
  }
}

function drawHeater(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  showPill = true,
  sideView = false,
  simTime = 0,
  units: UnitSystem = 'metric'
) {
  const cx = f.x * w;
  const cy = f.y * h;
  const span = Math.max(26, f.width * w);

  ctx.save();
  ctx.translate(cx, cy);

  if (sideView) {
    const isHearth = f.targetTemp >= 80 || /hearth|fire|stove/i.test(f.label);

    if (isHearth) {
      // Side-section arched stone fireplace hearth with glowing ember bed & stylized flames
      const hw = Math.max(18, Math.min(30, span * 0.3));
      const hh = Math.max(18, Math.min(28, span * 0.28));

      if (f.enabled) {
        const grad = ctx.createRadialGradient(0, 2, 3, 0, -2, hw * 1.9);
        grad.addColorStop(0, 'rgba(251, 146, 60, 0.45)');
        grad.addColorStop(0.55, 'rgba(234, 88, 12, 0.16)');
        grad.addColorStop(1, 'rgba(234, 88, 12, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(0, -2, hw * 1.9, 0, Math.PI * 2);
        ctx.fill();
      }

      // Outer stone surround & arched mantle
      ctx.fillStyle = dark ? '#475569' : '#78716C';
      ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : dark ? '#94A3B8' : '#44403C';
      ctx.lineWidth = selected ? 2.4 : 1.5;
      ctx.beginPath();
      ctx.moveTo(-hw, hh * 0.55);
      ctx.lineTo(-hw, -hh * 0.15);
      ctx.quadraticCurveTo(-hw, -hh * 0.85, 0, -hh * 0.85);
      ctx.quadraticCurveTo(hw, -hh * 0.85, hw, -hh * 0.15);
      ctx.lineTo(hw, hh * 0.55);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Stone hearth plinth base
      ctx.fillStyle = dark ? '#334155' : '#57534E';
      roundRect(ctx, -hw - 3, hh * 0.46, (hw + 3) * 2, 5.5, 2);
      ctx.fill();
      ctx.stroke();

      // Recessed dark firebox arch cavity
      const iw = hw * 0.68;
      const ih = hh * 0.65;
      ctx.fillStyle = f.enabled ? '#2A120A' : '#1E293B';
      ctx.beginPath();
      ctx.moveTo(-iw, hh * 0.46);
      ctx.lineTo(-iw, -ih * 0.1);
      ctx.quadraticCurveTo(-iw, -ih * 0.88, 0, -ih * 0.88);
      ctx.quadraticCurveTo(iw, -ih * 0.88, iw, -ih * 0.1);
      ctx.lineTo(iw, hh * 0.46);
      ctx.closePath();
      ctx.fill();

      if (f.enabled) {
        // Glowing ember bed at base of firebox
        ctx.fillStyle = '#EA580C';
        ctx.beginPath();
        ctx.ellipse(0, hh * 0.38, iw * 0.78, 3.2, 0, 0, Math.PI * 2);
        ctx.fill();

        // Flickering stylized flame tongues
        const flick1 = Math.sin(simTime * 7.5 + f.id) * 2.2;
        const flick2 = Math.cos(simTime * 9.2 + f.id * 1.7) * 1.8;

        ctx.fillStyle = '#F97316';
        ctx.beginPath();
        ctx.moveTo(-iw * 0.52, hh * 0.38);
        ctx.quadraticCurveTo(-iw * 0.35, -ih * 0.15, -iw * 0.08 + flick1 * 0.4, -ih * 0.62);
        ctx.quadraticCurveTo(iw * 0.1, -ih * 0.2, iw * 0.28 + flick2 * 0.4, -ih * 0.44);
        ctx.quadraticCurveTo(iw * 0.52, -ih * 0.05, iw * 0.5, hh * 0.38);
        ctx.closePath();
        ctx.fill();

        // Bright golden flame core
        ctx.fillStyle = '#FDE047';
        ctx.beginPath();
        ctx.moveTo(-iw * 0.28, hh * 0.38);
        ctx.quadraticCurveTo(-iw * 0.12, 0, flick2 * 0.35, -ih * 0.34);
        ctx.quadraticCurveTo(iw * 0.22, 0, iw * 0.26, hh * 0.38);
        ctx.closePath();
        ctx.fill();
      }
    } else {
      // Crisp vertical wall-mounted finned radiator (mounted off the floor with wall brackets!)
      const rw = 14;
      const rh = Math.max(38, Math.min(54, span * 0.56));
      const cosA = Math.cos(f.angle);
      // Determine which side attaches to the wall: -1 = left wall, +1 = right wall
      const wallSide = Math.abs(cosA) > 0.15 ? (cosA > 0 ? -1 : 1) : f.x < 0.5 ? -1 : 1;

      // Subtle warm convective glow aura when on
      if (f.enabled) {
        const grad = ctx.createRadialGradient(-wallSide * 4, -rh * 0.1, 3, -wallSide * 4, -rh * 0.1, rh * 0.85);
        grad.addColorStop(0, 'rgba(249, 115, 22, 0.34)');
        grad.addColorStop(1, 'rgba(249, 115, 22, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(-wallSide * 4, -rh * 0.1, rh * 0.85, 0, Math.PI * 2);
        ctx.fill();
      }

      // Two tiny horizontal wall-mounting brackets connecting radiator to wall
      ctx.strokeStyle = dark ? '#94A3B8' : '#475569';
      ctx.lineWidth = 2.0;
      ctx.lineCap = 'round';
      for (const byFrac of [-0.3, 0.3]) {
        const by = rh * byFrac;
        ctx.beginPath();
        ctx.moveTo(wallSide * (rw * 0.5), by);
        ctx.lineTo(wallSide * (rw * 0.5 + 6), by);
        ctx.stroke();
      }

      // Vertical radiator outer body
      ctx.fillStyle = f.enabled ? '#EA580C' : dark ? '#475569' : '#CBD5E1';
      ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : f.enabled ? '#7C2D12' : '#475569';
      ctx.lineWidth = selected ? 2.4 : 1.4;
      roundRect(ctx, -rw * 0.5, -rh * 0.5, rw, rh, 3);
      ctx.fill();
      ctx.stroke();

      // 4 crisp vertical fin ribs inside the radiator body
      ctx.strokeStyle = f.enabled ? 'rgba(255, 237, 213, 0.78)' : 'rgba(255, 255, 255, 0.45)';
      ctx.lineWidth = 1.15;
      for (let i = 1; i <= 3; i++) {
        const fx = -rw * 0.5 + (rw * i) / 4;
        ctx.beginPath();
        ctx.moveTo(fx, -rh * 0.42);
        ctx.lineTo(fx, rh * 0.42);
        ctx.stroke();
      }

      // Tiny top/bottom manifold end-caps + thermostatic valve knob on room-facing top corner
      ctx.fillStyle = f.enabled ? '#FDBA74' : dark ? '#94A3B8' : '#64748B';
      ctx.beginPath();
      ctx.arc(-wallSide * (rw * 0.5 + 2.2), -rh * 0.36, 2.1, 0, Math.PI * 2);
      ctx.fill();

      // Subtle rising wavy convective shimmer lines above the vertical radiator
      if (f.enabled) {
        const drift = (simTime * 1.6) % 1;
        ctx.strokeStyle = dark ? 'rgba(253, 186, 116, 0.65)' : 'rgba(234, 88, 12, 0.55)';
        ctx.lineWidth = 1.25;
        ctx.lineCap = 'round';
        for (const sx of [-4, 0, 4]) {
          const yBot = -rh * 0.5 - 5 - drift * 4;
          const yTop = yBot - 15;
          const wave = Math.sin(simTime * 4 + sx) * 1.8;
          ctx.beginPath();
          ctx.moveTo(sx, yBot);
          ctx.bezierCurveTo(sx + wave, yBot - 5, sx - wave, yTop + 5, sx, yTop);
          ctx.stroke();
        }
      }
    }

    if (selected) {
      ctx.rotate(f.angle);
      ctx.strokeStyle = '#FFD23F';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(10, 0);
      ctx.lineTo(28, 0);
      ctx.stroke();
      ctx.fillStyle = '#FFD23F';
      ctx.strokeStyle = '#18181B';
      ctx.beginPath();
      ctx.arc(28, 0, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  } else {
    ctx.rotate(f.angle);

    // Subtle warm glow aura when on
    if (f.enabled) {
      const grad = ctx.createRadialGradient(8, 0, 2, 8, 0, span * 0.65);
      grad.addColorStop(0, 'rgba(249, 115, 22, 0.38)');
      grad.addColorStop(1, 'rgba(249, 115, 22, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(8, 0, span * 0.65, 0, Math.PI * 2);
      ctx.fill();
    }

    // Finned architectural radiator body (top-down floor plan)
    const bw = 11;
    ctx.fillStyle = f.enabled ? '#EA580C' : dark ? '#334155' : '#D6D3D1';
    ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : '#7C2D12';
    ctx.lineWidth = selected ? 2.4 : 1.4;
    roundRect(ctx, -bw * 0.5, -span * 0.5, bw, span, 3);
    ctx.fill();
    ctx.stroke();

    // Radiator fins
    ctx.strokeStyle = f.enabled ? 'rgba(255, 237, 213, 0.72)' : 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1.2;
    const fins = Math.max(4, Math.floor(span / 6));
    for (let i = 1; i < fins; i++) {
      const fy = -span * 0.5 + (span * i) / fins;
      ctx.beginPath();
      ctx.moveTo(-bw * 0.35, fy);
      ctx.lineTo(bw * 0.35, fy);
      ctx.stroke();
    }

    if (selected) {
      ctx.strokeStyle = '#FFD23F';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(bw * 0.5, 0);
      ctx.lineTo(28, 0);
      ctx.stroke();
      ctx.fillStyle = '#FFD23F';
      ctx.strokeStyle = '#18181B';
      ctx.beginPath();
      ctx.arc(28, 0, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  ctx.restore();

  if (showPill && (selected || hovered)) {
    drawPill(
      ctx,
      cx,
      cy - (sideView ? 30 : 18),
      f.enabled ? `${f.label} ${formatTempShort(f.targetTemp, units)}` : `${f.label} Off`,
      '#18181B',
      '#FDBA74'
    );
  }
}

function drawHumidifier(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  simTime: number,
  showPill = true
) {
  const cx = f.x * w;
  const cy = f.y * h;

  ctx.save();
  ctx.translate(cx, cy);

  if (f.enabled) {
    const rPulse = 10 + ((simTime * 18) % 16);
    const aPulse = Math.max(0, 1 - (rPulse - 10) / 16) * 0.55;
    ctx.strokeStyle = `rgba(56, 189, 248, ${aPulse.toFixed(2)})`;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(0, 0, rPulse, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.fillStyle = f.enabled ? '#0284C7' : dark ? '#334155' : '#E2E8F0';
  ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : '#FFFFFF';
  ctx.lineWidth = selected ? 2.4 : 1.8;
  ctx.beginPath();
  ctx.arc(0, 0, 9.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Droplet icon inside
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.moveTo(0, -4.5);
  ctx.quadraticCurveTo(4, 1, 0, 4.5);
  ctx.quadraticCurveTo(-4, 1, 0, -4.5);
  ctx.fill();

  ctx.restore();

  if (showPill && (selected || hovered)) {
    drawPill(
      ctx,
      cx,
      cy - 18,
      f.enabled ? `${f.label} · On` : `${f.label} · Off`,
      '#18181B',
      '#BAE6FD'
    );
  }
}

function drawExhaustFan(
  ctx: CanvasRenderingContext2D,
  f: Fixture,
  w: number,
  h: number,
  selected: boolean,
  hovered: boolean,
  dark: boolean,
  simTime: number,
  showPill = true
) {
  const cx = f.x * w;
  const cy = f.y * h;

  ctx.save();
  ctx.translate(cx, cy);

  ctx.fillStyle = dark ? '#1E293B' : '#FFFFFF';
  ctx.strokeStyle = selected ? '#FFD23F' : hovered ? '#C42C61' : '#64748B';
  ctx.lineWidth = selected ? 2.4 : 1.8;
  ctx.beginPath();
  ctx.arc(0, 0, 11, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Spinning blades
  ctx.save();
  ctx.rotate(f.enabled ? simTime * (4 + f.power * 2.5) : 0);
  ctx.fillStyle = f.enabled ? '#10B981' : '#94A3B8';
  for (let i = 0; i < 4; i++) {
    ctx.rotate(Math.PI * 0.5);
    ctx.beginPath();
    ctx.ellipse(4.2, 0, 4.2, 1.8, 0.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Direction indicator tick
  ctx.rotate(f.angle);
  ctx.strokeStyle = f.enabled ? '#10B981' : '#94A3B8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(11, 0);
  ctx.lineTo(18, 0);
  ctx.stroke();

  ctx.restore();

  if (showPill && (selected || hovered)) {
    drawPill(
      ctx,
      cx,
      cy - 20,
      f.enabled ? `${f.label} · On` : `${f.label} · Off`,
      '#18181B',
      '#6EE7B7'
    );
  }
}

function drawProbePin(
  ctx: CanvasRenderingContext2D,
  probe: SensorProbe,
  sample: PointSample | undefined,
  w: number,
  h: number,
  dark: boolean,
  pillScale = 1,
  units: UnitSystem = 'metric',
  windTunnel = false
) {
  const px = probe.x * w;
  const py = probe.y * h;

  ctx.save();
  // Crosshair dot
  ctx.fillStyle = '#FFD23F';
  ctx.strokeStyle = '#18181B';
  ctx.lineWidth = 1.6 * Math.min(pillScale, 1.8);
  ctx.beginPath();
  ctx.arc(px, py, 4.5 * Math.min(pillScale, 1.6), 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  if (sample) {
    let text: string;
    if (windTunnel) {
      text = `${probe.label} · ${formatSpeed(sample.speed, units, 1)}`;
    } else {
      const tempStr =
        units === 'imperial'
          ? formatTempShort(sample.temp, 'imperial')
          : formatTemp(sample.temp, 'metric', 1).replace('C', '');
      text = `${probe.label} ${tempStr} · ${Math.round(sample.rh)}%`;
    }
    drawPill(
      ctx,
      px,
      py - 16 * pillScale,
      text,
      dark ? 'rgba(15, 23, 42, 0.88)' : 'rgba(24, 24, 27, 0.9)',
      '#FFFFFF',
      pillScale
    );
  }
  ctx.restore();
}

function drawHoverReticle(
  ctx: CanvasRenderingContext2D,
  px: number,
  py: number,
  sample: PointSample,
  dark: boolean
) {
  ctx.save();
  ctx.translate(px, py);

  // Subtle target ring
  ctx.strokeStyle = dark ? 'rgba(255,255,255,0.65)' : 'rgba(24,24,27,0.55)';
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.arc(0, 0, 12, 0, Math.PI * 2);
  ctx.stroke();

  // Live wind vector arrow scaled by local speed
  if (sample.speed > 0.05) {
    const ang = Math.atan2(sample.v, sample.u);
    const len = Math.min(28, 10 + sample.speed * 5.5);
    ctx.rotate(ang);
    ctx.strokeStyle = '#FFD23F';
    ctx.lineWidth = 2.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-len * 0.35, 0);
    ctx.lineTo(len * 0.65, 0);
    ctx.moveTo(len * 0.65 - 5, -4);
    ctx.lineTo(len * 0.65, 0);
    ctx.lineTo(len * 0.65 - 5, 4);
    ctx.stroke();
  }
  ctx.restore();
}

function drawPill(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  text: string,
  bg: string,
  fg: string,
  scale = 1
) {
  ctx.save();
  const s = Math.max(0.5, Math.min(3.5, scale));
  ctx.font = `600 ${(10.5 * s).toFixed(1)}px ui-rounded, "SF Pro Rounded", system-ui, sans-serif`;
  const metrics = ctx.measureText(text);
  const padX = 7 * s;
  const bw = metrics.width + padX * 2;
  const bh = 18 * s;
  const rx = cx - bw * 0.5;
  const ry = cy - bh * 0.5;

  ctx.fillStyle = bg;
  roundRect(ctx, rx, ry, bw, bh, 9 * s);
  ctx.fill();

  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, cx, cy + 0.5 * s);
  ctx.restore();
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawRoadSurfaceCue(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  solidGroundY: number,
  rollingRoad: boolean,
  groundSpeedMs: number,
  simTime: number,
  domainWidthM: number,
  darkField: boolean,
  reducedMotion: boolean
) {
  const gy = solidGroundY * h;
  const bandH = Math.max(8, Math.min(20, (1 - solidGroundY) * h * 0.32));
  const halo = darkField ? 'rgba(9, 12, 17, 0.82)' : 'rgba(255, 255, 255, 0.86)';
  const lineInk = darkField ? 'rgba(248, 250, 252, 0.72)' : 'rgba(43, 26, 16, 0.68)';
  const dashInk = rollingRoad
    ? darkField
      ? 'rgba(255, 210, 63, 0.88)'
      : 'rgba(196, 44, 97, 0.82)'
    : 'rgba(226, 232, 240, 0.58)';

  ctx.save();
  ctx.lineCap = 'round';

  // Top road contact line with subtle halo
  ctx.beginPath();
  ctx.moveTo(0, gy);
  ctx.lineTo(w, gy);
  ctx.strokeStyle = halo;
  ctx.lineWidth = 3.5;
  ctx.stroke();
  ctx.strokeStyle = lineInk;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  const spacing = Math.max(28, w * 0.065);
  const pxPerMeter = w / Math.max(domainWidthM, 1);
  const offset =
    rollingRoad && !reducedMotion
      ? (((simTime * groundSpeedMs * pxPerMeter) % spacing) + spacing) % spacing
      : 0;

  if (rollingRoad) {
    // Moving rolling-road belt dashes + chevrons along the ground slab
    const dashLen = Math.min(18, spacing * 0.34);
    const ty = gy + bandH * 0.55;
    ctx.beginPath();
    for (let x = -spacing + offset; x < w + spacing; x += spacing) {
      ctx.moveTo(x, ty);
      ctx.lineTo(x + dashLen, ty);
      // Small directional chevron indicating moving belt direction
      const dir = groundSpeedMs >= 0 ? 1 : -1;
      const tipX = dir > 0 ? x + dashLen : x;
      ctx.moveTo(tipX - dir * 3.5, ty - 2.6);
      ctx.lineTo(tipX, ty);
      ctx.lineTo(tipX - dir * 3.5, ty + 2.6);
    }
    ctx.strokeStyle = halo;
    ctx.lineWidth = 3.6;
    ctx.stroke();
    ctx.strokeStyle = dashInk;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  } else {
    // Stationary fixed-ground diagonal hatch marks (high contrast over the dark solid ground slab)
    const hatchStep = Math.max(15, w * 0.028);
    ctx.beginPath();
    for (let x = 0; x < w + hatchStep; x += hatchStep) {
      ctx.moveTo(x, gy + 2);
      ctx.lineTo(x - 7, gy + bandH * 0.86);
    }
    ctx.strokeStyle = dashInk;
    ctx.lineWidth = 1.45;
    ctx.stroke();
  }
  ctx.restore();
}

function drawVehicleWheels(
  ctx: CanvasRenderingContext2D,
  wheels: WheelAnchor[],
  w: number,
  h: number,
  rollingRoad: boolean,
  groundSpeedMs: number,
  simTime: number,
  domainWidthM: number,
  darkField: boolean,
  reducedMotion: boolean
) {
  const aspect = w / Math.max(h, 1);
  const halo = darkField ? 'rgba(9, 12, 17, 0.85)' : 'rgba(255, 255, 255, 0.88)';
  const tireOuter = darkField ? '#F8FAFC' : '#2B1A10';
  const tireFill = darkField ? 'rgba(15, 23, 42, 0.92)' : 'rgba(43, 26, 16, 0.9)';
  const rimStroke = darkField ? '#E2E8F0' : '#F8FAFC';
  const hubAccent = rollingRoad ? '#FFD23F' : '#94A3B8';

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const wh of wheels) {
    const cx = wh.cx * w;
    const cy = wh.cy * h;
    const rOuter = Math.max(8, wh.r * h);
    const rRim = rOuter * 0.58;
    const rHub = Math.max(2.2, rOuter * 0.16);
    const angle = rollingRoad
      ? computeWheelAngle(simTime, groundSpeedMs, domainWidthM, wh.r, aspect, reducedMotion)
      : 0;

    ctx.save();
    ctx.translate(cx, cy);

    // Outer tire halo + crisp rubber ring
    ctx.beginPath();
    ctx.arc(0, 0, rOuter, 0, Math.PI * 2);
    ctx.fillStyle = tireFill;
    ctx.fill();
    ctx.strokeStyle = halo;
    ctx.lineWidth = 3.2;
    ctx.stroke();
    ctx.strokeStyle = tireOuter;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Inner alloy rim ring
    ctx.beginPath();
    ctx.arc(0, 0, rRim, 0, Math.PI * 2);
    ctx.strokeStyle = rimStroke;
    ctx.lineWidth = Math.max(1.3, rOuter * 0.085);
    ctx.stroke();

    // 5 crisp rotating spokes (plus 1 bright index spoke so spin vs stationary is unmistakable!)
    ctx.save();
    ctx.rotate(angle);
    for (let i = 0; i < 5; i++) {
      const a = (i * Math.PI * 2) / 5;
      const sx = Math.cos(a);
      const sy = Math.sin(a);
      ctx.beginPath();
      ctx.moveTo(sx * rHub, sy * rHub);
      ctx.lineTo(sx * (rRim - 0.8), sy * (rRim - 0.8));
      ctx.strokeStyle = i === 0 ? hubAccent : rimStroke;
      ctx.lineWidth = i === 0 ? Math.max(2.0, rOuter * 0.11) : Math.max(1.3, rOuter * 0.075);
      ctx.stroke();
    }
    // Subtle tire sidewall rotation tick near outer tread
    ctx.beginPath();
    ctx.arc(0, 0, (rOuter + rRim) * 0.5, -0.22, 0.22);
    ctx.strokeStyle = hubAccent;
    ctx.lineWidth = Math.max(1.4, rOuter * 0.07);
    ctx.stroke();
    ctx.restore();

    // Center hub cap
    ctx.beginPath();
    ctx.arc(0, 0, rHub, 0, Math.PI * 2);
    ctx.fillStyle = hubAccent;
    ctx.fill();
    ctx.strokeStyle = '#18181B';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.restore();
  }
  ctx.restore();
}

function drawAeroForceVector(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  stats: SimStats,
  anchor: ForceAnchor,
  darkField: boolean,
  compact: boolean
) {
  const scale = compact ? 0.78 : 1;
  // Clamp origin well clear of top-left HUD, top-right badge, and bottom bars
  const minX = compact ? 64 : 110;
  const maxX = w - (compact ? 74 : 120);
  const minY = compact ? 48 : 74;
  const maxY = h - (compact ? 46 : 76);
  const ox = Math.max(minX, Math.min(maxX, anchor.x * w));
  const oy = Math.max(minY, Math.min(maxY, anchor.y * h));

  const cd = Number.isFinite(stats.cd) ? stats.cd : 0;
  const cl = Number.isFinite(stats.cl) ? stats.cl : 0;
  const liftState = liftDirectionLabel(cl);

  const halo = darkField ? 'rgba(9, 12, 17, 0.90)' : 'rgba(255, 255, 255, 0.92)';
  const dragColor = darkField ? '#FBBF24' : '#B45309';
  const liftColor =
    liftState === 'Lift'
      ? darkField
        ? '#FB7185'
        : '#BE123C'
      : liftState === 'Downforce'
        ? darkField
          ? '#38BDF8'
          : '#0369A1'
        : darkField
          ? '#CBD5E1'
          : '#475569';

  const maxFyLen = (compact ? 26 : 40) * scale;
  const minFyLen = (compact ? 14 : 20) * scale;
  const fyMag =
    liftState === 'Neutral'
      ? 0
      : Math.min(maxFyLen, minFyLen + Math.min(1.5, Math.abs(cl)) * (maxFyLen - minFyLen) * 0.7);
  const fyDir = liftState === 'Lift' ? -1 : 1; // screen -y = up (Lift), +y = down (Downforce)

  const maxFxLen = (compact ? 30 : 48) * scale;
  const fxLen = Math.min(maxFxLen, (14 + Math.min(2.0, Math.abs(cd)) * 16) * scale);

  const drawHaloArrow = (
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    color: string,
    lineWidth: number
  ) => {
    const ang = Math.atan2(y1 - y0, x1 - x0);
    const head = (compact ? 6.5 : 8.5) * scale;
    const drawPath = () => {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.moveTo(x1 - Math.cos(ang - 0.52) * head, y1 - Math.sin(ang - 0.52) * head);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1 - Math.cos(ang + 0.52) * head, y1 - Math.sin(ang + 0.52) * head);
    };
    drawPath();
    ctx.strokeStyle = halo;
    ctx.lineWidth = lineWidth + 3.2;
    ctx.stroke();
    drawPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  };

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Horizontal drag vector F_x (streamwise right)
  if (Math.abs(cd) > 0.005) {
    drawHaloArrow(ox, oy, ox + fxLen, oy, dragColor, 2.5 * scale);
  }

  // Vertical stability vector F_y (Lift UP / Downforce DOWN)
  if (liftState !== 'Neutral') {
    drawHaloArrow(ox, oy, ox, oy + fyDir * fyMag, liftColor, 3.0 * scale);
  }

  // Anchor node dot
  ctx.beginPath();
  ctx.arc(ox, oy, 3.6 * scale, 0, Math.PI * 2);
  ctx.fillStyle = '#FFD23F';
  ctx.fill();
  ctx.strokeStyle = '#18181B';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Crisp haloed labels (readable over Light, Tunnel & Thermal IR without hover)
  const fontSize = Math.round(10.5 * scale);
  ctx.font = `700 ${fontSize}px ui-rounded, "SF Pro Rounded", system-ui, sans-serif`;
  ctx.textBaseline = 'middle';

  const drawHaloText = (text: string, tx: number, ty: number, color: string, align: CanvasTextAlign) => {
    const padX = compact ? 42 : 58;
    const cx = Math.max(padX, Math.min(w - padX, tx));
    const cy = Math.max(22, Math.min(h - 22, ty));
    ctx.textAlign = align;
    ctx.strokeStyle = halo;
    ctx.lineWidth = 3.8;
    ctx.strokeText(text, cx, cy);
    ctx.fillStyle = color;
    ctx.fillText(text, cx, cy);
  };

  const liftText =
    liftState === 'Neutral'
      ? `NET Cl ${formatAeroCoeff(cl, true)}`
      : `${liftState.toUpperCase()} ${formatAeroCoeff(cl, true)}`;
  const liftLabelY =
    liftState === 'Lift'
      ? oy - fyMag - 11 * scale
      : liftState === 'Downforce'
        ? oy + fyMag + 12 * scale
        : oy - 14 * scale;
  drawHaloText(liftText, ox, liftLabelY, liftColor, 'center');

  if (Math.abs(cd) > 0.005) {
    drawHaloText(`Cd ${formatAeroCoeff(cd)}`, ox + fxLen + 7 * scale, oy, dragColor, 'left');
  }

  ctx.restore();
}
