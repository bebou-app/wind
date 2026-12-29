//! Reusable CFD test fixtures, analytical aerodynamic geometry rasterizers,
//! channel-gap measurement helpers, and numerical health assertions for `wind-engine`.
#![allow(dead_code)]

use std::f32::consts::FRAC_PI_2;
use std::time::Instant;

use wind_engine::fixtures::{AcMode, Fixture, FixtureKind};
use wind_engine::fluid::FluidSolver;

/// Build a canonical closed rectangular box room on normalized walls `[0.15..0.85] x [0.18..0.82]`.
pub fn build_box_room(solver: &mut FluidSolver) {
    solver.clear_walls();
    solver.paint_wall_segment(0.15, 0.18, 0.85, 0.18, 1.5, true);
    solver.paint_wall_segment(0.85, 0.18, 0.85, 0.82, 1.5, true);
    solver.paint_wall_segment(0.85, 0.82, 0.15, 0.82, 1.5, true);
    solver.paint_wall_segment(0.15, 0.82, 0.15, 0.18, 1.5, true);
}

/// Build a deterministic Haussmann-style 3-room cross-ventilation + Split AC indoor baseline scene.
pub fn build_haussmann_baseline(nx: usize, ny: usize) -> FluidSolver {
    let mut s = FluidSolver::new(nx, ny);
    s.clear_walls();
    for &(x0, y0, x1, y1, r) in &[
        (0.10, 0.13, 0.90, 0.13, 1.7),
        (0.90, 0.13, 0.90, 0.87, 1.7),
        (0.90, 0.87, 0.10, 0.87, 1.7),
        (0.10, 0.87, 0.10, 0.13, 1.7),
        (0.48, 0.13, 0.48, 0.87, 1.4),
        (0.48, 0.54, 0.90, 0.54, 1.4),
        (0.71, 0.54, 0.71, 0.87, 1.3),
    ] {
        s.paint_wall_segment(x0, y0, x1, y1, r, true);
    }
    s.env.domain_width_m = 14.0;
    s.env.outdoor_temp = 31.0;
    s.env.outdoor_rh = 60.0;
    s.env.wind_speed = 2.8;
    s.env.wind_angle = 0.18;
    s.env.vorticity = 1.75;
    s.env.insulation = 0.78;
    s.env.gravity_mode = false;
    s.env.thermal_speed = 1.15;

    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Window,
            x: 0.10,
            y: 0.35,
            width: 0.15,
            height: 0.03,
            angle: FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 20.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::Window,
            x: 0.90,
            y: 0.33,
            width: 0.15,
            height: 0.03,
            angle: FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 20.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 3,
            kind: FixtureKind::Door,
            x: 0.48,
            y: 0.34,
            width: 0.10,
            height: 0.03,
            angle: FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 20.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 4,
            kind: FixtureKind::Ac,
            x: 0.24,
            y: 0.18,
            width: 0.075,
            height: 0.03,
            angle: 1.15,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 18.0,
            power: 3.6,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
    ]);
    s.reset_fields(26.5, 58.0);
    s
}

/// Build a deterministic winter radiant room baseline (cold outdoor glass + floor heat + radiator).
pub fn build_winter_radiant_baseline(nx: usize, ny: usize) -> FluidSolver {
    let mut s = FluidSolver::new(nx, ny);
    build_box_room(&mut s);
    s.env.domain_width_m = 10.0;
    s.env.outdoor_temp = -3.0;
    s.env.outdoor_rh = 76.0;
    s.env.wind_speed = 3.5;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 1.6;
    s.env.insulation = 0.72;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 1.25;

    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Window,
            x: 0.15,
            y: 0.48,
            width: 0.22,
            height: 0.03,
            angle: FRAC_PI_2,
            enabled: true,
            open_ratio: 0.0,
            target_temp: 20.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::Heater,
            x: 0.18,
            y: 0.74,
            width: 0.08,
            height: 0.03,
            angle: 0.0,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 52.0,
            power: 1.5,
            ac_mode: AcMode::Heat,
            auto_swing: false,
        },
        Fixture {
            id: 3,
            kind: FixtureKind::FloorHeat,
            x: 0.52,
            y: 0.78,
            width: 0.52,
            height: 0.06,
            angle: 0.0,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 29.0,
            power: 1.1,
            ac_mode: AcMode::Heat,
            auto_swing: false,
        },
    ]);
    s.reset_fields(15.0, 64.0);
    s
}

/// Rasterize a solid circular bluff cylinder mask with exact vertical frontal height `2 * radius_cells`.
pub fn rasterize_cylinder_mask(
    nx: usize,
    ny: usize,
    cx: f32,
    cy: f32,
    radius_cells: f32,
) -> Vec<u8> {
    let mut mask = vec![0u8; nx * ny];
    let r2 = radius_cells * radius_cells;
    for y in 2..ny.saturating_sub(2) {
        let dy = (y as f32 + 0.5) - cy;
        for x in 2..nx.saturating_sub(2) {
            let dx = (x as f32 + 0.5) - cx;
            if dx * dx + dy * dy <= r2 {
                mask[y * nx + x] = 1;
            }
        }
    }
    mask
}

/// Rasterize a symmetric streamlined teardrop (NACA 00xx-like body) facing `-x` (incoming `+x` wind),
/// with exact maximum vertical frontal height `max_height_cells` matching a cylinder of diameter `max_height_cells`.
pub fn rasterize_teardrop_mask(
    nx: usize,
    ny: usize,
    x_nose: f32,
    cy: f32,
    chord_cells: f32,
    max_height_cells: f32,
) -> Vec<u8> {
    let mut mask = vec![0u8; nx * ny];
    let half_max = 0.5 * max_height_cells;
    // Standard NACA 4-digit thickness distribution normalized to max half-thickness = 1.0 at x/c ~ 0.30
    // y_t(u) = 5 * (0.2969*sqrt(u) - 0.1260*u - 0.3516*u^2 + 0.2843*u^3 - 0.1015*u^4) has peak = 0.5 at u ~ 0.30
    for y in 2..ny.saturating_sub(2) {
        let dy = ((y as f32 + 0.5) - cy).abs();
        for x in 2..nx.saturating_sub(2) {
            let u = ((x as f32 + 0.5) - x_nose) / chord_cells;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let yt_unit = 10.0
                * (0.2969 * u.sqrt()
                    - 0.1260 * u
                    - 0.3516 * u * u
                    + 0.2843 * u * u * u
                    - 0.1015 * u * u * u * u);
            let half_h = (yt_unit * half_max).max(0.0);
            if dy <= half_h {
                mask[y * nx + x] = 1;
            }
        }
    }
    mask
}

/// Rasterize a cambered NACA 4-digit airfoil mask (screen coordinates: `+x` right, `+y` down).
///
/// - `max_camber`: `m` in chord fraction (e.g. `0.06` for strong cambered wing)
/// - `camber_pos`: `p` in chord fraction (e.g. `0.40`)
/// - `thickness_ratio`: `t` in chord fraction (e.g. `0.15`)
/// - `aoa_rad`: positive angle of attack pitches leading edge UP (`-y`) relative to `+x` wind,
///   generating aerodynamic upward lift (`Cl > 0`, `F_y_up > 0`).
/// - `inverted`: when true, flips camber downward and pitches leading edge DOWN for a rear wing
///   producing downforce (`Cl < 0`).
#[allow(clippy::too_many_arguments)]
pub fn rasterize_airfoil_mask(
    nx: usize,
    ny: usize,
    cx: f32,
    cy: f32,
    chord_cells: f32,
    max_camber: f32,
    camber_pos: f32,
    thickness_ratio: f32,
    aoa_rad: f32,
    inverted: bool,
) -> Vec<u8> {
    let mut mask = vec![0u8; nx * ny];
    // Rotate world point into airfoil local frame where +lx runs nose->tail and +ly points UP (-screen_y).
    // For positive AoA (nose up, tail down in +x flow): local frame is rotated clockwise by aoa_rad
    // in screen coords, i.e., nose at (-c/2, -y_up), tail at (+c/2, +y_down).
    let sign = if inverted { -1.0f32 } else { 1.0f32 };
    let alpha = sign * aoa_rad;
    let cos_a = alpha.cos();
    let sin_a = alpha.sin();

    for y in 2..ny.saturating_sub(2) {
        let dy_up = cy - (y as f32 + 0.5); // +upward
        for x in 2..nx.saturating_sub(2) {
            let dx = (x as f32 + 0.5) - cx;
            // Transform into chord frame: nose at u=0, tail at u=1, +ly_up perpendicular above chord
            let lx = dx * cos_a - dy_up * sin_a;
            let ly_up = dx * sin_a + dy_up * cos_a;
            let u = (lx / chord_cells) + 0.5;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let yc = if u < camber_pos {
                (max_camber / (camber_pos * camber_pos)) * (2.0 * camber_pos * u - u * u)
            } else {
                let om = 1.0 - camber_pos;
                (max_camber / (om * om)) * ((1.0 - 2.0 * camber_pos) + 2.0 * camber_pos * u - u * u)
            };
            let yt = 5.0
                * thickness_ratio
                * (0.2969 * u.sqrt()
                    - 0.1260 * u
                    - 0.3516 * u * u
                    + 0.2843 * u * u * u
                    - 0.1015 * u * u * u * u);
            let yc_signed = sign * yc * chord_cells;
            let half_t = yt * chord_cells;
            if (ly_up - yc_signed).abs() <= half_t {
                mask[y * nx + x] = 1;
            }
        }
    }
    mask
}

/// Measure projected vertical frontal height (in grid cells) of a solid mask (excluding ground/ceiling slabs
/// outside `[y_min..y_max)`).
pub fn measure_frontal_height_cells(
    mask: &[u8],
    nx: usize,
    y_min: usize,
    y_max: usize,
) -> usize {
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    for y in y_min..y_max {
        let row = y * nx;
        let has_solid = (0..nx).any(|x| mask[row + x] == 1);
        if has_solid {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    if min_y <= max_y {
        max_y - min_y + 1
    } else {
        0
    }
}

/// Measure the vertical open-air cell gap between an upper solid body and lower solid body
/// at column `x`, searching within `y_search_min..y_search_max`.
/// Returns `Some(gap_cells)` if both an upper solid and a lower solid exist with open air between them,
/// or `Some(0)` if bridged solidly, or `None` if no stacked pair exists at `x`.
pub fn measure_vertical_gap_at_col(
    mask: &[u8],
    nx: usize,
    x: usize,
    y_search_min: usize,
    y_search_max: usize,
) -> Option<usize> {
    let mut in_upper = false;
    let mut upper_end: Option<usize> = None;
    for y in y_search_min..y_search_max {
        let s = mask[y * nx + x] == 1;
        if s && !in_upper && upper_end.is_none() {
            in_upper = true;
        } else if !s && in_upper {
            in_upper = false;
            upper_end = Some(y);
        } else if s && upper_end.is_some() {
            return Some(y - upper_end.unwrap());
        }
    }
    if in_upper {
        // Single unbroken solid block through search window -> bridged!
        Some(0)
    } else {
        None
    }
}

/// Build an in-memory RGBA sprite matching the exact pixel dimensions and crossbar geometry
/// of `roofbox_forward.png` / `roofbox_backwards.png` (`2353x986`, central gap `y=236..268` = 32px / 3.2%,
/// front crossbar foot `x=1293..1331`, rear crossbar foot `x=1663..1717`).
/// Scales cleanly by integer divisor `scale_div` (e.g. `1` = full 2353x986, `2` = 1176x493).
pub fn build_roofbox_reference_rgba(scale_div: usize, backwards: bool) -> (Vec<u8>, usize, usize) {
    let div = scale_div.max(1);
    let w = 2353 / div;
    let h = 986 / div;
    let mut rgba = vec![0u8; w * h * 4];

    let mut fill_rect = |x0: usize, y0: usize, x1: usize, y1: usize| {
        let x0 = x0.min(w);
        let x1 = x1.min(w);
        let y0 = y0.min(h);
        let y1 = y1.min(h);
        for y in y0..y1 {
            let row = y * w;
            for x in x0..x1 {
                let o = (row + x) * 4;
                rgba[o] = 40;
                rgba[o + 1] = 48;
                rgba[o + 2] = 62;
                rgba[o + 3] = 255;
            }
        }
    };

    // Car body + greenhouse (lower body below roof_top = 268)
    // Hood (x: 40..660, y: 510..960), cabin/greenhouse (x: 660..2260, y: 268..960)
    fill_rect(40 / div, 510 / div, 660 / div, 960 / div);
    fill_rect(660 / div, 268 / div, 2260 / div, 960 / div);
    // Sloped windshield fill (x: 560..860)
    for x in (560 / div)..(860 / div) {
        let frac = (x - 560 / div) as f32 / ((300 / div).max(1) as f32);
        let y_top = ((510.0 - frac * (510.0 - 268.0)) / div as f32).round() as usize;
        fill_rect(x, y_top, x + 1, 960 / div);
    }

    // Roofbox sitting above gap (box_bot = 236, central gap = 236..268 = 32px)
    // Tapered either forward (slim nose left, tall rear right) or backwards (tall blunt nose left)
    let bx0 = 860 / div;
    let bx1 = 2060 / div;
    let by_bot = 236 / div;
    let by_tall = 24 / div;
    let by_slim = 115 / div;
    for x in bx0..bx1 {
        let u = (x - bx0) as f32 / ((bx1 - bx0).max(1) as f32);
        let profile = if backwards {
            // Blunt tall front, tapered tail
            let t = (1.0 - u).powf(0.45);
            by_slim as f32 - t * (by_slim - by_tall) as f32
        } else {
            // Slim aerodynamic front, tall rear
            let t = u.powf(0.45);
            by_slim as f32 - t * (by_slim - by_tall) as f32
        };
        let y_top = (profile.round() as usize).min(by_bot.saturating_sub(2));
        fill_rect(x, y_top, x + 1, by_bot);
    }

    // Two solid crossbar mounting feet bridging roof_top (268) <-> box_bot (236):
    // Front foot: x=1293..1331 (39px), Rear foot: x=1663..1717 (55px)
    fill_rect(1293 / div, 232 / div, 1332 / div, 274 / div);
    fill_rect(1663 / div, 232 / div, 1718 / div, 274 / div);

    (rgba, w, h)
}

/// Assert every solver field, GPU buffer, and telemetry entry is finite (no NaN/Inf).
pub fn assert_all_fields_finite(solver: &FluidSolver, context: &str) {
    assert!(
        solver.u.iter().all(|v| v.is_finite()),
        "{context}: non-finite u"
    );
    assert!(
        solver.v.iter().all(|v| v.is_finite()),
        "{context}: non-finite v"
    );
    assert!(
        solver.p.iter().all(|v| v.is_finite()),
        "{context}: non-finite p"
    );
    assert!(
        solver.temp.iter().all(|v| v.is_finite()),
        "{context}: non-finite temp"
    );
    assert!(
        solver.hum_w.iter().all(|v| v.is_finite()),
        "{context}: non-finite hum_w"
    );
    assert!(
        solver.smoke.iter().all(|v| v.is_finite()),
        "{context}: non-finite smoke"
    );
    assert!(
        solver.gpu_field_a.iter().all(|v| v.is_finite()),
        "{context}: non-finite gpu_field_a"
    );
    assert!(
        solver.gpu_field_b.iter().all(|v| v.is_finite()),
        "{context}: non-finite gpu_field_b"
    );
    assert!(
        solver.gpu_field_c.iter().all(|v| v.is_finite()),
        "{context}: non-finite gpu_field_c"
    );
    assert!(
        solver.stats_buf.iter().all(|v| v.is_finite()),
        "{context}: non-finite stats_buf"
    );
}

/// Measure average milliseconds per `FluidSolver::step(1.0 / 60.0)` over `steps` iterations.
pub fn measure_step_ms(solver: &mut FluidSolver, steps: usize) -> f64 {
    let t0 = Instant::now();
    for _ in 0..steps {
        solver.step(1.0 / 60.0);
    }
    t0.elapsed().as_secs_f64() * 1000.0 / (steps.max(1) as f64)
}
