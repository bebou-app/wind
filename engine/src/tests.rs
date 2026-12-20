//! Physics, psychrometrics, and floorplan vectorizer invariants.

use crate::fixtures::{AcMode, Fixture, FixtureKind};
use crate::fluid::FluidSolver;
use crate::plan::{vectorize_floorplan, ImportParams};
use crate::psychro::{
    condensation_risk, dew_point_c, humidity_ratio_from_rh, rh_from_humidity_ratio,
};

fn build_box_room(solver: &mut FluidSolver) {
    solver.clear_walls();
    // Outer rectangle: x in [0.15, 0.85], y in [0.18, 0.82]
    solver.paint_wall_segment(0.15, 0.18, 0.85, 0.18, 1.5, true);
    solver.paint_wall_segment(0.85, 0.18, 0.85, 0.82, 1.5, true);
    solver.paint_wall_segment(0.85, 0.82, 0.15, 0.82, 1.5, true);
    solver.paint_wall_segment(0.15, 0.82, 0.15, 0.18, 1.5, true);
}

#[test]
fn psychrometrics_roundtrip_and_heating_drops_rh() {
    let w = humidity_ratio_from_rh(20.0, 60.0);
    let rh = rh_from_humidity_ratio(20.0, w);
    assert!((rh - 60.0).abs() < 0.25, "expected ~60% RH, got {rh}");

    // Heating air at constant absolute humidity must lower relative humidity
    let rh_hot = rh_from_humidity_ratio(30.0, w);
    assert!(rh_hot < 35.0, "heating 20C/60% to 30C should drop RH below 35%, got {rh_hot}");

    // Cooling air toward dew point raises RH toward 100%
    let dew = dew_point_c(20.0, 60.0);
    assert!(dew > 11.0 && dew < 13.5, "dew point of 20C/60% should be ~12C, got {dew}");
    assert!(condensation_risk(13.0, 95.0) > 0.8);
    assert!(condensation_risk(22.0, 45.0) < 0.05);
}

#[test]
fn ac_cools_and_dehumidifies_room() {
    let mut s = FluidSolver::new(120, 80);
    build_box_room(&mut s);
    s.set_fixtures(vec![Fixture {
        id: 1,
        kind: FixtureKind::Ac,
        x: 0.22,
        y: 0.50,
        width: 0.08,
        height: 0.04,
        angle: 0.0,
        enabled: true,
        open_ratio: 1.0,
        target_temp: 18.0,
        power: 3.5,
        ac_mode: AcMode::Cool,
        auto_swing: false,
    }]);
    s.reset_fields(30.0, 75.0);
    let t0 = s.stats_buf[0];
    let rh0 = s.stats_buf[3];

    for _ in 0..240 {
        s.step(1.0 / 60.0);
    }

    let t1 = s.stats_buf[0];
    let rh1 = s.stats_buf[3];
    assert!(t1 < t0 - 2.0, "AC should cool room significantly: {t0} -> {t1}");
    assert!(rh1 < rh0 - 1.8, "AC cooling coil should dehumidify room: {rh0} -> {rh1}");
    assert!(s.stats_buf[5] > 0.15, "AC should generate measurable indoor airflow");
}

#[test]
fn heater_and_floor_heating_warm_room() {
    let mut s = FluidSolver::new(120, 80);
    build_box_room(&mut s);
    s.env.outdoor_temp = 5.0;
    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Heater,
            x: 0.24,
            y: 0.50,
            width: 0.09,
            height: 0.04,
            angle: 0.0,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 58.0,
            power: 1.8,
            ac_mode: AcMode::Heat,
            auto_swing: false,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::FloorHeat,
            x: 0.60,
            y: 0.50,
            width: 0.32,
            height: 0.40,
            angle: 0.0,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 32.0,
            power: 1.2,
            ac_mode: AcMode::Heat,
            auto_swing: false,
        },
    ]);
    s.reset_fields(14.0, 65.0);
    let t0 = s.stats_buf[0];

    for _ in 0..240 {
        s.step(1.0 / 60.0);
    }

    let t1 = s.stats_buf[0];
    assert!(t1 > t0 + 3.0, "Heater + floor heating should warm room: {t0} -> {t1}");
}

#[test]
fn closed_door_blocks_airflow_and_open_door_lets_breeze_through() {
    let mut s = FluidSolver::new(120, 80);
    build_box_room(&mut s);
    // Interior partition dividing left & right rooms
    s.paint_wall_segment(0.50, 0.18, 0.50, 0.82, 1.5, true);
    s.env.wind_speed = 4.0;
    s.env.wind_angle = 0.0; // blowing East (+x)

    let make_fixtures = |door_open: f32| {
        vec![
            Fixture {
                id: 1,
                kind: FixtureKind::Window,
                x: 0.15,
                y: 0.50,
                width: 0.16,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 2,
                kind: FixtureKind::Door,
                x: 0.50,
                y: 0.50,
                width: 0.16,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: door_open,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 3,
                kind: FixtureKind::Window,
                x: 0.85,
                y: 0.50,
                width: 0.16,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
        ]
    };

    // Case 1: Door closed
    s.set_fixtures(make_fixtures(0.0));
    s.reset_fields(22.0, 50.0);
    for _ in 0..100 {
        s.step(1.0 / 60.0);
    }
    let closed_door_speed = s.sample_point(0.50, 0.50)[2];
    assert!(
        closed_door_speed < 0.01,
        "Closed door cell must block flow, got speed={closed_door_speed}"
    );

    // Case 2: Door open -> strong cross breeze straight through doorway!
    s.set_fixtures(make_fixtures(1.0));
    s.reset_fields(22.0, 50.0);
    for _ in 0..100 {
        s.step(1.0 / 60.0);
    }
    let open_door_speed = s.sample_point(0.50, 0.50)[2];
    assert!(
        open_door_speed > 0.6,
        "Open door between open windows must carry cross-breeze, got speed={open_door_speed}"
    );
}

#[test]
fn floorplan_vectorizer_extracts_walls_and_strips_small_text_clutter() {
    let img_w = 240;
    let img_h = 150;
    let mut rgba = vec![255u8; img_w * img_h * 4]; // crisp white paper

    let mut draw_rect = |x0: usize, y0: usize, x1: usize, y1: usize| {
        for y in y0..y1 {
            for x in x0..x1 {
                let o = (y * img_w + x) * 4;
                rgba[o] = 15;
                rgba[o + 1] = 15;
                rgba[o + 2] = 20;
                rgba[o + 3] = 255;
            }
        }
    };

    // Draw structural perimeter walls (thick black rectangle)
    draw_rect(30, 25, 210, 30);
    draw_rect(30, 120, 210, 125);
    draw_rect(30, 25, 35, 125);
    draw_rect(205, 25, 210, 125);

    // Add tiny isolated 2x2 speckle/label dot in center
    draw_rect(118, 74, 120, 76);

    let (mask, _thresh) = vectorize_floorplan(
        &rgba,
        img_w,
        img_h,
        120,
        75,
        ImportParams {
            threshold: 0.0,
            invert: false,
            clean_level: 0.55,
            thicken: 0,
            margin: 0.06,
        },
    );

    let wall_cells: usize = mask.iter().filter(|&&b| b == 1).count();
    assert!(wall_cells > 150, "structural walls should survive vectorization (got {wall_cells})");
    // Center speck should have been stripped by small-component filter
    assert_eq!(mask[37 * 120 + 60], 0, "tiny isolated clutter dot should be removed");
}

#[test]
fn solver_stays_finite_over_long_run() {
    let mut s = FluidSolver::new(120, 75);
    build_box_room(&mut s);
    s.env.gravity_mode = true;
    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Ac,
            x: 0.25,
            y: 0.30,
            width: 0.08,
            height: 0.04,
            angle: 0.2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 16.0,
            power: 5.0,
            ac_mode: AcMode::Cool,
            auto_swing: true,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::Humidifier,
            x: 0.72,
            y: 0.65,
            width: 0.06,
            height: 0.04,
            angle: std::f32::consts::PI,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 42.0,
            power: 2.5,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
    ]);
    s.reset_fields(24.0, 55.0);

    for _ in 0..400 {
        s.step(1.0 / 60.0);
    }

    for &v in &s.gpu_field_a {
        assert!(v.is_finite(), "non-finite value in gpu_field_a");
    }
    for &v in &s.gpu_field_b {
        assert!(v.is_finite(), "non-finite value in gpu_field_b");
    }
    for &v in &s.stats_buf {
        assert!(v.is_finite(), "non-finite value in stats_buf");
    }
}

#[test]
fn high_speed_wind_substeps_stay_finite_and_vivid() {
    let mut s = FluidSolver::new(120, 75);
    // Aerodynamic bluff body in free exterior wind
    s.paint_wall_segment(0.32, 0.36, 0.62, 0.36, 1.5, true);
    s.paint_wall_segment(0.62, 0.36, 0.62, 0.64, 1.5, true);
    s.paint_wall_segment(0.62, 0.64, 0.32, 0.64, 1.5, true);
    s.paint_wall_segment(0.32, 0.64, 0.32, 0.36, 1.5, true);

    s.env.domain_width_m = 10.0;
    s.env.wind_speed = 14.0;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 2.4;
    s.reset_fields(24.0, 50.0);

    for _ in 0..180 {
        s.step(1.0 / 60.0);
    }

    for &v in &s.gpu_field_a {
        assert!(v.is_finite(), "non-finite value in gpu_field_a at 14 m/s");
    }
    for &v in &s.gpu_field_b {
        assert!(v.is_finite(), "non-finite value in gpu_field_b at 14 m/s");
    }
    for &v in &s.stats_buf {
        assert!(v.is_finite(), "non-finite value in stats_buf at 14 m/s");
    }

    // Exterior freestream above obstacle should remain high-speed (> 10 m/s)
    let freestream = s.sample_point(0.50, 0.14)[2];
    assert!(
        freestream > 10.0,
        "14 m/s wind-tunnel freestream should stay fast above obstacle, got {freestream}"
    );
}

#[test]
fn rotated_floor_heat_warms_along_vertical_wall_orientation() {
    let mut s = FluidSolver::new(120, 75);
    build_box_room(&mut s);
    s.env.outdoor_temp = 5.0;
    s.env.wind_speed = 0.0;

    // Narrow radiant strip (width=0.35, height=0.05) rotated 90° (PI/2) -> vertical wall strip!
    s.set_fixtures(vec![Fixture {
        id: 1,
        kind: FixtureKind::FloorHeat,
        x: 0.25,
        y: 0.50,
        width: 0.32,
        height: 0.05,
        angle: std::f32::consts::FRAC_PI_2,
        enabled: true,
        open_ratio: 1.0,
        target_temp: 44.0,
        power: 1.8,
        ac_mode: AcMode::Heat,
        auto_swing: false,
    }]);
    s.reset_fields(12.0, 50.0);

    // Check floor_heat mask immediately: vertical axis around x=0.25 should be heated,
    // horizontal point 0.14 away at y=0.50 should NOT be inside the rotated strip!
    let idx_vert = (0.34 * s.ny as f32).round() as usize * s.nx + (0.25 * s.nx as f32).round() as usize;
    let idx_horiz = (0.50 * s.ny as f32).round() as usize * s.nx + (0.40 * s.nx as f32).round() as usize;
    assert!(
        s.floor_heat[idx_vert] > 35.0,
        "Vertical point along PI/2-rotated FloorHeat should be heated, got {}",
        s.floor_heat[idx_vert]
    );
    assert!(
        s.floor_heat[idx_horiz] < 1.0,
        "Horizontal point outside PI/2-rotated strip should not be in floor_heat mask, got {}",
        s.floor_heat[idx_horiz]
    );

    for _ in 0..120 {
        s.step(1.0 / 60.0);
    }

    let t_along_wall = s.sample_point(0.25, 0.34)[3];
    let t_far_horiz = s.sample_point(0.55, 0.50)[3];
    assert!(
        t_along_wall > t_far_horiz + 4.0,
        "Rotated vertical wall flue should heat along vertical wall ({t_along_wall}C) vs far interior ({t_far_horiz}C)"
    );
}

#[test]
fn aerodynamic_wake_preserves_non_uniform_flow_behind_obstacle() {
    let mut s = FluidSolver::new(120, 75);
    s.clear_walls();
    // Solid vertical pillar/wall obstacle in the center-left of an open wind tunnel
    s.paint_wall_segment(0.38, 0.36, 0.38, 0.64, 2.2, true);
    s.env.domain_width_m = 12.0;
    s.env.wind_speed = 8.0;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 2.0;
    s.reset_fields(20.0, 50.0);

    for _ in 0..160 {
        s.step(1.0 / 60.0);
    }

    // Wake right behind obstacle (x=0.52, y=0.50) must be markedly slower than
    // accelerated flow sweeping past its shoulder (x=0.44, y=0.22)
    let wake_u = s.sample_point(0.50, 0.50)[0];
    let shoulder_speed = s.sample_point(0.44, 0.22)[2];
    assert!(
        shoulder_speed > wake_u + 3.0,
        "Real aerodynamic wake must stay distinct from accelerated shoulder flow: wake_u={wake_u}, shoulder={shoulder_speed}"
    );
}

#[test]
fn castle_hearth_stratifies_ceiling_hotter_than_banquet_floor() {
    let mut s = FluidSolver::new(120, 75);
    s.clear_walls();
    // Great Hall cross-section
    s.paint_wall_segment(0.12, 0.86, 0.88, 0.86, 1.8, true);
    s.paint_wall_segment(0.12, 0.14, 0.12, 0.86, 1.8, true);
    s.paint_wall_segment(0.88, 0.38, 0.88, 0.86, 1.8, true);
    s.paint_wall_segment(0.24, 0.31, 0.52, 0.14, 1.8, true);
    s.paint_wall_segment(0.52, 0.14, 0.88, 0.38, 1.8, true);
    s.paint_wall_segment(0.24, 0.14, 0.24, 0.60, 1.5, true);

    s.env.domain_width_m = 14.0;
    s.env.outdoor_temp = -4.0;
    s.env.outdoor_rh = 74.0;
    s.env.wind_speed = 3.6;
    s.env.wind_angle = std::f32::consts::PI;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 1.45;

    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Heater,
            x: 0.25,
            y: 0.78,
            width: 0.10,
            height: 0.04,
            angle: -std::f32::consts::FRAC_PI_2 + 0.24,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 100.0,
            power: 2.3,
            ac_mode: AcMode::Heat,
            auto_swing: false,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::ExhaustFan,
            x: 0.18,
            y: 0.34,
            width: 0.06,
            height: 0.06,
            angle: -std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 20.0,
            power: 2.3,
            ac_mode: AcMode::Fan,
            auto_swing: false,
        },
        Fixture {
            id: 3,
            kind: FixtureKind::Window,
            x: 0.18,
            y: 0.14,
            width: 0.10,
            height: 0.03,
            angle: 0.0,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 20.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 4,
            kind: FixtureKind::Window,
            x: 0.88,
            y: 0.72,
            width: 0.10,
            height: 0.03,
            angle: std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 0.65,
            target_temp: 20.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
    ]);
    s.reset_fields(8.0, 60.0);

    for _ in 0..360 {
        s.step(1.0 / 60.0);
    }

    let t_ceiling = s.sample_point(0.43, 0.25)[3];
    let t_banquet = s.sample_point(0.58, 0.74)[3];
    assert!(
        t_ceiling > t_banquet + 3.0,
        "Castle open hearth should stratify ceiling vault ({t_ceiling}C) hotter than freezing banquet floor ({t_banquet}C)"
    );
}

#[test]
fn fan_1m_back_flushes_room_faster_than_flush() {
    let run_case = |fan_x: f32| -> (f32, f32) {
        let mut s = FluidSolver::new(240, 150);
        s.clear_walls();
        s.paint_wall_segment(0.14, 0.16, 0.72, 0.16, 1.8, true);
        s.paint_wall_segment(0.72, 0.16, 0.72, 0.84, 1.8, true);
        s.paint_wall_segment(0.72, 0.84, 0.14, 0.84, 1.8, true);
        s.paint_wall_segment(0.14, 0.84, 0.14, 0.16, 1.8, true);

        s.env.domain_width_m = 10.0;
        s.env.outdoor_temp = 20.0;
        s.env.outdoor_rh = 50.0;
        s.env.wind_speed = 0.0;
        s.env.wind_angle = 0.0;
        s.env.vorticity = 2.2;
        s.env.thermal_speed = 1.25;

        s.set_fixtures(vec![
            Fixture {
                id: 1,
                kind: FixtureKind::Window,
                x: 0.72,
                y: 0.50,
                width: 0.20,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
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
                x: 0.14,
                y: 0.50,
                width: 0.18,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 3,
                kind: FixtureKind::ExhaustFan,
                x: fan_x,
                y: 0.50,
                width: 0.08,
                height: 0.08,
                angle: 0.0,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 4.8,
                ac_mode: AcMode::Fan,
                auto_swing: false,
            },
        ]);
        s.reset_fields(30.0, 60.0);
        for _ in 0..240 {
            s.step(1.0 / 60.0);
        }
        // Measure average positive outflow u across the full exhaust window height (y in 0.36..0.64)
        let mut flux_sum = 0.0f32;
        for k in 0..15 {
            let y = 0.36 + (k as f32 / 14.0) * 0.28;
            flux_sum += s.sample_point(0.75, y)[0].max(0.0);
        }
        let avg_outflow = flux_sum / 15.0;
        let avg_room_temp = s.stats_buf[0];
        (avg_outflow, avg_room_temp)
    };

    let (flux_back, temp_back) = run_case(0.60);
    let (flux_flush, temp_flush) = run_case(0.72);
    assert!(
        flux_back > flux_flush * 1.25,
        "1m-back fan must entrain higher net window outflow than flush: back={flux_back:.2} m/s vs flush={flux_flush:.2} m/s"
    );
    assert!(
        temp_back < temp_flush - 0.5,
        "1m-back fan must cool the 30C room faster than flush: back={temp_back:.2}C vs flush={temp_flush:.2}C"
    );
}

#[test]
fn badgir_evaporative_basin_cools_downstream_living_floor() {
    let mut s = FluidSolver::new(240, 150);
    s.clear_walls();
    s.paint_wall_segment(0.12, 0.87, 0.88, 0.87, 2.2, true);
    s.paint_wall_segment(0.12, 0.50, 0.12, 0.87, 2.0, true);
    s.paint_wall_segment(0.88, 0.50, 0.88, 0.87, 2.0, true);
    s.paint_wall_segment(0.12, 0.50, 0.36, 0.50, 2.0, true);
    s.paint_wall_segment(0.64, 0.50, 0.88, 0.50, 2.0, true);
    s.paint_wall_segment(0.35, 0.13, 0.65, 0.13, 2.0, true);
    s.paint_wall_segment(0.36, 0.28, 0.36, 0.50, 1.9, true);
    s.paint_wall_segment(0.64, 0.28, 0.64, 0.50, 1.9, true);
    s.paint_wall_segment(0.50, 0.13, 0.50, 0.72, 1.6, true);

    s.env.domain_width_m = 14.0;
    s.env.outdoor_temp = 40.0;
    s.env.outdoor_rh = 18.0;
    s.env.wind_speed = 3.6;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 1.9;
    s.env.insulation = 0.88;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 1.45;

    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Window,
            x: 0.36,
            y: 0.21,
            width: 0.09,
            height: 0.03,
            angle: std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 40.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::Window,
            x: 0.64,
            y: 0.21,
            width: 0.09,
            height: 0.03,
            angle: std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 40.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 3,
            kind: FixtureKind::Humidifier,
            x: 0.48,
            y: 0.79,
            width: 0.22,
            height: 0.14,
            angle: 0.0,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 19.0,
            power: 3.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 4,
            kind: FixtureKind::Window,
            x: 0.88,
            y: 0.68,
            width: 0.10,
            height: 0.03,
            angle: std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 0.55,
            target_temp: 40.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
    ]);
    s.reset_fields(32.0, 25.0);

    for _ in 0..300 {
        s.step(1.0 / 60.0);
    }

    let t_living = s.sample_point(0.60, 0.77)[3];
    assert!(
        t_living <= 25.0,
        "Badgir evaporative basin should cool downstream Living Floor from 32C to <=25C despite 40C desert wind, got {t_living:.2}C"
    );
}

#[test]
fn steam_suite_triggers_glass_dew_risk_and_vmc_clears_it() {
    let mut s = FluidSolver::new(240, 150);
    s.clear_walls();
    s.paint_wall_segment(0.11, 0.15, 0.89, 0.15, 1.7, true);
    s.paint_wall_segment(0.89, 0.15, 0.89, 0.85, 1.7, true);
    s.paint_wall_segment(0.89, 0.85, 0.11, 0.85, 1.7, true);
    s.paint_wall_segment(0.11, 0.85, 0.11, 0.15, 1.7, true);
    s.paint_wall_segment(0.37, 0.15, 0.37, 0.85, 1.5, true);
    s.paint_wall_segment(0.64, 0.45, 0.64, 0.85, 1.4, true);

    s.env.domain_width_m = 12.0;
    s.env.outdoor_temp = 9.0;
    s.env.outdoor_rh = 32.0;
    s.env.wind_speed = 0.0;
    s.env.wind_angle = std::f32::consts::PI;
    s.env.vorticity = 1.85;
    s.env.insulation = 0.60;
    s.env.thermal_speed = 1.45;

    let make_fixtures = |vmc_on: bool| {
        vec![
            Fixture {
                id: 1,
                kind: FixtureKind::Humidifier,
                x: 0.30,
                y: 0.33,
                width: 0.085,
                height: 0.085,
                angle: -0.50,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 48.0,
                power: 3.0,
                ac_mode: AcMode::Heat,
                auto_swing: false,
            },
            Fixture {
                id: 2,
                kind: FixtureKind::ExhaustFan,
                x: 0.19,
                y: 0.34,
                width: 0.06,
                height: 0.06,
                angle: std::f32::consts::PI,
                enabled: vmc_on,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 6.2,
                ac_mode: AcMode::Fan,
                auto_swing: false,
            },
            Fixture {
                id: 3,
                kind: FixtureKind::Door,
                x: 0.37,
                y: 0.28,
                width: 0.16,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 5,
                kind: FixtureKind::Window,
                x: 0.52,
                y: 0.15,
                width: 0.30,
                height: 0.03,
                angle: 0.0,
                enabled: true,
                open_ratio: 0.0,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 6,
                kind: FixtureKind::Window,
                x: 0.11,
                y: 0.34,
                width: 0.06,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 7,
                kind: FixtureKind::Window,
                x: 0.89,
                y: 0.34,
                width: 0.12,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 0.90,
                target_temp: 20.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
        ]
    };

    // Phase 1: VMC OFF -> steam pours out Bath Door onto Cold Glass triggering strong DEW RISK
    s.set_fixtures(make_fixtures(false));
    s.reset_fields(20.0, 76.0);
    for _ in 0..420 {
        s.step(1.0 / 60.0);
    }
    let cond_off = s.stats_buf[8];
    let p_glass = s.sample_point(0.48, 0.175);
    let door_u_off = s.sample_point(0.37, 0.28)[0];
    let glass_dew_off = p_glass[9];

    // Phase 2: Turn Bath VMC Fan ON -> reverses doorway airflow & drops Cold Glass RH monotonically (< 60%)
    s.set_fixtures(make_fixtures(true));
    let mut rh_samples = Vec::new();
    for _ in 0..4 {
        for _ in 0..120 {
            s.step(1.0 / 60.0);
        }
        rh_samples.push(s.sample_point(0.48, 0.175)[4]);
    }
    let cond_on = s.stats_buf[8];
    let p_glass_on = s.sample_point(0.48, 0.175);
    let door_u_on = s.sample_point(0.37, 0.28)[0];
    assert!(
        cond_off >= 12.0 && glass_dew_off > 0.5 && door_u_off > 0.2,
        "Steam suite with VMC off must trigger strong DEW RISK at Cold Glass: cond_pct={cond_off:.1}%, glass_dew={glass_dew_off:.2}, door_u={door_u_off:.2}"
    );
    assert!(
        p_glass_on[4] < 60.0
            && p_glass_on[9] < 0.05
            && door_u_on < -0.2
            && cond_on < cond_off
            && rh_samples[3] <= rh_samples[0],
        "Turning Bath VMC Fan ON should reverse doorway airflow & drop Cold Glass RH monotonically < 60% (dew=0): rh={:.1}%, dew={:.2}, door_u={door_u_on:.2}",
        p_glass_on[4], p_glass_on[9]
    );
}

#[test]
fn castle_hearth_vs_hypocaust_and_radiator_under_window_physics() {
    // 1. Castle Hearth vs Hypocaust at t=12s (720 steps) — verify long-run equilibrium (no hearth overflow!)
    let build_castle = |s: &mut FluidSolver| {
        s.clear_walls();
        s.paint_wall_segment(0.12, 0.86, 0.88, 0.86, 2.3, true);
        s.paint_wall_segment(0.12, 0.12, 0.12, 0.86, 2.3, true);
        s.paint_wall_segment(0.88, 0.38, 0.88, 0.86, 2.3, true);
        s.paint_wall_segment(0.24, 0.31, 0.52, 0.14, 2.3, true);
        s.paint_wall_segment(0.52, 0.14, 0.89, 0.39, 2.3, true);
        s.paint_wall_segment(0.24, 0.12, 0.24, 0.54, 2.0, true);
        s.paint_wall_segment(0.24, 0.54, 0.28, 0.60, 1.8, true);
        s.env.domain_width_m = 14.0;
        s.env.outdoor_temp = -4.0;
        s.env.outdoor_rh = 74.0;
        s.env.wind_speed = 3.0;
        s.env.wind_angle = std::f32::consts::PI;
        s.env.gravity_mode = true;
        s.env.thermal_speed = 1.45;
    };

    let mut sh = FluidSolver::new(240, 150);
    build_castle(&mut sh);
    sh.env.insulation = 0.55;
    sh.set_fixtures(vec![
        Fixture {
            id: 1, kind: FixtureKind::Heater, x: 0.28, y: 0.77, width: 0.11, height: 0.04,
            angle: -std::f32::consts::FRAC_PI_2 + 0.34, enabled: true, open_ratio: 1.0,
            target_temp: 100.0, power: 2.3, ac_mode: AcMode::Heat, auto_swing: false,
        },
        Fixture {
            id: 2, kind: FixtureKind::ExhaustFan, x: 0.18, y: 0.34, width: 0.06, height: 0.06,
            angle: -std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0,
            target_temp: 20.0, power: 2.3, ac_mode: AcMode::Fan, auto_swing: false,
        },
        Fixture {
            id: 3, kind: FixtureKind::Window, x: 0.18, y: 0.12, width: 0.10, height: 0.03,
            angle: 0.0, enabled: true, open_ratio: 1.0,
            target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
        },
        Fixture {
            id: 4, kind: FixtureKind::Window, x: 0.88, y: 0.54, width: 0.08, height: 0.03,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.0,
            target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
        },
        Fixture {
            id: 5, kind: FixtureKind::Window, x: 0.88, y: 0.75, width: 0.11, height: 0.03,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.85,
            target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
        },
    ]);
    sh.reset_fields(12.0, 60.0);
    for _ in 0..720 {
        sh.step(1.0 / 60.0);
    }
    let h_ceil = sh.sample_point(0.43, 0.25)[3];
    let h_banq = sh.sample_point(0.58, 0.74)[3];
    let h_avg = sh.stats_buf[0];

    let mut sp = FluidSolver::new(240, 150);
    sp.clear_walls();
    // Clean symmetric Roman Hypocaust hall (no chimney tower!)
    sp.paint_wall_segment(0.20, 0.86, 0.80, 0.86, 2.3, true);
    sp.paint_wall_segment(0.20, 0.38, 0.20, 0.86, 2.3, true);
    sp.paint_wall_segment(0.80, 0.38, 0.80, 0.86, 2.3, true);
    sp.paint_wall_segment(0.19, 0.39, 0.50, 0.14, 2.3, true);
    sp.paint_wall_segment(0.50, 0.14, 0.81, 0.39, 2.3, true);
    sp.env.domain_width_m = 14.0;
    sp.env.outdoor_temp = -4.0;
    sp.env.outdoor_rh = 74.0;
    sp.env.wind_speed = 3.0;
    sp.env.wind_angle = std::f32::consts::PI;
    sp.env.gravity_mode = true;
    sp.env.thermal_speed = 1.45;
    sp.env.insulation = 0.84;
    sp.set_fixtures(vec![
        Fixture {
            id: 1, kind: FixtureKind::FloorHeat, x: 0.50, y: 0.79, width: 0.56, height: 0.11,
            angle: 0.0, enabled: true, open_ratio: 1.0,
            target_temp: 26.0, power: 1.75, ac_mode: AcMode::Heat, auto_swing: false,
        },
        Fixture {
            id: 2, kind: FixtureKind::FloorHeat, x: 0.245, y: 0.64, width: 0.24, height: 0.055,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0,
            target_temp: 30.0, power: 1.5, ac_mode: AcMode::Heat, auto_swing: false,
        },
        Fixture {
            id: 3, kind: FixtureKind::FloorHeat, x: 0.755, y: 0.64, width: 0.24, height: 0.055,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0,
            target_temp: 30.0, power: 1.5, ac_mode: AcMode::Heat, auto_swing: false,
        },
        Fixture {
            id: 4, kind: FixtureKind::Window, x: 0.20, y: 0.45, width: 0.07, height: 0.03,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.0,
            target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
        },
        Fixture {
            id: 5, kind: FixtureKind::Window, x: 0.80, y: 0.54, width: 0.08, height: 0.03,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.0,
            target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
        },
        Fixture {
            id: 6, kind: FixtureKind::Window, x: 0.80, y: 0.75, width: 0.11, height: 0.03,
            angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.85,
            target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
        },
    ]);
    sp.reset_fields(12.0, 55.0);
    for _ in 0..720 {
        sp.step(1.0 / 60.0);
    }
    let p_banq = sp.sample_point(0.50, 0.74)[3];
    let p_avg = sp.stats_buf[0];
    // Verify warm floor heat does not leak through the sealed stone walls (open right window
    // can lightly warm the far leeward wake, so left exterior stays well below indoor 23C).
    let ext_left_t = sp.sample_point(0.15, 0.74)[3];
    let ext_right_t = sp.sample_point(0.85, 0.74)[3];
    assert!(
        ext_left_t < 4.0 && ext_right_t < -2.0,
        "Hypocaust heat must stay inside -4C exterior stone walls (left={ext_left_t:.1}C, right={ext_right_t:.1}C)"
    );
    assert!(
        h_ceil > h_banq + 6.0 && h_banq < 12.5 && h_avg <= 18.0 && h_avg < p_avg - 5.0,
        "At t=12s, Hearth ceiling ({h_ceil:.1}C) > banquet ({h_banq:.1}C) & hall avg ({h_avg:.1}C) must stay strictly colder than Hypocaust ({p_banq:.1}C / {p_avg:.1}C)"
    );
    assert!(p_banq >= 20.0, "Hypocaust should keep banquet table warm >=20C, got {p_banq:.1}C");

    // 2. Radiator Under Cold Window vs Opposite Wall at t=12s (720 steps)
    let run_rad = |under_win: bool| -> (f32, f32, f32, f32) {
        let mut r = FluidSolver::new(240, 150);
        r.clear_walls();
        r.paint_wall_segment(0.14, 0.15, 0.86, 0.15, 1.9, true);
        r.paint_wall_segment(0.86, 0.15, 0.86, 0.85, 1.9, true);
        r.paint_wall_segment(0.86, 0.85, 0.14, 0.85, 1.9, true);
        r.paint_wall_segment(0.14, 0.85, 0.14, 0.15, 1.9, true);
        r.env.domain_width_m = 8.0;
        r.env.outdoor_temp = -5.0;
        r.env.outdoor_rh = 72.0;
        r.env.wind_speed = 0.0;
        r.env.insulation = 0.58;
        r.env.gravity_mode = true;
        r.env.thermal_speed = 1.45;
        r.set_fixtures(vec![
            Fixture {
                id: 1, kind: FixtureKind::Window, x: 0.14, y: 0.42, width: 0.24, height: 0.03,
                angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.0,
                target_temp: 20.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false,
            },
            Fixture {
                id: 2, kind: FixtureKind::Heater,
                x: if under_win { 0.156 } else { 0.844 },
                y: 0.71,
                width: 0.085, height: 0.03,
                angle: if under_win { 0.0 } else { std::f32::consts::PI },
                enabled: true, open_ratio: 1.0, target_temp: 46.0, power: 1.35,
                ac_mode: AcMode::Heat, auto_swing: false,
            },
        ]);
        r.reset_fields(20.0, 48.0);
        for _ in 0..720 {
            r.step(1.0 / 60.0);
        }
        let draft_t = r.sample_point(0.19, 0.66)[3];
        let floor_t = r.sample_point(0.40, 0.80)[3];
        let avg_t = r.stats_buf[0];
        let comfort = r.stats_buf[7];
        (draft_t, floor_t, avg_t, comfort)
    };
    let (u_draft, u_floor, _u_avg, u_comf) = run_rad(true);
    let (f_draft, f_floor, _f_avg, f_comf) = run_rad(false);
    assert!(
        u_comf > 65.0 && u_comf > f_comf + 5.0 && u_floor > f_floor + 2.0,
        "Under-window radiator must sustain high comfort ({u_comf:.1}% vs {f_comf:.1}%) and warmer floor ({u_floor:.1}C vs {f_floor:.1}C; draft {u_draft:.1}C vs {f_draft:.1}C)"
    );
}

#[test]
fn notre_dame_open_portals_cools_choir_and_pantheon_keeps_floor_calm() {
    // 1. Notre-Dame de Paris: cold 9C wind cools warm 20C cathedral Choir below 16C
    let mut nd = FluidSolver::new(240, 150);
    nd.clear_walls();
    for &(x0, y0, x1, y1, th) in &[
        (0.14, 0.30, 0.14, 0.70, 2.1),
        (0.14, 0.30, 0.48, 0.30, 1.9),
        (0.14, 0.70, 0.48, 0.70, 1.9),
        (0.48, 0.30, 0.48, 0.14, 1.9),
        (0.48, 0.14, 0.62, 0.14, 1.9),
        (0.62, 0.14, 0.62, 0.30, 1.9),
        (0.48, 0.70, 0.48, 0.86, 1.9),
        (0.48, 0.86, 0.62, 0.86, 1.9),
        (0.62, 0.86, 0.62, 0.70, 1.9),
        (0.62, 0.30, 0.78, 0.30, 1.9),
        (0.62, 0.70, 0.78, 0.70, 1.9),
        (0.78, 0.30, 0.85, 0.35, 1.9),
        (0.85, 0.35, 0.89, 0.45, 1.9),
        (0.89, 0.45, 0.89, 0.55, 1.9),
        (0.89, 0.55, 0.85, 0.65, 1.9),
        (0.85, 0.65, 0.78, 0.70, 1.9),
    ] {
        nd.paint_wall_segment(x0, y0, x1, y1, th, true);
    }
    nd.env.domain_width_m = 32.0;
    nd.env.outdoor_temp = 9.0;
    nd.env.outdoor_rh = 60.0;
    nd.env.wind_speed = 7.2;
    nd.env.wind_angle = 0.06;
    nd.env.vorticity = 2.35;
    nd.set_fixtures(vec![
        Fixture { id: 1, kind: FixtureKind::Window, x: 0.14, y: 0.50, width: 0.085, height: 0.03, angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0, target_temp: 9.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 2, kind: FixtureKind::Window, x: 0.14, y: 0.37, width: 0.055, height: 0.03, angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0, target_temp: 9.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 3, kind: FixtureKind::Window, x: 0.14, y: 0.63, width: 0.055, height: 0.03, angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0, target_temp: 9.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 4, kind: FixtureKind::Window, x: 0.55, y: 0.14, width: 0.085, height: 0.03, angle: 0.0, enabled: true, open_ratio: 1.0, target_temp: 9.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 5, kind: FixtureKind::Window, x: 0.55, y: 0.86, width: 0.085, height: 0.03, angle: 0.0, enabled: true, open_ratio: 1.0, target_temp: 9.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 6, kind: FixtureKind::Window, x: 0.89, y: 0.50, width: 0.09, height: 0.03, angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 1.0, target_temp: 9.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
    ]);
    nd.reset_fields(20.0, 52.0);
    for _ in 0..420 {
        nd.step(1.0 / 60.0);
    }
    let choir_t = nd.sample_point(0.74, 0.50)[3];
    assert!(
        choir_t < 16.0,
        "Opening Notre-Dame portals in 9C wind must cool warm 20C Choir below 16C, got {choir_t:.1}C"
    );

    // 2. Rome Pantheon: strong 12 m/s roof wind + warm rotunda -> upward oculus plume (v < -1.0) & calm floor (< 0.9 m/s) at t=6s and t=10s
    let mut pa = FluidSolver::new(240, 150);
    pa.clear_walls();
    for &(x0, y0, x1, y1, th) in &[
        (0.02, 0.87, 0.98, 0.87, 2.3),
        (0.24, 0.58, 0.24, 0.87, 2.4),
        (0.76, 0.58, 0.76, 0.87, 2.4),
        (0.21, 0.58, 0.25, 0.58, 2.0),
        (0.75, 0.58, 0.79, 0.58, 2.0),
        (0.76, 0.62, 0.86, 0.62, 2.0),
        (0.24, 0.58, 0.249, 0.472, 2.2),
        (0.249, 0.472, 0.275, 0.372, 2.1),
        (0.275, 0.372, 0.316, 0.286, 2.0),
        (0.316, 0.286, 0.37, 0.22, 1.9),
        (0.37, 0.22, 0.446, 0.173, 1.8),
        (0.554, 0.173, 0.63, 0.22, 1.8),
        (0.63, 0.22, 0.684, 0.286, 1.9),
        (0.684, 0.286, 0.725, 0.372, 2.0),
        (0.725, 0.372, 0.751, 0.472, 2.1),
        (0.751, 0.472, 0.76, 0.58, 2.2),
    ] {
        pa.paint_wall_segment(x0, y0, x1, y1, th, true);
    }
    pa.env.domain_width_m = 26.0;
    pa.env.outdoor_temp = 17.0;
    pa.env.outdoor_rh = 46.0;
    pa.env.wind_speed = 12.0;
    pa.env.wind_angle = 0.0;
    pa.env.vorticity = 2.0;
    pa.env.insulation = 0.9;
    pa.env.gravity_mode = true;
    pa.env.thermal_speed = 1.4;
    pa.set_fixtures(vec![
        Fixture { id: 1, kind: FixtureKind::Window, x: 0.50, y: 0.173, width: 0.108, height: 0.03, angle: 0.0, enabled: true, open_ratio: 1.0, target_temp: 17.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 2, kind: FixtureKind::Door, x: 0.76, y: 0.77, width: 0.10, height: 0.03, angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.45, target_temp: 17.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 3, kind: FixtureKind::FloorHeat, x: 0.50, y: 0.835, width: 0.42, height: 0.05, angle: 0.0, enabled: true, open_ratio: 1.0, target_temp: 33.0, power: 0.45, ac_mode: AcMode::Heat, auto_swing: false },
    ]);
    pa.reset_fields(29.0, 52.0);
    for &(label, steps) in &[("t=6s", 360usize), ("t=10s", 240usize)] {
        for _ in 0..steps {
            pa.step(1.0 / 60.0);
        }
        let oculus_s = pa.sample_point(0.50, 0.173);
        let plume_above = pa.sample_point(0.57, 0.15);
        let floor_s = pa.sample_point(0.50, 0.77);
        assert!(
            oculus_s[1] < -1.0 && oculus_s[2] > floor_s[2] * 1.5 && floor_s[2] < 0.9,
            "Pantheon {label}: expected strong upward Oculus venting (v={:.2} < -1.0, spd={:.2} > 1.5x floor={:.2} < 0.9)",
            oculus_s[1], oculus_s[2], floor_s[2]
        );
        assert!(
            plume_above[3] > pa.env.outdoor_temp + 4.0,
            "Pantheon {label}: expected visible warm thermal plume exiting Oculus above 17C sky, got {:.1}C",
            plume_above[3]
        );
    }
}

#[test]
fn pack_gpu_fields_prevents_cold_solid_halo_on_closed_ac_hull() {
    let mut s = FluidSolver::new(160, 100);
    s.clear_walls();
    // Diagonal closed car-like hull enclosing an AC-cooled cabin in 35C highway wind
    for &(x0, y0, x1, y1, th) in &[
        (0.28, 0.34, 0.72, 0.34, 2.2),
        (0.28, 0.66, 0.72, 0.66, 2.2),
        (0.22, 0.44, 0.28, 0.34, 2.2),
        (0.22, 0.56, 0.28, 0.66, 2.2),
        (0.22, 0.44, 0.22, 0.56, 2.2),
        (0.72, 0.34, 0.78, 0.44, 2.2),
        (0.72, 0.66, 0.78, 0.56, 2.2),
        (0.78, 0.44, 0.78, 0.56, 2.2),
    ] {
        s.paint_wall_segment(x0, y0, x1, y1, th, true);
    }
    s.env.outdoor_temp = 35.0;
    s.env.wind_speed = 13.5;
    s.env.insulation = 0.88;
    s.set_fixtures(vec![Fixture {
        id: 1,
        kind: FixtureKind::Ac,
        x: 0.34,
        y: 0.50,
        width: 0.05,
        height: 0.04,
        angle: 0.0,
        enabled: true,
        open_ratio: 1.0,
        target_temp: 16.0,
        power: 3.0,
        ac_mode: AcMode::Cool,
        auto_swing: false,
    }]);
    s.reset_fields(38.0, 48.0);
    for _ in 0..180 {
        s.step(1.0 / 60.0);
    }
    // Check packed GPU temperature on exterior-facing solid hull cells: none should drop
    // below 31C into a dark-purple thermal teeth halo around the 35C exterior hull.
    let nx = s.nx;
    let ny = s.ny;
    let mut checked = 0usize;
    let mut min_hull_gpu_t = f32::INFINITY;
    for y in 2..(ny - 2) {
        for x in 2..(nx - 2) {
            let idx = y * nx + x;
            if s.solid[idx] == 1 {
                let mut touches_ext = false;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let ni = (y as i32 + dy) as usize * nx + (x as i32 + dx) as usize;
                        if s.solid[ni] == 0 && s.indoor[ni] == 0 {
                            touches_ext = true;
                        }
                    }
                }
                if touches_ext {
                    checked += 1;
                    let gpu_t = s.gpu_field_a[idx * 4 + 2];
                    min_hull_gpu_t = min_hull_gpu_t.min(gpu_t);
                }
            }
        }
    }
    assert!(checked > 20, "expected exterior hull solid cells, found {checked}");
    assert!(
        min_hull_gpu_t > 31.0,
        "exterior hull GPU temp should match 35C ambient without cold purple teeth, min={min_hull_gpu_t:.1}C"
    );
}

#[test]
fn car_cabin_dash_ac_cools_driver_passenger_and_rear() {
    let run_car = |wind_speed: f32, ac_on: bool| -> (f32, f32, f32, f32, f32, f32) {
        let mut s = FluidSolver::new(240, 150);
        s.clear_walls();
        for &(x0, y0, x1, y1, th) in &[
            (0.17, 0.42, 0.17, 0.58, 2.4),
            (0.17, 0.42, 0.21, 0.34, 2.4),
            (0.17, 0.58, 0.21, 0.66, 2.4),
            (0.21, 0.34, 0.31, 0.31, 2.4),
            (0.21, 0.66, 0.31, 0.69, 2.4),
            (0.195, 0.42, 0.195, 0.58, 5.5),
            (0.23, 0.37, 0.23, 0.63, 5.5),
            (0.265, 0.345, 0.265, 0.655, 5.5),
            (0.295, 0.335, 0.295, 0.665, 5.0),
            (0.31, 0.31, 0.31, 0.69, 2.6),
            (0.31, 0.31, 0.68, 0.31, 2.6),
            (0.31, 0.69, 0.68, 0.69, 2.6),
            (0.68, 0.31, 0.76, 0.37, 2.6),
            (0.68, 0.69, 0.76, 0.63, 2.6),
            (0.76, 0.37, 0.76, 0.63, 2.6),
        ] {
            s.paint_wall_segment(x0, y0, x1, y1, th, true);
        }
        s.env.domain_width_m = 10.0;
        s.env.outdoor_temp = 34.0;
        s.env.outdoor_rh = 48.0;
        s.env.wind_speed = wind_speed;
        s.env.wind_angle = 0.0;
        s.env.vorticity = if wind_speed > 5.0 { 2.6 } else { 1.9 };
        s.env.insulation = 0.88;
        s.env.thermal_speed = 1.35;

        let win_open = if ac_on { 0.0 } else { 1.0 };
        s.set_fixtures(vec![
            Fixture { id: 1, kind: FixtureKind::Window, x: 0.41, y: 0.31, width: 0.13, height: 0.03, angle: 0.0, enabled: true, open_ratio: win_open, target_temp: 29.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
            Fixture { id: 2, kind: FixtureKind::Window, x: 0.41, y: 0.69, width: 0.13, height: 0.03, angle: 0.0, enabled: true, open_ratio: win_open, target_temp: 29.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
            Fixture { id: 3, kind: FixtureKind::Window, x: 0.59, y: 0.31, width: 0.11, height: 0.03, angle: 0.0, enabled: true, open_ratio: 0.0, target_temp: 29.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
            Fixture { id: 4, kind: FixtureKind::Window, x: 0.59, y: 0.69, width: 0.11, height: 0.03, angle: 0.0, enabled: true, open_ratio: 0.0, target_temp: 29.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
            Fixture { id: 5, kind: FixtureKind::Ac, x: 0.37, y: 0.43, width: 0.065, height: 0.025, angle: 0.0, enabled: ac_on, open_ratio: 1.0, target_temp: 16.0, power: 5.4, ac_mode: AcMode::Cool, auto_swing: false },
            Fixture { id: 6, kind: FixtureKind::Ac, x: 0.37, y: 0.57, width: 0.065, height: 0.025, angle: 0.0, enabled: ac_on, open_ratio: 1.0, target_temp: 16.0, power: 5.4, ac_mode: AcMode::Cool, auto_swing: false },
            Fixture { id: 7, kind: FixtureKind::Ac, x: 0.51, y: 0.50, width: 0.06, height: 0.025, angle: 0.0, enabled: ac_on, open_ratio: 1.0, target_temp: 16.0, power: 5.0, ac_mode: AcMode::Cool, auto_swing: false },
        ]);
        s.reset_fields(44.0, 55.0);
        for _ in 0..360 {
            s.step(1.0 / 60.0);
        }
        let ext_rear = s.sample_point(0.79, 0.50)[3];
        let ext_side = s.sample_point(0.41, 0.27)[3].min(s.sample_point(0.41, 0.73)[3]);
        // Also check hot 44C closed-cabin skirt & rear-bumper bleed (when windows closed)
        let mut ext_skirt_max = s.sample_point(0.79, 0.50)[3];
        for sx in [0.38, 0.45, 0.52, 0.59, 0.66, 0.72, 0.785] {
            ext_skirt_max = ext_skirt_max.max(s.sample_point(sx, 0.725)[3]);
            ext_skirt_max = ext_skirt_max.max(s.sample_point(sx, 0.275)[3]);
        }
        if ac_on {
            assert!(
                ext_skirt_max <= 34.8,
                "Closed car cabin must not bleed warm 44C skirt heat into 34C exterior (max={ext_skirt_max:.1}C at spd={wind_speed})"
            );
        }
        (
            s.sample_point(0.43, 0.43)[3],
            s.sample_point(0.43, 0.57)[3],
            s.sample_point(0.57, 0.50)[3],
            s.stats_buf[5],
            s.stats_buf[6],
            ext_rear.min(ext_side),
        )
    };

    let (cd_open, cp_open, cr_open, city_avg_spd, _city_max_spd, _) = run_car(1.5, false);
    let (cd_ac, cp_ac, cr_ac, _, _, city_ext_min) = run_car(1.5, true);
    let (hd_open, hp_open, hr_open, hwy_avg_spd, hwy_max_spd, _) = run_car(13.5, false);
    let (hd_ac, hp_ac, hr_ac, _, _, hwy_ext_min) = run_car(13.5, true);

    assert!(
        city_avg_spd < 1.0 && hwy_avg_spd >= 3.5,
        "Open-window cabin wind must stay <1.0 m/s in 10 km/h city ({city_avg_spd:.2} m/s) and surge strongly in 130 km/h highway ({hwy_avg_spd:.2} m/s, max {hwy_max_spd:.2} m/s)"
    );
    assert!(
        city_ext_min > 32.5 && hwy_ext_min > 32.5,
        "Closed-window AC must not leak cold plumes outside the 34C car hull (city extMin={city_ext_min:.1}C, hwy extMin={hwy_ext_min:.1}C)"
    );
    assert!(
        cd_ac < cd_open - 8.0 && cp_ac < cp_open - 8.0 && cr_ac < cr_open - 8.0,
        "Car (city) Dash AC must cool Driver ({cd_ac:.1} vs {cd_open:.1}), Passenger ({cp_ac:.1} vs {cp_open:.1}), Rear ({cr_ac:.1} vs {cr_open:.1})"
    );
    assert!(
        hd_ac < hd_open - 6.0 && hp_ac < hp_open - 6.0 && hr_ac < hr_open - 6.0,
        "Car (highway) Dash AC must cool Driver ({hd_ac:.1} vs {hd_open:.1}), Passenger ({hp_ac:.1} vs {hp_open:.1}), Rear ({hr_ac:.1} vs {hr_open:.1})"
    );
}

#[test]
fn field_c_wall_damped_curl_indoor_stagnation_and_wetness_dryout() {
    let mut s = FluidSolver::new(120, 80);
    build_box_room(&mut s);
    s.env.outdoor_temp = 1.0;
    s.env.outdoor_rh = 85.0;
    s.env.wind_speed = 0.0;
    s.env.insulation = 0.25;
    s.reset_fields(20.0, 92.0);

    // Run calm humid cold-wall room: stagnation should rise strictly indoors, wetness along walls,
    // and wall-adjacent curl_norm must stay zeroed.
    for _ in 0..180 {
        s.step(1.0 / 60.0);
    }

    let n = s.nx * s.ny;
    let mut max_ext_stag = 0.0f32;
    let mut max_in_stag = 0.0f32;
    let mut max_wall_curl = 0.0f32;
    let mut max_wet = 0.0f32;
    for i in 0..n {
        let o = i * 4;
        let p_n = s.gpu_field_c[o];
        let curl_n = s.gpu_field_c[o + 1];
        let wet = s.gpu_field_c[o + 2];
        let stag = s.gpu_field_c[o + 3];
        assert!(p_n >= -1.0 && p_n <= 1.0);
        assert!(curl_n >= -1.0 && curl_n <= 1.0);
        assert!(wet >= 0.0 && wet <= 1.0);
        assert!(stag >= 0.0 && stag <= 1.0);
        if s.indoor[i] == 0 {
            max_ext_stag = max_ext_stag.max(stag);
        } else if s.solid[i] == 0 {
            max_in_stag = max_in_stag.max(stag);
        }
        if s.wall_dist[i] <= 2 {
            max_wall_curl = max_wall_curl.max(curl_n.abs());
        }
        max_wet = max_wet.max(wet);
    }
    assert_eq!(max_ext_stag, 0.0, "Exterior sky must have zero stagnation");
    assert!(max_in_stag > 0.4, "Calm enclosed room must register stagnation: {max_in_stag}");
    assert_eq!(max_wall_curl, 0.0, "Wall-adjacent cells (wall_dist<=2) must have zero curl_norm");
    assert!(max_wet > 0.25, "Cold humid walls must accumulate surface wetness: {max_wet}");
    assert!(s.stats_buf[12] > 10.0, "mold_risk_pct should be >10% in humid cold-wall room");
    assert!(s.stats_buf[13] > 30.0, "stagnant_pct should be >30% in sealed calm room");

    // Now blast warm dry AC air through the room: stagnation and wall wetness should drop.
    let wet_before = max_wet;
    let stag_before = s.stats_buf[13];
    s.set_fixtures(vec![Fixture {
        id: 1,
        kind: FixtureKind::Ac,
        x: 0.25,
        y: 0.50,
        width: 0.08,
        height: 0.04,
        angle: 0.0,
        enabled: true,
        open_ratio: 1.0,
        target_temp: 28.0,
        power: 4.0,
        ac_mode: AcMode::Heat,
        auto_swing: true,
    }]);
    for _ in 0..240 {
        s.step(1.0 / 60.0);
    }
    assert!(
        s.stats_buf[13] < stag_before * 0.5,
        "Active airflow should clear stagnant pockets: {stag_before} -> {}",
        s.stats_buf[13]
    );
    let mut sum_wet_after = 0.0f32;
    for i in 0..n {
        sum_wet_after += s.wetness[i];
    }
    assert!(
        sum_wet_after / (n as f32) < wet_before,
        "Warm dry airflow should reduce wall wetness"
    );
}

#[test]
fn smoke_rake_upwind_and_indoor_emitters_inject_dye() {
    use crate::fluid::SmokeRakeConfig;

    // 1. Upwind smoke rake around a solid box
    let mut s = FluidSolver::new(120, 80);
    build_box_room(&mut s);
    s.env.wind_speed = 4.5;
    s.env.wind_angle = 0.0;
    s.reset_fields(22.0, 50.0);
    s.set_smoke_rake(SmokeRakeConfig {
        mode: 1,
        bands: 7,
        intensity: 1.0,
        pulse_gain: 1.0,
        ..SmokeRakeConfig::default()
    });
    for _ in 0..60 {
        s.step(1.0 / 60.0);
    }
    let max_smoke_upwind = s.smoke.iter().copied().fold(0.0f32, f32::max);
    assert!(
        max_smoke_upwind > 0.35,
        "Upwind smoke rake should inject visible dye bands: {max_smoke_upwind}"
    );
    assert!(
        s.stats_buf[15] > 1.0,
        "Wind around box should produce measurable wake_drag_proxy: {}",
        s.stats_buf[15]
    );

    // 2. Indoor line emitter with wind_speed == 0
    let mut s2 = FluidSolver::new(120, 80);
    build_box_room(&mut s2);
    s2.env.wind_speed = 0.0;
    s2.reset_fields(22.0, 50.0);
    s2.set_smoke_rake(SmokeRakeConfig {
        mode: 2,
        bands: 5,
        x: 0.30,
        y: 0.50,
        length: 0.20,
        angle: std::f32::consts::FRAC_PI_2,
        intensity: 1.0,
        pulse_gain: 1.0,
        temp_delta: 0.0,
    });
    for _ in 0..40 {
        s2.step(1.0 / 60.0);
    }
    assert!(
        s2.stats_buf[14] > 0.005,
        "Indoor emitter should populate indoor smoke_avg even at wind_speed=0: {}",
        s2.stats_buf[14]
    );
}

#[test]
fn badgir_9x16_cools_scholar_room_with_solid_ground() {
    let mut s = FluidSolver::new(144, 256);
    s.clear_walls();
    s.set_solid_ground_y(0.685);

    // Living hall floor slab (y = 0.685, backed by solid_ground_y = 0.685)
    s.paint_wall_segment(0.115, 0.685, 0.875, 0.685, 2.2, true);

    // Outer living hall walls (sealed so all airflow travels through the windcatcher tower)
    s.paint_wall_segment(0.115, 0.488, 0.115, 0.685, 2.0, true);
    s.paint_wall_segment(0.875, 0.488, 0.875, 0.685, 2.0, true);
    // Living hall roofs (y = 0.488)
    s.paint_wall_segment(0.115, 0.488, 0.365, 0.488, 2.0, true);
    s.paint_wall_segment(0.635, 0.488, 0.875, 0.488, 2.0, true);

    // Tall Twin-Shaft Badgir Tower (roof y = 0.232, louvers y = 0.275..0.365)
    s.paint_wall_segment(0.33, 0.232, 0.67, 0.232, 2.0, true);
    s.paint_wall_segment(0.365, 0.232, 0.365, 0.275, 1.9, true);
    s.paint_wall_segment(0.365, 0.365, 0.365, 0.488, 1.9, true);
    s.paint_wall_segment(0.635, 0.232, 0.635, 0.275, 1.9, true);
    s.paint_wall_segment(0.635, 0.365, 0.635, 0.488, 1.9, true);

    // Central shaft divider (x = 0.50, y: 0.238..0.600, stops cleanly above the Qanat pool)
    s.paint_wall_segment(0.50, 0.238, 0.50, 0.600, 1.7, true);

    s.env.domain_width_m = 12.0;
    s.env.outdoor_temp = 40.0;
    s.env.outdoor_rh = 18.0;
    s.env.wind_speed = 5.5;
    s.env.wind_angle = std::f32::consts::PI;
    s.env.vorticity = 1.9;
    s.env.insulation = 0.88;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 1.55;

    s.set_fixtures(vec![
        Fixture {
            id: 1,
            kind: FixtureKind::Window,
            x: 0.365,
            y: 0.320,
            width: 0.16,
            height: 0.03,
            angle: std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 40.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 2,
            kind: FixtureKind::Window,
            x: 0.635,
            y: 0.320,
            width: 0.16,
            height: 0.03,
            angle: std::f32::consts::FRAC_PI_2,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 40.0,
            power: 1.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
        Fixture {
            id: 3,
            kind: FixtureKind::Humidifier,
            x: 0.50,
            y: 0.648,
            width: 0.24,
            height: 0.055,
            angle: std::f32::consts::PI,
            enabled: true,
            open_ratio: 1.0,
            target_temp: 17.0,
            power: 3.0,
            ac_mode: AcMode::Cool,
            auto_swing: false,
        },
    ]);
    s.reset_fields(32.0, 25.0);

    for _ in 0..420 {
        s.step(1.0 / 60.0);
    }

    let p_intake = s.sample_point(0.57, 0.42);
    let p_pool = s.sample_point(0.50, 0.635);
    let p_scholar = s.sample_point(0.245, 0.635);
    let p_exhaust = s.sample_point(0.43, 0.42);
    eprintln!(
        "badgir_9x16: intake={:.2}C (v={:+.2}) pool={:.2}C (u={:+.2}) scholar={:.2}C (spd={:.2}) exhaust={:.2}C (v={:+.2}) indoor_cells={}",
        p_intake[3], p_intake[1],
        p_pool[3], p_pool[0],
        p_scholar[3], p_scholar[2],
        p_exhaust[3], p_exhaust[1],
        s.stats_buf[10]
    );

    assert!(
        p_scholar[3] <= 24.0,
        "Badgir 9:16 should cool left Scholar Room from 32C to <=24C despite 40C desert wind, got {:.2}C",
        p_scholar[3]
    );

    // Verify all cells below solid_ground_y = 0.685 remain solid with strictly zero velocity
    let mut ground_cells = 0usize;
    for j in 0..s.ny {
        if (j as f32 + 0.5) / (s.ny as f32) >= 0.685 {
            for i in 0..s.nx {
                let idx = j * s.nx + i;
                ground_cells += 1;
                assert_eq!(s.solid[idx], 1, "Ground cell ({i},{j}) must be solid");
                assert_eq!(s.u[idx], 0.0, "Ground cell ({i},{j}) must have u=0");
                assert_eq!(s.v[idx], 0.0, "Ground cell ({i},{j}) must have v=0");
            }
        }
    }
    assert!(ground_cells > 10_000, "Expected substantial solid ground slab below y=0.685");
}

#[test]
fn freezer_duel_9x16_upright_dumps_cold_while_chest_traps_it() {
    let mut s = FluidSolver::new(144, 256);
    s.clear_walls();
    s.set_solid_ground_y(0.702);
    s.env.domain_width_m = 5.5;
    s.env.outdoor_temp = 22.0;
    s.env.outdoor_rh = 48.0;
    s.env.wind_speed = 0.0;
    s.env.vorticity = 0.95;
    s.env.insulation = 0.97;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 0.9;

    let walls: &[(f32, f32, f32, f32, f32)] = &[
        (0.13, 0.222, 0.87, 0.222, 2.0),
        (0.13, 0.222, 0.13, 0.436, 2.0),
        (0.87, 0.222, 0.87, 0.436, 2.0),
        (0.13, 0.436, 0.87, 0.436, 2.2),
        (0.0, 0.46, 1.0, 0.46, 3.0),
        (0.13, 0.482, 0.87, 0.482, 2.0),
        (0.13, 0.482, 0.13, 0.70, 2.0),
        (0.87, 0.482, 0.87, 0.70, 2.0),
        (0.13, 0.70, 0.87, 0.70, 2.2),
        (0.165, 0.254, 0.355, 0.254, 1.8),
        (0.165, 0.254, 0.165, 0.434, 1.8),
        (0.165, 0.434, 0.355, 0.434, 1.8),
        (0.355, 0.254, 0.355, 0.434, 1.8),
        (0.195, 0.605, 0.195, 0.696, 1.8),
        (0.54, 0.605, 0.54, 0.696, 1.8),
        (0.195, 0.696, 0.54, 0.696, 1.8),
        (0.195, 0.605, 0.54, 0.605, 1.8),
    ];
    for &(x0, y0, x1, y1, r) in walls {
        s.paint_wall_segment(x0, y0, x1, y1, r, true);
    }

    let make_fixtures = |open: f32, evap_pwr: f32| -> Vec<Fixture> {
        vec![
            Fixture {
                id: 1,
                kind: FixtureKind::Door,
                x: 0.355,
                y: 0.344,
                width: 0.255,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: open,
                target_temp: 22.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 2,
                kind: FixtureKind::FloorHeat,
                x: 0.205,
                y: 0.344,
                width: 0.06,
                height: 0.15,
                angle: 0.0,
                enabled: true,
                open_ratio: 1.0,
                target_temp: -18.0,
                power: evap_pwr,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 3,
                kind: FixtureKind::Door,
                x: 0.367,
                y: 0.605,
                width: 0.31,
                height: 0.03,
                angle: 0.0,
                enabled: true,
                open_ratio: open,
                target_temp: 22.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 4,
                kind: FixtureKind::FloorHeat,
                x: 0.367,
                y: 0.678,
                width: 0.31,
                height: 0.03,
                angle: 0.0,
                enabled: true,
                open_ratio: 1.0,
                target_temp: -18.0,
                power: evap_pwr,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
        ]
    };

    // Pre-chill both closed freezers symmetrically to -18C
    s.set_fixtures(vec![
        Fixture { id: 1, kind: FixtureKind::Door, x: 0.355, y: 0.344, width: 0.255, height: 0.03, angle: std::f32::consts::FRAC_PI_2, enabled: true, open_ratio: 0.0, target_temp: 22.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 2, kind: FixtureKind::FloorHeat, x: 0.26, y: 0.344, width: 0.16, height: 0.15, angle: 0.0, enabled: true, open_ratio: 1.0, target_temp: -18.0, power: 2.8, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 3, kind: FixtureKind::Door, x: 0.367, y: 0.605, width: 0.31, height: 0.03, angle: 0.0, enabled: true, open_ratio: 0.0, target_temp: 22.0, power: 1.0, ac_mode: AcMode::Cool, auto_swing: false },
        Fixture { id: 4, kind: FixtureKind::FloorHeat, x: 0.367, y: 0.652, width: 0.31, height: 0.075, angle: 0.0, enabled: true, open_ratio: 1.0, target_temp: -18.0, power: 2.8, ac_mode: AcMode::Cool, auto_swing: false },
    ]);
    s.reset_fields(22.0, 48.0);
    for _ in 0..160 {
        s.step(1.0 / 60.0);
    }
    let a0 = s.sample_point(0.275, 0.344)[3];
    let b0 = s.sample_point(0.367, 0.652)[3];
    // Open both doors simultaneously with equal real plugged-in evaporator power (0.65)
    s.set_fixtures(make_fixtures(1.0, 0.65));
    for _ in 0..720 {
        s.step(1.0 / 60.0);
    }
    let a1 = s.sample_point(0.275, 0.344)[3];
    let a_flr = s.sample_point(0.47, 0.418)[3];
    let b1 = s.sample_point(0.367, 0.652)[3];
    let b_flr = s.sample_point(0.62, 0.678)[3];
    eprintln!(
        "freezer_duel_9x16: pre(A={a0:.1}C, B={b0:.1}C) -> open12s(A={a1:.1}C flrA={a_flr:.1}C | B={b1:.1}C flrB={b_flr:.1}C)"
    );
    assert!(a0 < -15.0 && b0 < -15.0, "Both freezers should pre-chill near -18C: A={a0:.1}, B={b0:.1}");
    assert!(
        a1 > b1 + 10.0,
        "Upright freezer A should lose far more cold air than chest freezer B: A={a1:.1}C vs B={b1:.1}C"
    );
    assert!(
        a_flr < b_flr - 3.0,
        "Kitchen A floor should get chilled by sinking cold waterfall vs Kitchen B floor: {a_flr:.1}C vs {b_flr:.1}C"
    );
}

#[test]
fn ceiling_fan_9x16_winter_reverse_warms_sofa_and_cuts_draft() {
    let mut s = FluidSolver::new(144, 256);
    s.clear_walls();
    s.set_solid_ground_y(0.68);
    s.env.domain_width_m = 6.0;
    s.env.outdoor_temp = 0.0;
    s.env.outdoor_rh = 60.0;
    s.env.wind_speed = 0.0;
    s.env.vorticity = 1.9;
    s.env.insulation = 0.88;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 1.75;

    for &(x0, y0, x1, y1) in &[
        (0.125, 0.34, 0.875, 0.34),
        (0.125, 0.68, 0.875, 0.68),
        (0.125, 0.34, 0.125, 0.68),
        (0.875, 0.34, 0.875, 0.68),
    ] {
        s.paint_wall_segment(x0, y0, x1, y1, 2.0, true);
    }

    let make_fixtures = |fan_angle: f32, fan_power: f32, fan_on: bool| -> Vec<Fixture> {
        vec![
            Fixture {
                id: 1,
                kind: FixtureKind::Ac,
                x: 0.50,
                y: 0.43,
                width: 0.30,
                height: 0.025,
                angle: fan_angle,
                enabled: fan_on,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: fan_power,
                ac_mode: AcMode::Fan,
                auto_swing: false,
            },
            Fixture {
                id: 2,
                kind: FixtureKind::Heater,
                x: 0.255,
                y: 0.63,
                width: 0.12,
                height: 0.03,
                angle: 0.0,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 39.0,
                power: 1.25,
                ac_mode: AcMode::Heat,
                auto_swing: false,
            },
            Fixture {
                id: 3,
                kind: FixtureKind::Window,
                x: 0.875,
                y: 0.522,
                width: 0.20,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: 0.0,
                target_temp: 0.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
        ]
    };

    // Warmup radiator first to build ceiling heat layer, then run Summer Mode (strong downward blast)
    s.set_fixtures(make_fixtures(std::f32::consts::FRAC_PI_2, 3.6, false));
    s.reset_fields(17.0, 48.0);
    for _ in 0..240 {
        s.step(1.0 / 60.0);
    }
    s.set_fixtures(make_fixtures(std::f32::consts::FRAC_PI_2, 3.6, true));
    for _ in 0..360 {
        s.step(1.0 / 60.0);
    }
    let ceil_sum = s.sample_point(0.50, 0.372);
    let sofa_sum = s.sample_point(0.455, 0.615);

    // Flip to Winter Mode (gentle upward pull on low)
    s.set_fixtures(make_fixtures(-std::f32::consts::FRAC_PI_2, 1.5, true));
    for _ in 0..600 {
        s.step(1.0 / 60.0);
    }
    let ceil_win = s.sample_point(0.50, 0.372);
    let sofa_win = s.sample_point(0.455, 0.615);
    let wall_r = s.sample_point(0.81, 0.49);
    eprintln!(
        "ceiling_fan_9x16: summer(ceil={:.1}C, sofa={:.1}C spd={:.2}m/s) -> winter(ceil={:.1}C, sofa={:.1}C spd={:.2}m/s, wallR={:.1}C)",
        ceil_sum[3], sofa_sum[3], sofa_sum[2],
        ceil_win[3], sofa_win[3], sofa_win[2], wall_r[3]
    );
    assert!(
        sofa_win[3] > sofa_sum[3] + 1.5,
        "Winter reverse mode should warm the sofa: {:.1}C -> {:.1}C",
        sofa_sum[3],
        sofa_win[3]
    );
    assert!(
        sofa_win[2] < sofa_sum[2] * 0.75,
        "Winter reverse mode should significantly cut chilly draft speed on the sofa: {:.2} -> {:.2} m/s",
        sofa_sum[2],
        sofa_win[2]
    );
}

#[test]
fn air_curtain_9x16_blocks_outdoor_heat_with_doors_wide_open() {
    let mut s = FluidSolver::new(144, 256);
    s.clear_walls();
    s.set_solid_ground_y(0.718);
    s.set_solid_ceiling_y(0.19);
    s.env.domain_width_m = 6.5;
    s.env.outdoor_temp = 38.0;
    s.env.outdoor_rh = 42.0;
    s.env.wind_speed = 1.0;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 0.85;
    s.env.insulation = 0.98;
    s.env.gravity_mode = true;
    s.env.thermal_speed = 1.15;

    for &(x0, y0, x1, y1, th) in &[
        // Store A (TOP: u 0.34..0.885, v 0.195..0.442)
        (0.34, 0.195, 0.885, 0.195, 2.4),
        (0.885, 0.195, 0.885, 0.442, 2.4),
        (0.34, 0.195, 0.34, 0.442, 2.2),
        (0.02, 0.442, 0.98, 0.442, 2.4),
        // Thick triple-layer insulated inter-floor slab separating A and B
        (0.02, 0.451, 0.98, 0.451, 3.0),
        (0.02, 0.463, 0.98, 0.463, 3.0),
        (0.02, 0.474, 0.98, 0.474, 3.0),
        // Store B (BOTTOM: u 0.34..0.885, v 0.480..0.710)
        (0.34, 0.480, 0.885, 0.480, 2.4),
        (0.885, 0.480, 0.885, 0.710, 2.4),
        (0.34, 0.480, 0.34, 0.710, 2.2),
        (0.02, 0.710, 0.98, 0.710, 2.4),
    ] {
        s.paint_wall_segment(x0, y0, x1, y1, th, true);
    }

    let make_fx = |open: f32| {
        vec![
            Fixture {
                id: 1,
                kind: FixtureKind::Door,
                x: 0.34,
                y: 0.355,
                width: 0.30,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: open,
                target_temp: 38.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 2,
                kind: FixtureKind::Door,
                x: 0.34,
                y: 0.625,
                width: 0.295,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2,
                enabled: true,
                open_ratio: open,
                target_temp: 38.0,
                power: 1.0,
                ac_mode: AcMode::Cool,
                auto_swing: false,
            },
            Fixture {
                id: 3,
                kind: FixtureKind::Ac,
                x: 0.362,
                y: 0.544,
                width: 0.10,
                height: 0.03,
                angle: std::f32::consts::FRAC_PI_2 + 0.18,
                enabled: true,
                open_ratio: 1.0,
                target_temp: 20.0,
                power: 6.0,
                ac_mode: AcMode::Fan,
                auto_swing: false,
            },
        ]
    };

    s.set_fixtures(make_fx(0.0));
    s.reset_fields(20.0, 48.0);
    for _ in 0..90 {
        s.step(1.0 / 60.0);
    }
    s.set_fixtures(make_fx(1.0));
    for _ in 0..1440 {
        s.step(1.0 / 60.0);
    }
    let a_end = s.sample_point(0.61, 0.34)[3];
    let b_end = s.sample_point(0.61, 0.61)[3];
    eprintln!("air_curtain_9x16 (24s open): Store A={a_end:.1}C vs Store B={b_end:.1}C (delta={:.1}C)", a_end - b_end);
    assert!(
        a_end > 31.0 && b_end < 25.0 && a_end > b_end + 8.0,
        "Uncooled air curtain should keep Store B far cooler than Store A: A={a_end:.1}C vs B={b_end:.1}C"
    );
    // Verify solid_ceiling_y = 0.19 keeps all cells above the top title cutoff solid with zero velocity
    for j in 0..s.ny {
        if (j as f32 + 0.5) / (s.ny as f32) < 0.19 {
            for x in 0..s.nx {
                let idx = j * s.nx + x;
                assert_eq!(s.solid[idx], 1, "Cell ({x},{j}) above solid_ceiling_y must be solid");
                assert_eq!(s.u[idx], 0.0, "Cell ({x},{j}) above solid_ceiling_y must have u=0");
                assert_eq!(s.v[idx], 0.0, "Cell ({x},{j}) above solid_ceiling_y must have v=0");
            }
        }
    }
}
