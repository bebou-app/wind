//! TDD & non-regression suite for GitHub Tickets #3 & #4:
//! - #3 Crossbar air-gap channel preservation (3–5 open cells at 288×512 & 240×150 web grid,
//!      stripping thin 2D-dam crossbar feet, stable high-speed jetting flow without NaN/divergence)
//! - #4 Rolling-road moving ground boundary (`u = U_inf` along ground slab, reduced boundary-layer
//!      thickening vs stationary no-slip floor, explicit speed override, zero-regression default)

mod common;

use common::{
    assert_all_fields_finite, build_roofbox_reference_rgba, measure_vertical_gap_at_col,
    rasterize_cylinder_mask,
};
use wind_engine::fluid::FluidSolver;
use wind_engine::plan::{
    measure_air_gap, preserve_air_gap_channel, rasterize_alpha_mask, AlphaMaskParams,
    MIN_AIR_GAP_CELLS,
};
use wind_engine::WindEngine;

#[test]
fn t3_min_air_gap_constant_and_diagnostic_distinguishes_bridged_vs_open() {
    assert_eq!(MIN_AIR_GAP_CELLS, 3, "Documented minimum crossbar air-gap must be 3 cells");

    let (nx, ny) = (120, 80);
    let mut mask = vec![0u8; nx * ny];
    // Lower car roof: x in 30..90, y in 44..60
    for y in 44..60 {
        for x in 30..90 {
            mask[y * nx + x] = 1;
        }
    }
    // Upper roof box: x in 40..80, y in 30..40 -> 4 open rows (y = 40, 41, 42, 43)
    for y in 30..40 {
        for x in 40..80 {
            mask[y * nx + x] = 1;
        }
    }

    let open_rep = measure_air_gap(&mask, nx, ny, 2, ny - 2, MIN_AIR_GAP_CELLS);
    assert_eq!(open_rep.min_gap_cells, 4);
    assert_eq!(open_rep.bridged_columns, 0);
    assert!(open_rep.meets_min_gap, "Unbridged 4-cell gap must satisfy MIN_AIR_GAP_CELLS");

    // Insert a 2-cell-wide crossbar foot dam at x = 55..57
    for y in 40..44 {
        for x in 55..57 {
            mask[y * nx + x] = 1;
        }
    }
    let bridged_rep = measure_air_gap(&mask, nx, ny, 2, ny - 2, MIN_AIR_GAP_CELLS);
    assert!(
        !bridged_rep.meets_min_gap && bridged_rep.bridged_columns >= 2,
        "2D-dam crossbar foot must be detected as bridged: {bridged_rep:?}"
    );

    // Run preserve_air_gap_channel -> removes the 2-cell dam and restores >= 4-cell channel
    let fixed_rep = preserve_air_gap_channel(&mut mask, nx, ny, 2, ny - 2, 4, 4);
    assert!(
        fixed_rep.meets_min_gap && fixed_rep.bridged_columns == 0 && fixed_rep.min_gap_cells >= 4,
        "preserve_air_gap_channel must clear thin crossbar foot and guarantee >=4 cells: {fixed_rep:?}"
    );
}

#[test]
fn t3_real_roofbox_geometry_288x512_preserves_3_to_5_cell_channel_for_both_orientations() {
    // Matches exact Studio ep23 dimensions: 288x512 grid, MODEL_H_V=0.092 (48 cells tall),
    // source aspect 2353x986 with 31px gap & 39px/55px crossbar feet (reported in #9).
    let (nx, ny) = (288, 512);
    let u0 = 0.153f32;
    let u1 = 0.545f32;
    let v0 = 0.343f32;
    let v1 = 0.435f32;

    for (label, backwards) in [("forward", false), ("backwards", true)] {
        let (rgba, img_w, img_h) = build_roofbox_reference_rgba(2, backwards);

        // First verify naive rasterization (min_gap=0, max_bridge=0) reproduces the #23 bug (< 3 cells or bridged)
        let (_naive_mask, naive_rep) = rasterize_alpha_mask(
            &rgba,
            img_w,
            img_h,
            nx,
            ny,
            AlphaMaskParams {
                u0,
                v0,
                u1,
                v1,
                alpha_thresh: 128,
                erode_passes: 1,
                min_gap_cells: 0,
                max_bridge_width_cells: 0,
            },
        );
        assert!(
            !naive_rep.meets_min_gap || naive_rep.min_gap_cells < MIN_AIR_GAP_CELLS,
            "{label}: naive rasterization should reproduce ep23 choked channel (<3 cells or bridged), got {naive_rep:?}"
        );

        // Now rasterize with crossbar air-gap preservation enabled (target 4 cells, within 3..=5)
        let (mask, rep) = rasterize_alpha_mask(
            &rgba,
            img_w,
            img_h,
            nx,
            ny,
            AlphaMaskParams {
                u0,
                v0,
                u1,
                v1,
                alpha_thresh: 128,
                erode_passes: 1,
                min_gap_cells: 4,
                max_bridge_width_cells: 4,
            },
        );

        eprintln!(
            "T3 ROOFBOX {label} (288x512): naive={naive_rep:?} -> preserved={rep:?}"
        );

        assert!(
            rep.meets_min_gap && rep.bridged_columns == 0,
            "{label}: preserved mask must have zero bridged columns and meet min gap: {rep:?}"
        );
        assert!(
            (3..=5).contains(&rep.min_gap_cells),
            "{label}: preserved 288x512 channel must be 3..=5 cells, got {}",
            rep.min_gap_cells
        );
        assert!(
            rep.open_columns >= 20,
            "{label}: roofbox channel should span full box underside (>=20 cols), got {}",
            rep.open_columns
        );

        // Independently verify midpoint column has open air between roof and box
        let mid_x = (((u0 + u1) * 0.56) * nx as f32).round() as usize;
        let y_min = ((v0 - 0.01) * ny as f32).max(2.0) as usize;
        let y_max = ((v1 + 0.01) * ny as f32).min((ny - 2) as f32) as usize;
        let col_gap = measure_vertical_gap_at_col(&mask, nx, mid_x, y_min, y_max);
        assert!(
            matches!(col_gap, Some(g) if (3..=6).contains(&g)),
            "{label}: independent mid-column check expected 3..=6 open cells, got {col_gap:?}"
        );
    }
}

#[test]
fn t3_high_speed_jetting_flow_passes_through_preserved_channel_without_nan() {
    // Test on standard web grid (240x150) where vehicle occupies realistic cross-section height
    let (nx, ny) = (240, 150);
    let (rgba, img_w, img_h) = build_roofbox_reference_rgba(4, false);

    let (mask, rep) = rasterize_alpha_mask(
        &rgba,
        img_w,
        img_h,
        nx,
        ny,
        AlphaMaskParams {
            u0: 0.20,
            v0: 0.34,
            u1: 0.72,
            v1: 0.80,
            alpha_thresh: 128,
            erode_passes: 1,
            min_gap_cells: 4,
            max_bridge_width_cells: 5,
        },
    );
    assert!(
        rep.meets_min_gap && rep.min_gap_cells >= 3 && rep.bridged_columns == 0,
        "Web grid 240x150 roofbox must preserve >=3-cell open channel: {rep:?}"
    );

    let mut s = FluidSolver::new(nx, ny);
    s.clear_walls();
    s.set_solid_ground_y(0.81);
    s.set_moving_ground(true);
    s.set_base_wall_mask(&mask);
    let solver_rep = s.measure_air_gap();
    assert!(
        solver_rep.meets_min_gap && solver_rep.min_gap_cells >= 3,
        "FluidSolver::measure_air_gap must report preserved channel: {solver_rep:?}"
    );

    s.env.domain_width_m = 8.0;
    s.env.wind_speed = 12.0; // High-speed highway flow (triggers CFL substepping!)
    s.env.wind_angle = 0.0;
    s.env.vorticity = 1.6;
    s.env.gravity_mode = false;
    s.reset_fields(20.0, 50.0);

    for _ in 0..180 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "t3_high_speed_crossbar_jet");

    // Find the exact open channel cells under the roofbox mid-span and measure streamwise jet speed
    let mid_x = (0.48 * nx as f32).round() as usize;
    let mut channel_u_max = 0.0f32;
    let mut channel_cells = 0usize;
    let mut in_box = false;
    for y in (0.34 * ny as f32) as usize..(0.78 * ny as f32) as usize {
        let solid = s.solid[y * nx + mid_x] == 1;
        if solid && !in_box {
            in_box = true;
        } else if !solid && in_box {
            channel_cells += 1;
            channel_u_max = channel_u_max.max(s.u[y * nx + mid_x]);
        } else if solid && channel_cells > 0 {
            break;
        }
    }

    eprintln!(
        "T3 JETTING FLOW (240x150, U=12m/s): channel_cells={channel_cells} peak_jet_u={channel_u_max:.2}m/s stats_gap={:.1} Cd={:.3} Cl={:+.3}",
        s.stats_buf[22], s.stats_buf[16], s.stats_buf[19]
    );

    assert!(
        channel_cells >= 3,
        "Expected >=3 open fluid cells inside roofbox gap at mid_x={mid_x}, found {channel_cells}"
    );
    assert!(
        channel_u_max > 2.5,
        "High-speed airflow must visibly jet through the preserved crossbar channel (>2.5 m/s), got {channel_u_max:.2} m/s"
    );
    assert!(
        s.stats_buf[22] >= 3.0,
        "stats_buf[22] must expose min_air_gap_cells >= 3, got {}",
        s.stats_buf[22]
    );
}

#[test]
fn t4_rolling_road_reduces_ground_boundary_layer_thickening_vs_stationary_floor() {
    let run_floor = |moving: bool| -> (FluidSolver, Vec<f32>, f32) {
        let (nx, ny) = (180, 100);
        let mut s = FluidSolver::new(nx, ny);
        s.clear_walls();
        s.set_solid_ground_y(0.78);
        s.set_moving_ground(moving);
        s.env.domain_width_m = 10.0;
        s.env.wind_speed = 10.0;
        s.env.wind_angle = 0.0;
        s.env.vorticity = 0.0; // Pure viscous/advective boundary-layer comparison
        s.env.viscosity = 0.012; // Clear measurable boundary layer over 10m deck
        s.env.gravity_mode = false;
        s.reset_fields(20.0, 50.0);

        for _ in 0..220 {
            s.step(1.0 / 60.0);
        }
        assert_all_fields_finite(&s, if moving { "t4_moving" } else { "t4_stationary" });

        // Find first solid ground row
        let ground_y = (0..ny)
            .find(|&y| s.solid[y * nx + nx / 2] == 1)
            .expect("ground slab must exist");

        // Sample boundary-layer u(dy) at downstream station x = 0.72 * nx for dy = 1..=5 cells above floor
        let x_probe = (0.72 * nx as f32).round() as usize;
        let mut profile = Vec::new();
        let mut deficit_sum = 0.0f32;
        let u_inf = s.u[(ground_y - 25) * nx + x_probe].max(1.0);
        for dy in 1..=5 {
            let u_val = s.u[(ground_y - dy) * nx + x_probe];
            profile.push(u_val);
            deficit_sum += (u_inf - u_val).max(0.0) / u_inf;
        }
        (s, profile, deficit_sum)
    };

    let (s_stat, prof_stat, deficit_stat) = run_floor(false);
    let (s_roll, prof_roll, deficit_roll) = run_floor(true);

    eprintln!(
        "T4 BOUNDARY LAYER (U=10m/s, dy=1..5): stationary={prof_stat:.2?} (deficit={deficit_stat:.3}) | rolling={prof_roll:.2?} (deficit={deficit_roll:.3})"
    );

    // Ground telemetry & default zero-regression
    assert_eq!(s_stat.effective_ground_speed(), 0.0);
    assert_eq!(s_stat.stats_buf[23], 0.0);
    assert!((s_roll.effective_ground_speed() - 10.0).abs() < 1e-4);
    assert!((s_roll.stats_buf[23] - 10.0).abs() < 1e-4);

    // Verify ground cells themselves carry u = 0 (stationary) vs u = U_inf (rolling)
    let ground_row = (s_stat.ny - 4) * s_stat.nx;
    assert_eq!(s_stat.u[ground_row + 90], 0.0, "Stationary ground slab must keep u=0");
    assert!(
        (s_roll.u[ground_row + 90] - 10.0).abs() < 1e-4,
        "Rolling-road ground slab must carry tangential u = U_inf = 10.0, got {}",
        s_roll.u[ground_row + 90]
    );

    // Primary physics assertion: rolling road eliminates/strongly reduces ground boundary-layer thickening!
    assert!(
        prof_roll[0] > prof_stat[0] + 1.5,
        "1-cell-above-ground flow must be markedly faster with rolling road ({:.2} m/s) than stationary no-slip ({:.2} m/s)",
        prof_roll[0], prof_stat[0]
    );
    assert!(
        deficit_roll < deficit_stat * 0.45,
        "Rolling road must cut ground boundary-layer velocity deficit by >55%: rolling={deficit_roll:.3} vs stationary={deficit_stat:.3}"
    );
}

#[test]
fn t4_rolling_road_boosts_vehicle_underbody_flow_and_supports_explicit_speed_override() {
    let run_car = |moving: bool| -> (f32, f32) {
        let (nx, ny) = (180, 100);
        let mut s = FluidSolver::new(nx, ny);
        s.clear_walls();
        s.set_solid_ground_y(0.80); // ground at y = 80
        // Simple ground-effect vehicle chassis hovering 6 cells above road (y = 56..74, x = 54..122)
        let mut mask = vec![0u8; nx * ny];
        for y in 56..74 {
            for x in 54..122 {
                mask[y * nx + x] = 1;
            }
        }
        s.set_base_wall_mask(&mask);
        s.set_moving_ground(moving);
        s.env.domain_width_m = 9.0;
        s.env.wind_speed = 10.0;
        s.env.wind_angle = 0.0;
        s.env.vorticity = 1.2;
        s.env.viscosity = 0.010;
        s.env.gravity_mode = false;
        s.reset_fields(20.0, 50.0);

        for _ in 0..180 {
            s.step(1.0 / 60.0);
        }
        assert_all_fields_finite(&s, "t4_underbody_car");

        // Average underbody flow speed in the 6-cell channel under chassis (y = 75..79, x = 70..110)
        let mut sum_u = 0.0f32;
        let mut cnt = 0u32;
        for y in 75..79 {
            for x in 70..110 {
                sum_u += s.u[y * nx + x];
                cnt += 1;
            }
        }
        let aero = s.compute_aero_forces();
        (sum_u / cnt as f32, aero.cd)
    };

    let (under_stat, cd_stat) = run_car(false);
    let (under_roll, cd_roll) = run_car(true);
    eprintln!(
        "T4 VEHICLE UNDERBODY: stationary u={under_stat:.2}m/s (Cd={cd_stat:.3}) | rolling-road u={under_roll:.2}m/s (Cd={cd_roll:.3})"
    );
    assert!(
        under_roll > under_stat + 0.5,
        "Rolling road must increase underbody airflow speed vs stationary floor: {under_roll:.2} vs {under_stat:.2} m/s"
    );

    // Explicit speed override check
    let mut s = FluidSolver::new(120, 80);
    s.set_solid_ground_y(0.85);
    s.env.wind_speed = 10.0;
    s.env.wind_angle = 0.0;
    s.set_moving_ground_speed(6.5);
    assert!((s.effective_ground_speed() - 6.5).abs() < 1e-4);
    s.set_moving_ground(true);
    assert!((s.effective_ground_speed() - 10.0).abs() < 1e-4);
    s.set_moving_ground(false);
    assert_eq!(s.effective_ground_speed(), 0.0);
}

#[test]
fn t3_preserve_air_gap_leaves_single_unstacked_body_intact() {
    let (nx, ny) = (120, 80);
    let orig = rasterize_cylinder_mask(nx, ny, 50.0, 40.0, 12.0);
    let mut mask = orig.clone();
    let rep = preserve_air_gap_channel(&mut mask, nx, ny, 2, ny - 2, 4, 4);
    assert_eq!(mask, orig, "Unstacked single body must not be modified by preserve_air_gap_channel");
    assert_eq!(rep.stacked_columns, 0);
    assert_eq!(rep.min_gap_cells, 0);
    assert!(!rep.meets_min_gap);
}

#[test]
fn t3_high_res_288x512_roofbox_channel_jetting_stability_and_aero_forces() {
    let (nx, ny) = (288, 512);
    let (rgba, img_w, img_h) = build_roofbox_reference_rgba(4, false);
    let (mask, rep) = rasterize_alpha_mask(
        &rgba,
        img_w,
        img_h,
        nx,
        ny,
        AlphaMaskParams {
            u0: 0.153,
            v0: 0.343,
            u1: 0.545,
            v1: 0.435,
            alpha_thresh: 128,
            erode_passes: 1,
            min_gap_cells: 4,
            max_bridge_width_cells: 4,
        },
    );
    assert!(rep.meets_min_gap && (3..=5).contains(&rep.min_gap_cells));

    let mut s = FluidSolver::new(nx, ny);
    s.clear_walls();
    s.set_solid_ceiling_y(0.195);
    s.set_solid_ground_y(0.435);
    s.set_base_wall_mask(&mask);
    s.set_moving_ground(true);
    s.env.domain_width_m = 7.2;
    s.env.wind_speed = 10.0;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 1.4;
    s.reset_fields(20.0, 50.0);

    for _ in 0..90 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "t3_288x512_roofbox_jet");

    // Measure open channel jet speed at mid-box column on 288x512
    let mid_x = (0.37 * nx as f32).round() as usize;
    let y0 = (0.340 * ny as f32) as usize;
    let y1 = (0.435 * ny as f32) as usize;
    let mut in_box = false;
    let mut gap_cells = 0usize;
    let mut peak_jet_u = 0.0f32;
    for y in y0..y1 {
        let solid = s.solid[y * nx + mid_x] == 1;
        if solid && !in_box {
            in_box = true;
        } else if !solid && in_box {
            gap_cells += 1;
            peak_jet_u = peak_jet_u.max(s.u[y * nx + mid_x]);
        } else if solid && gap_cells > 0 {
            break;
        }
    }
    let aero = s.compute_aero_forces_in_rect(0.12, 0.22, 0.60, 0.434);
    eprintln!(
        "T3 288x512 STUDIO GRID (U=10m/s): gap_cells={gap_cells} peak_jet_u={peak_jet_u:.2}m/s Cd={:.3} (front={:.3}+rear={:.3}) Cl={:+.3}",
        aero.cd, aero.cd_front, aero.cd_rear, aero.cl
    );
    assert!(gap_cells >= 3, "Expected >=3 open cells in 288x512 channel, got {gap_cells}");
    assert!(peak_jet_u > 1.5, "Expected high-speed jetting flow in 288x512 channel, got {peak_jet_u:.2}m/s");
    assert!(aero.cd > 0.0 && aero.cd.is_finite() && aero.cl.is_finite());
}

#[test]
fn t4_wasm_facade_wind_engine_exposes_tickets_1_to_4_methods() {
    let mut eng = WindEngine::new(120, 80);
    assert_eq!(eng.stats_len(), 24, "WindEngine::stats_len() must expose 24 floats");
    eng.set_environment(10.0, 20.0, 50.0, 8.0, 0.0, 1.4, 0.8, false, 1.0);
    eng.set_solid_ground_y(0.82);

    // Paint stacked vehicle roof + roofbox with a thin 2-cell crossbar foot bridge
    eng.paint_wall_segment(0.25, 0.66, 0.72, 0.66, 3.0, true); // roof
    eng.paint_wall_segment(0.32, 0.56, 0.64, 0.56, 2.0, true); // roofbox
    eng.paint_wall_segment(0.48, 0.56, 0.48, 0.66, 1.0, true); // thin crossbar bridge

    let preserved_gap = eng.preserve_air_gap(4, 4);
    assert!(
        preserved_gap >= 3 && eng.measure_air_gap_cells() >= 3,
        "WindEngine::preserve_air_gap must open bridged crossbar channel: got {preserved_gap}"
    );

    assert_eq!(eng.effective_ground_speed(), 0.0);
    eng.set_moving_ground(true);
    assert!((eng.effective_ground_speed() - 8.0).abs() < 1e-4);
    eng.set_moving_ground_speed(5.5);
    assert!((eng.effective_ground_speed() - 5.5).abs() < 1e-4);

    eng.reset_fields(20.0, 50.0);
    eng.step(1.0 / 60.0, 2);

    // Read zero-copy stats_buf slice directly via pointer to confirm WASM ABI
    let stats = unsafe { std::slice::from_raw_parts(eng.stats_ptr() as *const f32, eng.stats_len()) };
    assert!(stats.iter().all(|v| v.is_finite()), "All 24 WASM stats_buf entries must be finite");
    assert!(stats[22] >= 3.0, "WASM stats[22] min_air_gap_cells must be >=3, got {}", stats[22]);
    assert!((stats[23] - 5.5).abs() < 1e-4, "WASM stats[23] moving_ground_speed must be 5.5, got {}", stats[23]);
}
