//! TDD & non-regression suite for GitHub Tickets #1 & #2:
//! - #1 Integrated total pressure drag (`F_x = ∫ p · n_x ds`, `Cd`, front stagnation + rear wake suction)
//! - #2 Net vertical lift vs. downforce (`F_y = ∫ p · n_y ds`, `Cl`, force vector `(F_x, F_y)`)

mod common;

use common::{
    assert_all_fields_finite, measure_frontal_height_cells, measure_step_ms, rasterize_airfoil_mask,
    rasterize_cylinder_mask, rasterize_teardrop_mask,
};
use wind_engine::fluid::{AeroForces, FluidSolver, DEFAULT_NX, DEFAULT_NY, STATS_LEN};

fn configure_open_wind_tunnel(s: &mut FluidSolver, wind_speed: f32) {
    s.env.domain_width_m = 10.0;
    s.env.outdoor_temp = 20.0;
    s.env.outdoor_rh = 50.0;
    s.env.wind_speed = wind_speed;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 1.4;
    s.env.gravity_mode = false;
}

fn run_mask_in_tunnel(nx: usize, ny: usize, mask: &[u8], wind_speed: f32, steps: usize) -> (FluidSolver, AeroForces) {
    let mut s = FluidSolver::new(nx, ny);
    s.clear_walls();
    s.set_base_wall_mask(mask);
    configure_open_wind_tunnel(&mut s, wind_speed);
    s.reset_fields(20.0, 50.0);
    for _ in 0..steps {
        s.step(1.0 / 60.0);
    }
    let forces = s.compute_aero_forces();
    (s, forces)
}

#[test]
fn t1_bluff_cylinder_has_higher_total_cd_than_streamlined_teardrop_at_equal_height() {
    let (nx, ny) = (200, 120);
    let diameter = 22.0f32; // Identical frontal height for both shapes
    let cyl_mask = rasterize_cylinder_mask(nx, ny, 70.0, 60.0, diameter * 0.5);
    let tear_mask = rasterize_teardrop_mask(nx, ny, 56.0, 60.0, 68.0, diameter);

    let cyl_h = measure_frontal_height_cells(&cyl_mask, nx, 2, ny - 2);
    let tear_h = measure_frontal_height_cells(&tear_mask, nx, 2, ny - 2);
    assert!(
        cyl_h.abs_diff(tear_h) <= 1,
        "Cylinder ({cyl_h} cells) and teardrop ({tear_h} cells) must share identical frontal height"
    );

    let (s_cyl, f_cyl) = run_mask_in_tunnel(nx, ny, &cyl_mask, 8.0, 200);
    let (s_tear, f_tear) = run_mask_in_tunnel(nx, ny, &tear_mask, 8.0, 200);

    assert_all_fields_finite(&s_cyl, "t1_cylinder");
    assert_all_fields_finite(&s_tear, "t1_teardrop");

    eprintln!(
        "T1 DRAG: cylinder(h={}) Cd={:.3} (front={:.3} + rear={:.3}) Fx={:.2}N/m | teardrop(h={}) Cd={:.3} (front={:.3} + rear={:.3}) Fx={:.2}N/m",
        f_cyl.ref_height_cells, f_cyl.cd, f_cyl.cd_front, f_cyl.cd_rear, f_cyl.force_x,
        f_tear.ref_height_cells, f_tear.cd, f_tear.cd_front, f_tear.cd_rear, f_tear.force_x
    );

    // Contract invariants
    assert_eq!(STATS_LEN, 24, "STATS_LEN must be extended to 24");
    assert!(f_cyl.surface_faces > 40 && f_tear.surface_faces > 40);
    assert!(f_cyl.cd > 0.0 && f_tear.cd > 0.0, "Both obstacles must exhibit positive pressure drag");
    assert!(
        (f_cyl.cd - (f_cyl.cd_front + f_cyl.cd_rear)).abs() < 1e-4,
        "cd ({}) must equal cd_front ({}) + cd_rear ({})",
        f_cyl.cd, f_cyl.cd_front, f_cyl.cd_rear
    );
    assert!(
        (f_cyl.force_x - (f_cyl.force_x_front + f_cyl.force_x_rear)).abs() < 1e-3,
        "force_x must equal force_x_front + force_x_rear"
    );
    assert!(
        f_cyl.cd_front > 0.0 && f_cyl.cd_rear > 0.0,
        "Bluff cylinder must have both positive front stagnation ({:.3}) and positive rear wake suction ({:.3})",
        f_cyl.cd_front, f_cyl.cd_rear
    );

    // Primary aerodynamic physics assertion: bluff cylinder > streamlined teardrop at identical frontal height
    assert!(
        f_cyl.cd > f_tear.cd * 1.35,
        "Bluff cylinder Cd ({:.3}) must significantly exceed streamlined teardrop Cd ({:.3}) at equal frontal height",
        f_cyl.cd, f_tear.cd
    );

    // Zero-copy stats_buf[16..22] must match compute_aero_forces()
    assert!((s_cyl.stats_buf[16] - f_cyl.cd).abs() < 1e-4, "stats_buf[16] must match cd");
    assert!((s_cyl.stats_buf[17] - f_cyl.cd_front).abs() < 1e-4, "stats_buf[17] must match cd_front");
    assert!((s_cyl.stats_buf[18] - f_cyl.cd_rear).abs() < 1e-4, "stats_buf[18] must match cd_rear");
    assert!((s_cyl.stats_buf[19] - f_cyl.cl).abs() < 1e-4, "stats_buf[19] must match cl");
    assert!((s_cyl.stats_buf[20] - f_cyl.force_x).abs() < 1e-3, "stats_buf[20] must match force_x");
    assert!((s_cyl.stats_buf[21] - f_cyl.force_y).abs() < 1e-3, "stats_buf[21] must match force_y");
}

#[test]
fn t1_zero_wind_and_empty_domain_return_clean_zero_forces() {
    // 1. Obstacle present, wind_speed = 0.0 -> all zero, no NaN
    let mask = rasterize_cylinder_mask(120, 80, 45.0, 40.0, 8.0);
    let (s0, f0) = run_mask_in_tunnel(120, 80, &mask, 0.0, 30);
    assert_all_fields_finite(&s0, "t1_zero_wind");
    assert_eq!(f0.cd, 0.0);
    assert_eq!(f0.cl, 0.0);
    assert_eq!(f0.force_x, 0.0);
    assert_eq!(f0.force_y, 0.0);

    // 2. Empty domain with strong wind + solid ground/ceiling slabs -> slabs excluded -> all zero!
    let mut s1 = FluidSolver::new(120, 80);
    s1.clear_walls();
    s1.set_solid_ground_y(0.85);
    s1.set_solid_ceiling_y(0.15);
    configure_open_wind_tunnel(&mut s1, 8.0);
    s1.reset_fields(20.0, 50.0);
    for _ in 0..30 {
        s1.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s1, "t1_empty_domain_with_slabs");
    let f1 = s1.compute_aero_forces();
    assert_eq!(f1.surface_faces, 0, "Ground and ceiling slabs must be excluded from obstacle force integration");
    assert_eq!(f1.cd, 0.0);
    assert_eq!(f1.cl, 0.0);
}

#[test]
fn t1_region_scoped_aero_forces_isolate_stacked_ab_tunnels() {
    let (nx, ny) = (180, 220);
    let mut mask = vec![0u8; nx * ny];
    // Top tunnel A: bluff cylinder centered at (65, 65), diameter 20
    let top_cyl = rasterize_cylinder_mask(nx, ny, 65.0, 65.0, 10.0);
    // Bottom tunnel B: streamlined teardrop centered at (65, 155), diameter 20
    let bot_tear = rasterize_teardrop_mask(nx, ny, 52.0, 155.0, 62.0, 20.0);
    for i in 0..mask.len() {
        mask[i] = top_cyl[i] | bot_tear[i];
    }

    let mut s = FluidSolver::new(nx, ny);
    s.clear_walls();
    s.set_solid_ceiling_y(0.08);
    s.set_solid_ground_y(0.92);
    // Horizontal divider wall at y=0.50 separating tunnel A and tunnel B
    s.set_base_wall_mask(&mask);
    s.paint_wall_segment(0.02, 0.50, 0.98, 0.50, 1.5, true);
    configure_open_wind_tunnel(&mut s, 8.0);
    s.reset_fields(20.0, 50.0);
    for _ in 0..160 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "t1_stacked_ab");

    // Query Tunnel A (v: 0.12..0.46) and Tunnel B (v: 0.54..0.88) independently
    let fa = s.compute_aero_forces_in_rect(0.15, 0.12, 0.85, 0.46);
    let fb = s.compute_aero_forces_in_rect(0.15, 0.54, 0.85, 0.88);
    eprintln!(
        "T1 STACKED A/B: A(cyl) Cd={:.3} (front={:.3}, rear={:.3}) | B(tear) Cd={:.3} (front={:.3}, rear={:.3})",
        fa.cd, fa.cd_front, fa.cd_rear, fb.cd, fb.cd_front, fb.cd_rear
    );
    assert!(
        fa.cd > fb.cd * 1.30,
        "Region-scoped A/B query must isolate bluff Tunnel A Cd ({:.3}) > streamlined Tunnel B Cd ({:.3})",
        fa.cd, fb.cd
    );
}

#[test]
fn t2_cambered_airfoil_positive_aoa_generates_positive_lift() {
    let (nx, ny) = (200, 130);
    let aoa_rad = 10.0_f32.to_radians();
    let wing = rasterize_airfoil_mask(nx, ny, 86.0, 65.0, 66.0, 0.06, 0.40, 0.15, aoa_rad, false);

    let (s, f) = run_mask_in_tunnel(nx, ny, &wing, 9.0, 220);
    assert_all_fields_finite(&s, "t2_cambered_airfoil_lift");

    eprintln!(
        "T2 LIFT AIRFOIL (+10deg): Cl={:+.3} Cl_chord={:+.3} Fy={:+.2}N/m Cd={:.3} Fx={:.2}N/m",
        f.cl, f.cl_chord, f.force_y, f.cd, f.force_x
    );

    assert!(
        f.cl > 0.15 && f.cl_chord > 0.05 && f.force_y > 0.0,
        "Cambered airfoil at +10deg AoA must generate positive upward lift (Cl > 0): Cl={:+.3}, Cl_chord={:+.3}, Fy={:+.2}",
        f.cl, f.cl_chord, f.force_y
    );
    assert!(
        (s.stats_buf[19] - f.cl).abs() < 1e-4 && (s.stats_buf[21] - f.force_y).abs() < 1e-3,
        "stats_buf[19]/[21] must expose live Cl and Fy"
    );
}

#[test]
fn t2_inverted_rear_wing_generates_negative_lift_downforce() {
    let (nx, ny) = (200, 130);
    let aoa_rad = 12.0_f32.to_radians();
    let wing_down = rasterize_airfoil_mask(nx, ny, 86.0, 65.0, 66.0, 0.07, 0.40, 0.15, aoa_rad, true);

    let (s, f) = run_mask_in_tunnel(nx, ny, &wing_down, 9.0, 220);
    assert_all_fields_finite(&s, "t2_inverted_rear_wing");

    eprintln!(
        "T2 DOWNFORCE REAR WING (-12deg inv): Cl={:+.3} Cl_chord={:+.3} Fy={:+.2}N/m Cd={:.3} Fx={:.2}N/m",
        f.cl, f.cl_chord, f.force_y, f.cd, f.force_x
    );

    assert!(
        f.cl < -0.15 && f.cl_chord < -0.05 && f.force_y < 0.0,
        "Inverted rear wing must generate strong downforce (Cl < 0): Cl={:+.3}, Cl_chord={:+.3}, Fy={:+.2}",
        f.cl, f.cl_chord, f.force_y
    );
}

#[test]
fn t2_symmetric_teardrop_at_zero_aoa_has_near_zero_lift() {
    let (nx, ny) = (180, 120);
    let sym = rasterize_teardrop_mask(nx, ny, 52.0, 60.0, 62.0, 20.0);
    let (s, f) = run_mask_in_tunnel(nx, ny, &sym, 8.0, 180);
    assert_all_fields_finite(&s, "t2_symmetric_zero_lift");

    eprintln!(
        "T2 SYMMETRIC TEARDROP (0deg): Cl={:+.4} Cd={:.4} (|Cl|/Cd={:.3})",
        f.cl, f.cd, f.cl.abs() / f.cd.max(1e-4)
    );
    assert!(
        f.cl.abs() < 0.12 && f.cl.abs() < f.cd * 0.45,
        "Symmetric body at 0deg AoA should have near-zero net lift: Cl={:+.4}, Cd={:.4}",
        f.cl, f.cd
    );
}

#[test]
fn t1_westward_wind_preserves_positive_cd_and_negative_rolling_road_speed() {
    let (nx, ny) = (180, 110);
    let cyl = rasterize_cylinder_mask(nx, ny, 110.0, 52.0, 10.0);
    let mut s = FluidSolver::new(nx, ny);
    s.clear_walls();
    s.set_base_wall_mask(&cyl);
    s.set_solid_ground_y(0.84);
    s.env.domain_width_m = 10.0;
    s.env.wind_speed = 8.0;
    s.env.wind_angle = std::f32::consts::PI; // Blowing West (-x)
    s.env.vorticity = 1.4;
    s.set_moving_ground(true);
    s.reset_fields(20.0, 50.0);

    for _ in 0..160 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "t1_westward_wind");
    let f = s.compute_aero_forces();
    eprintln!(
        "T1 WESTWARD WIND (angle=PI): Cd={:.3} (front={:.3} + rear={:.3}) ground_u={:+.2}m/s",
        f.cd, f.cd_front, f.cd_rear, s.effective_ground_speed()
    );
    assert!(
        f.cd > 0.25 && f.cd_front > 0.0 && f.cd_rear > 0.0,
        "Westward wind must still yield positive Cd/front/rear: {f:?}"
    );
    assert!(
        (s.effective_ground_speed() + 8.0).abs() < 1e-4,
        "Rolling road must auto-track u = U_inf * cos(PI) = -8.0, got {}",
        s.effective_ground_speed()
    );
}

#[test]
fn t1_aero_integration_preserves_60fps_step_budget() {
    let mut s = FluidSolver::new(DEFAULT_NX, DEFAULT_NY);
    let cyl = rasterize_cylinder_mask(DEFAULT_NX, DEFAULT_NY, 80.0, 75.0, 16.0);
    s.set_base_wall_mask(&cyl);
    s.set_solid_ground_y(0.88);
    s.set_moving_ground(true);

    // 1. Standard 1-substep wind tunnel (4.0 m/s; peak shoulder speed stays < 7.5 m/s)
    configure_open_wind_tunnel(&mut s, 4.0);
    s.reset_fields(20.0, 50.0);
    for _ in 0..15 {
        s.step(1.0 / 60.0);
    }
    let ms_1sub = measure_step_ms(&mut s, 45);

    // 2. High-speed 2-substep highway tunnel (9.0 m/s)
    configure_open_wind_tunnel(&mut s, 9.0);
    for _ in 0..15 {
        s.step(1.0 / 60.0);
    }
    let ms_2sub = measure_step_ms(&mut s, 45);

    // 3. Dedicated aero force integration cost guard (must stay a negligible fraction of 16.67ms)
    let t_aero = std::time::Instant::now();
    let mut cd_acc = 0.0f32;
    for _ in 0..100 {
        cd_acc += s.compute_aero_forces().cd;
    }
    let ms_aero_call = t_aero.elapsed().as_secs_f64() * 1000.0 / 100.0;
    assert!(cd_acc > 0.0 && cd_acc.is_finite());

    eprintln!(
        "T1 PERF BUDGET ({DEFAULT_NX}x{DEFAULT_NY} aero + rolling-road): 1-substep={ms_1sub:.3} ms/step, 2-substep={ms_2sub:.3} ms/step, aero_integrate={ms_aero_call:.4} ms/call"
    );
    assert!(
        ms_1sub < 16.67,
        "1-substep aero + rolling-road exceeded 16.67ms (60fps) budget: {ms_1sub:.2} ms/step"
    );
    assert!(
        ms_2sub < 28.0,
        "2-substep high-speed aero + rolling-road regressed excessively under parallel load: {ms_2sub:.2} ms/step"
    );
    assert!(
        ms_aero_call < 1.5,
        "compute_aero_forces() exceeded 1.5ms/call budget: {ms_aero_call:.4} ms/call"
    );
}
