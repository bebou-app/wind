//! Non-regression baseline suite locking existing indoor CFD, psychrometrics,
//! wake telemetry, and 60 fps frame-step budget before/after tickets #1–#4.

mod common;

use common::{
    assert_all_fields_finite, build_haussmann_baseline, build_winter_radiant_baseline,
    measure_step_ms, rasterize_cylinder_mask,
};
use wind_engine::fluid::{FluidSolver, DEFAULT_NX, DEFAULT_NY};

#[test]
fn non_regression_haussmann_cross_vent_and_ac_baseline() {
    let mut s = build_haussmann_baseline(160, 100);
    let t0 = s.stats_buf[0];
    let rh0 = s.stats_buf[3];
    let indoor_cells = s.stats_buf[10];

    for _ in 0..240 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "haussmann_baseline");

    let avg_t = s.stats_buf[0];
    let avg_rh = s.stats_buf[3];
    let avg_spd = s.stats_buf[5];
    let comfort = s.stats_buf[7];
    let living = s.sample_point(0.30, 0.42);
    let bedroom = s.sample_point(0.68, 0.34);

    eprintln!(
        "BASELINE haussmann(160x100, 240 steps): indoor={indoor_cells:.0} T={t0:.2}->{avg_t:.2}C RH={rh0:.1}->{avg_rh:.1}% spd={avg_spd:.2}m/s comfort={comfort:.1}% living={:.2}C bedroom={:.2}C",
        living[3], bedroom[3]
    );

    assert!(indoor_cells > 7_000.0, "expected enclosed indoor mask, got {indoor_cells}");
    assert!(avg_t > 18.0 && avg_t < 31.0, "avg_t out of baseline band: {avg_t:.2}C");
    assert!(avg_rh > 25.0 && avg_rh < 75.0, "avg_rh out of baseline band: {avg_rh:.1}%");
    assert!(avg_spd > 0.25 && avg_spd < 4.5, "avg_spd out of baseline band: {avg_spd:.2}m/s");
    assert!(living[3] < bedroom[3] + 2.0, "AC living room should stay cool vs bedroom");
}

#[test]
fn non_regression_winter_radiant_gravity_baseline() {
    let mut s = build_winter_radiant_baseline(160, 100);
    let t0 = s.stats_buf[0];

    for _ in 0..240 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "winter_radiant_baseline");

    let avg_t = s.stats_buf[0];
    let avg_rh = s.stats_buf[3];
    let max_spd = s.stats_buf[6];
    let comfort = s.stats_buf[7];
    let near_glass = s.sample_point(0.18, 0.48)[3];
    let mid_room = s.sample_point(0.52, 0.55)[3];

    eprintln!(
        "BASELINE winter_radiant(160x100, 240 steps): T={t0:.2}->{avg_t:.2}C RH={avg_rh:.1}% max_spd={max_spd:.2}m/s comfort={comfort:.1}% glass={near_glass:.2}C mid={mid_room:.2}C"
    );

    assert!(
        avg_t > t0 + 1.5 && avg_t < t0 + 6.0,
        "radiant floor + radiator must warm winter room within baseline band: {t0:.2} -> {avg_t:.2}"
    );
    assert!(avg_rh < 62.0, "warming winter air must lower indoor RH below 62%, got {avg_rh:.1}%");
    assert!(mid_room > near_glass, "mid room ({mid_room:.2}C) should stay warmer than cold window ({near_glass:.2}C)");
}

#[test]
fn non_regression_legacy_stats_buf_indices_and_wake_drag_proxy() {
    let mut s = FluidSolver::new(160, 100);
    s.clear_walls();
    let cyl = rasterize_cylinder_mask(160, 100, 56.0, 50.0, 12.0);
    s.set_base_wall_mask(&cyl);
    s.env.domain_width_m = 10.0;
    s.env.wind_speed = 8.0;
    s.env.wind_angle = 0.0;
    s.env.vorticity = 1.6;
    s.reset_fields(20.0, 50.0);

    for _ in 0..120 {
        s.step(1.0 / 60.0);
    }
    assert_all_fields_finite(&s, "legacy_stats_buf");

    // Existing indices [0..16] must remain intact and populated.
    assert!(s.stats_buf.len() >= 16, "stats_buf must preserve at least 16 legacy slots");
    let sim_time = s.stats_buf[9];
    let wake_drag_proxy = s.stats_buf[15];
    eprintln!(
        "BASELINE cylinder_wake(160x100, U=8m/s): sim_time={sim_time:.2}s wake_drag_proxy={wake_drag_proxy:.2} avg_spd={:.2} max_spd={:.2}",
        s.stats_buf[5], s.stats_buf[6]
    );
    assert!((sim_time - 2.0).abs() < 0.05, "expected ~2.0s sim_time, got {sim_time}");
    assert!(
        wake_drag_proxy > 2.0,
        "legacy stats_buf[15] wake_drag_proxy must remain positive around bluff cylinder: {wake_drag_proxy}"
    );
}

#[test]
fn non_regression_default_grid_step_budget_guard() {
    let mut s = build_haussmann_baseline(DEFAULT_NX, DEFAULT_NY);
    // Warmup 15 steps so JIT/cache and pressure warm-start settle
    for _ in 0..15 {
        s.step(1.0 / 60.0);
    }
    let avg_ms = measure_step_ms(&mut s, 60);
    eprintln!(
        "BASELINE perf({DEFAULT_NX}x{DEFAULT_NY} release): {avg_ms:.3} ms/step (60fps budget = 16.67 ms)"
    );
    // Generous native-release ceiling at 60fps frame budget (typically ~6 ms solo on Apple Silicon)
    assert!(
        avg_ms < 16.67,
        "Default {DEFAULT_NX}x{DEFAULT_NY} release step exceeded 16.67ms (60fps) budget guard: {avg_ms:.2}ms"
    );
}
