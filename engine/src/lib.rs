//! Rust/WebAssembly entry point for Bebou Wind (`wind.bebou.app`).
//! Exposes zero-copy memory pointers for WebGPU texture uploads and real-time CFD stepping.

pub mod fixtures;
pub mod fluid;
pub mod plan;
pub mod psychro;

#[cfg(test)]
mod tests;

use fixtures::{AcMode, Fixture, FixtureKind};
use fluid::{FluidSolver, SmokeRakeConfig, DEFAULT_NX, DEFAULT_NY, STATS_LEN};
use plan::ImportParams;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WindEngine {
    solver: FluidSolver,
    sample_out: [f32; 10],
}

#[wasm_bindgen]
impl WindEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(nx: usize, ny: usize) -> Self {
        let w = if nx >= 64 && nx <= 512 { nx } else { DEFAULT_NX };
        let h = if ny >= 48 && ny <= 512 { ny } else { DEFAULT_NY };
        Self {
            solver: FluidSolver::new(w, h),
            sample_out: [0.0; 10],
        }
    }

    pub fn width(&self) -> usize {
        self.solver.nx
    }

    pub fn height(&self) -> usize {
        self.solver.ny
    }

    pub fn set_environment(
        &mut self,
        domain_width_m: f32,
        outdoor_temp: f32,
        outdoor_rh: f32,
        wind_speed: f32,
        wind_angle: f32,
        vorticity: f32,
        insulation: f32,
        gravity_mode: bool,
        thermal_speed: f32,
    ) {
        self.solver.env.domain_width_m = domain_width_m.clamp(4.0, 80.0);
        self.solver.env.outdoor_temp = outdoor_temp.clamp(-25.0, 50.0);
        self.solver.env.outdoor_rh = outdoor_rh.clamp(5.0, 100.0);
        self.solver.env.wind_speed = wind_speed.clamp(0.0, 15.0);
        self.solver.env.wind_angle = wind_angle;
        self.solver.env.vorticity = vorticity.clamp(0.0, 4.5);
        self.solver.env.insulation = insulation.clamp(0.0, 0.98);
        self.solver.env.gravity_mode = gravity_mode;
        self.solver.env.thermal_speed = thermal_speed.clamp(0.2, 5.0);
    }

    pub fn clear_walls(&mut self) {
        self.solver.clear_walls();
    }

    pub fn set_solid_ground_y(&mut self, y: f32) {
        self.solver.set_solid_ground_y(y);
        self.solver.pack_gpu_fields();
    }

    pub fn set_solid_ceiling_y(&mut self, y: f32) {
        self.solver.set_solid_ceiling_y(y);
        self.solver.pack_gpu_fields();
    }

    pub fn set_moving_ground(&mut self, enabled: bool) {
        self.solver.set_moving_ground(enabled);
        self.solver.pack_gpu_fields();
    }

    pub fn set_moving_ground_speed(&mut self, speed_ms: f32) {
        self.solver.set_moving_ground_speed(speed_ms);
        self.solver.pack_gpu_fields();
    }

    pub fn effective_ground_speed(&self) -> f32 {
        self.solver.effective_ground_speed()
    }

    pub fn preserve_air_gap(&mut self, min_gap_cells: usize, max_bridge_width_cells: usize) -> usize {
        let gap = self
            .solver
            .preserve_air_gap(min_gap_cells, max_bridge_width_cells);
        self.solver.pack_gpu_fields();
        gap
    }

    pub fn measure_air_gap_cells(&self) -> usize {
        self.solver.measure_air_gap().min_gap_cells
    }

    pub fn paint_wall_segment(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius_cells: f32,
        solid: bool,
    ) {
        self.solver
            .paint_wall_segment(x0, y0, x1, y1, radius_cells, solid);
    }

    /// Vectorize an uploaded RGBA floorplan image directly in Rust/WASM.
    /// Returns the effective luminance threshold used (useful when Otsu auto-threshold is active).
    pub fn import_floorplan(
        &mut self,
        rgba: &[u8],
        img_w: usize,
        img_h: usize,
        threshold: f32,
        invert: bool,
        clean_level: f32,
        thicken: u8,
        margin: f32,
    ) -> f32 {
        let thresh = self.solver.import_floorplan_rgba(
            rgba,
            img_w,
            img_h,
            ImportParams {
                threshold,
                invert,
                clean_level,
                thicken,
                margin,
            },
        );
        self.solver.pack_gpu_fields();
        thresh
    }

    /// Upload the full fixture list from a flat Float32Array (12 floats per fixture):
    /// `[id, kind, x, y, width, height, angle, enabled, open_ratio, target_temp, power, ac_mode_and_swing]`
    /// where `ac_mode_and_swing = ac_mode + (auto_swing ? 16 : 0)`.
    pub fn set_fixtures_packed(&mut self, data: &[f32]) {
        const STRIDE: usize = 12;
        let count = data.len() / STRIDE;
        let mut list = Vec::with_capacity(count);
        for i in 0..count {
            let o = i * STRIDE;
            let Some(kind) = FixtureKind::from_u8(data[o + 1].round() as u8) else {
                continue;
            };
            let mode_bits = data[o + 11].round() as u8;
            list.push(Fixture {
                id: data[o].round() as u32,
                kind,
                x: data[o + 2].clamp(0.0, 1.0),
                y: data[o + 3].clamp(0.0, 1.0),
                width: data[o + 4].clamp(0.01, 0.9),
                height: data[o + 5].clamp(0.01, 0.9),
                angle: data[o + 6],
                enabled: data[o + 7] > 0.5,
                open_ratio: data[o + 8].clamp(0.0, 1.0),
                target_temp: data[o + 9].clamp(-24.0, 120.0),
                power: data[o + 10].clamp(0.05, 8.0),
                ac_mode: AcMode::from_u8(mode_bits & 0x0F),
                auto_swing: (mode_bits & 16) != 0,
            });
        }
        self.solver.set_fixtures(list);
        self.solver.pack_gpu_fields();
    }

    pub fn reset_fields(&mut self, indoor_temp: f32, indoor_rh: f32) {
        self.solver.reset_fields(indoor_temp, indoor_rh);
    }

    pub fn inject_pointer(
        &mut self,
        nx_pos: f32,
        ny_pos: f32,
        vx: f32,
        vy: f32,
        radius_cells: f32,
        add_smoke: f32,
        temp_delta: f32,
    ) {
        self.solver
            .inject_pointer(nx_pos, ny_pos, vx, vy, radius_cells, add_smoke, temp_delta);
    }

    pub fn set_smoke_rake(
        &mut self,
        mode: u8,
        bands: u8,
        x: f32,
        y: f32,
        length: f32,
        angle: f32,
        intensity: f32,
        pulse_gain: f32,
        temp_delta: f32,
    ) {
        self.solver.set_smoke_rake(SmokeRakeConfig {
            mode,
            bands,
            x,
            y,
            length,
            angle,
            intensity,
            pulse_gain,
            temp_delta,
        });
    }

    pub fn set_smoke_rake_pulse(&mut self, gain: f32) {
        self.solver.set_smoke_rake_pulse(gain);
    }

    pub fn trigger_dye_pulse(
        &mut self,
        intensity: f32,
        nx_pos: f32,
        ny_pos: f32,
        radius_cells: f32,
        temp_delta: f32,
    ) {
        self.solver
            .trigger_dye_pulse(intensity, nx_pos, ny_pos, radius_cells, temp_delta);
        self.solver.pack_gpu_fields();
    }

    pub fn step(&mut self, dt: f32, substeps: u32) {
        let n = substeps.clamp(1, 8);
        let sub_dt = dt / n as f32;
        for _ in 0..n {
            self.solver.step(sub_dt);
        }
    }

    pub fn sample_point(&mut self, nx_pos: f32, ny_pos: f32) -> usize {
        self.sample_out = self.solver.sample_point(nx_pos, ny_pos);
        self.sample_out.as_ptr() as usize
    }

    pub fn sample_len(&self) -> usize {
        self.sample_out.len()
    }

    // Zero-copy linear memory pointers for WebGPU texture upload & telemetry readback
    pub fn field_a_ptr(&self) -> usize {
        self.solver.gpu_field_a.as_ptr() as usize
    }

    pub fn field_a_len(&self) -> usize {
        self.solver.gpu_field_a.len()
    }

    pub fn field_b_ptr(&self) -> usize {
        self.solver.gpu_field_b.as_ptr() as usize
    }

    pub fn field_b_len(&self) -> usize {
        self.solver.gpu_field_b.len()
    }

    pub fn field_c_ptr(&self) -> usize {
        self.solver.gpu_field_c.as_ptr() as usize
    }

    pub fn field_c_len(&self) -> usize {
        self.solver.gpu_field_c.len()
    }

    pub fn indoor_ptr(&self) -> usize {
        self.solver.indoor.as_ptr() as usize
    }

    pub fn indoor_len(&self) -> usize {
        self.solver.indoor.len()
    }

    pub fn base_wall_ptr(&self) -> usize {
        self.solver.base_wall.as_ptr() as usize
    }

    pub fn base_wall_len(&self) -> usize {
        self.solver.base_wall.len()
    }

    pub fn stats_ptr(&self) -> usize {
        self.solver.stats_buf.as_ptr() as usize
    }

    pub fn stats_len(&self) -> usize {
        STATS_LEN
    }
}
