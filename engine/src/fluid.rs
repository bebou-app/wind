//! 2D Incompressible Navier-Stokes + Thermal + Psychrometric Humidity CFD Solver.
//!
//! Features:
//! - MacCormack 2nd-order TVD-clamped semi-Lagrangian advection (sharp plumes, zero oscillation)
//! - Vorticity confinement for rich swirling eddies and natural turbulent jets
//! - Red-Black SOR Poisson pressure projection with exact solid-wall Neumann & open-sky Dirichlet BCs
//! - Coupled temperature (°C) and conserved absolute humidity ratio (g/kg) -> RH (%) & Dew Point (°C)
//! - Radiant floor heating, oscillating AC split units with dehumidification, convective radiators,
//!   steam/humidifier plumes, exhaust fans, doors (open/ajar/closed), and windows with cross-breeze.

use crate::fixtures::{AcMode, Fixture, FixtureKind};
use crate::plan::{
    compute_indoor_mask, measure_air_gap as plan_measure_air_gap, preserve_air_gap_channel,
    rasterize_segment, rasterize_segment_coverage, vectorize_floorplan, AirGapReport, ImportParams,
    MIN_AIR_GAP_CELLS,
};
use crate::psychro::{
    comfort_score, condensation_risk, dew_point_c, humidity_ratio_from_rh, rh_from_humidity_ratio,
    saturation_humidity_ratio,
};

pub const DEFAULT_NX: usize = 240;
pub const DEFAULT_NY: usize = 150;
const MAX_VEL: f32 = 18.0;
const MAX_TEMP: f32 = 125.0;

#[derive(Clone, Debug)]
pub struct EnvConfig {
    /// Physical width of the simulation domain in meters (default 14.0 m).
    pub domain_width_m: f32,
    /// Outdoor ambient temperature (°C).
    pub outdoor_temp: f32,
    /// Outdoor relative humidity (%).
    pub outdoor_rh: f32,
    /// Outdoor wind speed (m/s).
    pub wind_speed: f32,
    /// Outdoor wind direction in radians (direction the wind blows TOWARD: 0 = East/+x, PI/2 = South/+y).
    pub wind_angle: f32,
    /// Vorticity confinement strength (0..4, default 1.6).
    pub vorticity: f32,
    /// Kinematic viscosity / momentum diffusion (default 0.0018).
    pub viscosity: f32,
    /// Thermal diffusivity scale (default 0.014).
    pub thermal_diff: f32,
    /// Wall thermal insulation (0 = poorly insulated, 1 = passive house).
    pub insulation: f32,
    /// Enable vertical gravity buoyancy (true for house cross-section, false for top-down floor plan).
    pub gravity_mode: bool,
    /// Thermal responsiveness multiplier (default 1.0 = interactive real-time).
    pub thermal_speed: f32,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            domain_width_m: 14.0,
            outdoor_temp: 31.0,
            outdoor_rh: 62.0,
            wind_speed: 2.6,
            wind_angle: 0.25,
            vorticity: 1.65,
            viscosity: 0.0018,
            thermal_diff: 0.015,
            insulation: 0.78,
            gravity_mode: false,
            thermal_speed: 1.0,
        }
    }
}

/// Standard sea-level dry air density (kg/m³) used to convert solver pressure into Pascals.
pub const RHO_AIR: f32 = 1.225;

/// Summary telemetry packed as 24 f32 values for zero-overhead JS readout.
pub const STATS_LEN: usize = 24;

/// Integrated 2D aerodynamic pressure forces & dimensionless coefficients per unit span.
#[derive(Clone, Copy, Debug, Default)]
pub struct AeroForces {
    /// Net streamwise drag force per unit span (N/m, `+` along wind direction).
    pub force_x: f32,
    /// Windward front stagnation contribution to drag (N/m).
    pub force_x_front: f32,
    /// Leeward rear wake suction contribution to drag (N/m).
    pub force_x_rear: f32,
    /// Net vertical force per unit span (N/m, `+` upward lift `-y_grid`, `-` downward downforce `+y_grid`).
    pub force_y: f32,
    /// Total integrated pressure drag coefficient (`cd_front + cd_rear`), normalized by `ref_frontal_m`.
    pub cd: f32,
    /// Windward front stagnation drag coefficient.
    pub cd_front: f32,
    /// Leeward rear wake suction drag coefficient.
    pub cd_rear: f32,
    /// Vertical lift/downforce coefficient normalized by `ref_frontal_m` (`cl / cd == force_y / force_x`).
    pub cl: f32,
    /// Vertical lift/downforce coefficient normalized by streamwise `ref_chord_m` (airfoil convention).
    pub cl_chord: f32,
    /// Reference upstream static pressure (Pa).
    pub p_ref_pa: f32,
    /// Projected obstacle frontal height perpendicular to wind (m).
    pub ref_frontal_m: f32,
    /// Projected obstacle streamwise chord length along wind (m).
    pub ref_chord_m: f32,
    /// Projected obstacle frontal height in grid cells.
    pub ref_height_cells: usize,
    /// Number of exposed exterior solid-to-fluid surface faces integrated.
    pub surface_faces: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SmokeRakeConfig {
    /// 0 = off, 1 = upwind domain edge, 2 = indoor line/point emitter
    pub mode: u8,
    /// Number of parallel dye streams (1..=15)
    pub bands: u8,
    /// Normalized center X [0..1] (for mode 2)
    pub x: f32,
    /// Normalized center Y [0..1] (for mode 2)
    pub y: f32,
    /// Normalized emitter line length [0..1] (for mode 2)
    pub length: f32,
    /// Emitter line angle in radians (for mode 2)
    pub angle: f32,
    /// Base dye injection intensity (0..1.5)
    pub intensity: f32,
    /// Wall-clock beat/pulse multiplier (0..1.5, driven from JS BPM clock)
    pub pulse_gain: f32,
    /// Optional temperature offset (°C) for colored dye contrast
    pub temp_delta: f32,
}

impl Default for SmokeRakeConfig {
    fn default() -> Self {
        Self {
            mode: 0,
            bands: 7,
            x: 0.5,
            y: 0.5,
            length: 0.25,
            angle: 1.5707964,
            intensity: 0.85,
            pulse_gain: 1.0,
            temp_delta: 0.0,
        }
    }
}

pub struct FluidSolver {
    pub nx: usize,
    pub ny: usize,
    pub env: EnvConfig,
    pub sim_time: f32,

    // Velocity (m/s)
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    u_tmp: Vec<f32>,
    v_tmp: Vec<f32>,
    u_hat: Vec<f32>,
    v_hat: Vec<f32>,

    // Pressure & vorticity
    pub p: Vec<f32>,
    /// Separate warm-start pressure buffer for Projection #1 (forcing/sponge/buoyancy)
    /// so artificial inlet/outlet sponge ramps do not contaminate convective aerodynamic pressure `p`.
    p_force: Vec<f32>,
    p_smooth: Vec<f32>,
    div: Vec<f32>,
    curl: Vec<f32>,
    /// Precomputed fluid-neighbor count (0..=4) for fast branchless Red-Black SOR (0 on solid cells).
    p_deg: Vec<u8>,

    // Scalars: temperature (°C), absolute humidity ratio (g/kg), visual tracer smoke (0..1)
    pub temp: Vec<f32>,
    temp_tmp: Vec<f32>,
    temp_hat: Vec<f32>,

    pub hum_w: Vec<f32>,
    hum_w_tmp: Vec<f32>,
    hum_w_hat: Vec<f32>,

    pub smoke: Vec<f32>,
    smoke_tmp: Vec<f32>,

    // Accumulated physical surface moisture (wall-adjacent dew/frost) & indoor dead-air residence
    pub wetness: Vec<f32>,
    pub stagnation: Vec<f32>,

    // Masks
    pub base_wall: Vec<u8>,
    pub base_wall_cov: Vec<f32>,
    pub solid: Vec<u8>,
    pub solid_cov: Vec<f32>,
    /// 0 = air, 1 = structural wall, 2 = closed glass window, 3 = closed door,
    /// 4 = solid ground slab, 5 = solid ceiling slab
    pub solid_kind: Vec<u8>,
    /// Manhattan cell distance to nearest solid cell (0 = solid, 1..3 = near wall, 4 = free air)
    pub wall_dist: Vec<u8>,
    pub floor_heat: Vec<f32>,
    pub indoor: Vec<u8>,
    /// Normalized vertical ground threshold [0..1]; values >= 1.0 disable solid ground masking.
    pub solid_ground_y: f32,
    pub solid_ceiling_y: f32,
    /// Rolling-road moving ground enabled (`u = U_inf` or explicit override along `solid_kind == 4`).
    pub moving_ground: bool,
    /// Optional explicit tangential ground speed override (m/s). `None` tracks `U_inf * cos(wind_angle)`.
    moving_ground_speed_override: Option<f32>,
    /// Last actual substep dt used for converting solver pressure into physical Pa.
    last_sub_dt: f32,
    /// Global max air speed across all fluid cells (for CFL-safe substepping on exterior jets).
    global_max_speed: f32,
    /// Cached minimum open vertical air-gap height in cells (updated on mask rebuilds).
    cached_min_air_gap_cells: usize,
    /// True when at least one enclosed indoor cell exists (`indoor[i] == 1`).
    has_indoor: bool,

    // Fixtures & optional smoke rake emitter
    pub fixtures: Vec<Fixture>,
    pub smoke_rake: SmokeRakeConfig,

    // Zero-copy GPU buffers (RGBA32F layout, 4 floats per cell)
    /// [u, v, temp_c, rh_norm]
    pub gpu_field_a: Vec<f32>,
    /// [solid_vis, floor_heat_norm, dew_risk, smoke]
    pub gpu_field_b: Vec<f32>,
    /// [p_norm, curl_norm (wall-damped Q-swirl), wetness (0..1), stagnation (0..1, indoor-only)]
    pub gpu_field_c: Vec<f32>,

    /// Telemetry summary array:
    /// [0] avg_temp, [1] min_temp, [2] max_temp, [3] avg_rh, [4] max_rh,
    /// [5] avg_speed, [6] max_speed, [7] comfort_pct (0..100),
    /// [8] condensation_pct (0..100), [9] sim_time, [10] indoor_cells, [11] avg_dew_point,
    /// [12] mold_risk_pct (0..100), [13] stagnant_pct (0..100), [14] smoke_avg (0..1), [15] wake_drag_proxy,
    /// [16] cd, [17] cd_front, [18] cd_rear, [19] cl, [20] force_x, [21] force_y,
    /// [22] min_air_gap_cells, [23] moving_ground_speed
    pub stats_buf: [f32; STATS_LEN],
}

impl FluidSolver {
    pub fn new(nx: usize, ny: usize) -> Self {
        let n = nx * ny;
        let env = EnvConfig::default();
        let init_t = 23.0;
        let init_w = humidity_ratio_from_rh(init_t, 50.0);

        let mut solver = Self {
            nx,
            ny,
            env,
            sim_time: 0.0,
            u: vec![0.0; n],
            v: vec![0.0; n],
            u_tmp: vec![0.0; n],
            v_tmp: vec![0.0; n],
            u_hat: vec![0.0; n],
            v_hat: vec![0.0; n],
            p: vec![0.0; n],
            p_force: vec![0.0; n],
            p_smooth: vec![0.0; n],
            div: vec![0.0; n],
            curl: vec![0.0; n],
            p_deg: vec![0; n],
            temp: vec![init_t; n],
            temp_tmp: vec![init_t; n],
            temp_hat: vec![init_t; n],
            hum_w: vec![init_w; n],
            hum_w_tmp: vec![init_w; n],
            hum_w_hat: vec![init_w; n],
            smoke: vec![0.0; n],
            smoke_tmp: vec![0.0; n],
            wetness: vec![0.0; n],
            stagnation: vec![0.0; n],
            base_wall: vec![0; n],
            base_wall_cov: vec![0.0; n],
            solid: vec![0; n],
            solid_cov: vec![0.0; n],
            solid_kind: vec![0; n],
            wall_dist: vec![4; n],
            floor_heat: vec![0.0; n],
            indoor: vec![0; n],
            solid_ground_y: 1.0,
            solid_ceiling_y: 0.0,
            moving_ground: false,
            moving_ground_speed_override: None,
            last_sub_dt: 1.0 / 60.0,
            global_max_speed: 0.0,
            cached_min_air_gap_cells: 0,
            has_indoor: false,
            fixtures: Vec::new(),
            smoke_rake: SmokeRakeConfig::default(),
            gpu_field_a: vec![0.0; n * 4],
            gpu_field_b: vec![0.0; n * 4],
            gpu_field_c: vec![0.0; n * 4],
            stats_buf: [0.0; STATS_LEN],
        };
        solver.rebuild_masks();
        solver.pack_gpu_fields();
        solver
    }

    #[inline]
    pub fn cell_meters(&self) -> f32 {
        (self.env.domain_width_m / self.nx as f32).max(0.01)
    }

    pub fn clear_walls(&mut self) {
        self.base_wall.fill(0);
        self.base_wall_cov.fill(0.0);
        self.rebuild_masks();
    }

    /// Mark all cells with normalized center `(j + 0.5) / ny >= y` as solid ground.
    /// Values `>= 1.0` disable the solid ground mask.
    pub fn set_solid_ground_y(&mut self, y: f32) {
        let next = if y.is_finite() { y.clamp(0.0, 1.0) } else { 1.0 };
        if (next - self.solid_ground_y).abs() < 1e-6 {
            return;
        }
        self.solid_ground_y = next;
        self.rebuild_masks();
    }

    /// Mark all cells with normalized center `(j + 0.5) / ny < y` as a solid ceiling mask
    /// (keeps outdoor wind streamlines/particles out of the top title/HUD safe band on 9:16 scenes).
    /// Values `<= 0.0` disable the solid ceiling mask.
    pub fn set_solid_ceiling_y(&mut self, y: f32) {
        let next = if y.is_finite() { y.clamp(0.0, 1.0) } else { 0.0 };
        if (next - self.solid_ceiling_y).abs() < 1e-6 {
            return;
        }
        self.solid_ceiling_y = next;
        self.rebuild_masks();
    }

    /// Enable or disable rolling-road tangential boundary velocity along the ground slab (`solid_kind == 4`).
    /// When enabled without an explicit speed override, auto-tracks `u = env.wind_speed * env.wind_angle.cos()`.
    pub fn set_moving_ground(&mut self, enabled: bool) {
        self.moving_ground = enabled;
        self.moving_ground_speed_override = None;
        self.enforce_velocity_bcs();
        self.stats_buf[23] = self.effective_ground_speed();
    }

    /// Set an explicit tangential rolling-road speed (m/s) along the ground slab (`solid_kind == 4`).
    /// `0.0` disables the moving ground (stationary no-slip floor).
    pub fn set_moving_ground_speed(&mut self, speed_ms: f32) {
        let clamped = if speed_ms.is_finite() {
            speed_ms.clamp(-MAX_VEL, MAX_VEL)
        } else {
            0.0
        };
        if clamped.abs() < 1e-5 {
            self.moving_ground = false;
            self.moving_ground_speed_override = None;
        } else {
            self.moving_ground = true;
            self.moving_ground_speed_override = Some(clamped);
        }
        self.enforce_velocity_bcs();
        self.stats_buf[23] = self.effective_ground_speed();
    }

    /// Effective tangential velocity (m/s) enforced along the ground slab (`0.0` when stationary).
    #[inline]
    pub fn effective_ground_speed(&self) -> f32 {
        if !self.moving_ground {
            return 0.0;
        }
        match self.moving_ground_speed_override {
            Some(s) => s.clamp(-MAX_VEL, MAX_VEL),
            None => (self.env.wind_speed * self.env.wind_angle.cos()).clamp(-MAX_VEL, MAX_VEL),
        }
    }

    #[inline]
    fn obstacle_y_bounds(&self) -> (usize, usize) {
        let ny = self.ny;
        let y_min = if self.solid_ceiling_y > 0.0 {
            ((self.solid_ceiling_y * ny as f32).ceil() as usize).min(ny.saturating_sub(1))
        } else {
            0
        };
        let y_max = if self.solid_ground_y < 1.0 {
            ((self.solid_ground_y * ny as f32).floor() as usize)
                .saturating_sub(1)
                .min(ny.saturating_sub(1))
        } else {
            ny.saturating_sub(1)
        };
        (y_min, y_max.max(y_min))
    }

    /// Measure vertical air-gap statistics between stacked obstacle walls (excluding ground/ceiling slabs).
    pub fn measure_air_gap(&self) -> AirGapReport {
        let (y_min, y_max) = self.obstacle_y_bounds();
        plan_measure_air_gap(
            &self.base_wall,
            self.nx,
            self.ny,
            y_min,
            y_max,
            MIN_AIR_GAP_CELLS,
        )
    }

    /// Strip narrow 2D-dam bridges and preserve a minimum `min_gap_cells` open vertical air channel
    /// in `base_wall`, rebuild masks, update `stats_buf[22]`, and return the measured minimum gap height.
    pub fn preserve_air_gap(
        &mut self,
        min_gap_cells: usize,
        max_bridge_width_cells: usize,
    ) -> usize {
        let (y_min, y_max) = self.obstacle_y_bounds();
        let report = preserve_air_gap_channel(
            &mut self.base_wall,
            self.nx,
            self.ny,
            y_min,
            y_max,
            min_gap_cells,
            max_bridge_width_cells,
        );
        for (cov, &w) in self.base_wall_cov.iter_mut().zip(self.base_wall.iter()) {
            if w == 0 {
                *cov = 0.0;
            }
        }
        self.rebuild_masks();
        self.cached_min_air_gap_cells = report.min_gap_cells;
        self.stats_buf[22] = report.min_gap_cells as f32;
        report.min_gap_cells
    }

    pub fn set_base_wall_mask(&mut self, mask: &[u8]) {
        if mask.len() == self.base_wall.len() {
            self.base_wall.copy_from_slice(mask);
            for (c, &m) in self.base_wall_cov.iter_mut().zip(mask.iter()) {
                *c = if m == 1 { 1.0 } else { 0.0 };
            }
            self.rebuild_masks();
        }
    }

    pub fn import_floorplan_rgba(
        &mut self,
        rgba: &[u8],
        img_w: usize,
        img_h: usize,
        params: ImportParams,
    ) -> f32 {
        let (mask, thresh) = vectorize_floorplan(rgba, img_w, img_h, self.nx, self.ny, params);
        self.base_wall = mask;
        for (c, &m) in self.base_wall_cov.iter_mut().zip(self.base_wall.iter()) {
            *c = if m == 1 { 1.0 } else { 0.0 };
        }
        self.rebuild_masks();
        thresh
    }

    /// Paint or erase a wall segment in normalized [0..1] coordinates.
    pub fn paint_wall_segment(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius_cells: f32,
        solid: bool,
    ) {
        let nx = self.nx;
        let ny = self.ny;
        let r = radius_cells.clamp(0.5, 6.0);
        rasterize_segment(
            &mut self.base_wall,
            nx,
            ny,
            x0 * nx as f32,
            y0 * ny as f32,
            x1 * nx as f32,
            y1 * ny as f32,
            r,
            if solid { 1 } else { 0 },
        );
        rasterize_segment_coverage(
            &mut self.base_wall_cov,
            nx,
            ny,
            x0 * nx as f32,
            y0 * ny as f32,
            x1 * nx as f32,
            y1 * ny as f32,
            r,
            solid,
        );
        // Keep outer 2-cell border open for atmosphere
        for y in 0..ny {
            for x in 0..nx {
                if x < 2 || x + 2 >= nx || y < 2 || y + 2 >= ny {
                    self.base_wall[y * nx + x] = 0;
                    self.base_wall_cov[y * nx + x] = 0.0;
                }
            }
        }
        self.rebuild_masks();
    }

    pub fn set_fixtures(&mut self, fixtures: Vec<Fixture>) {
        self.fixtures = fixtures;
        self.rebuild_masks();
    }

    /// Reset all fluid fields cleanly to initial indoor/outdoor state.
    pub fn reset_fields(&mut self, indoor_temp: f32, indoor_rh: f32) {
        self.sim_time = 0.0;
        self.rebuild_masks();
        let out_w = humidity_ratio_from_rh(self.env.outdoor_temp, self.env.outdoor_rh);
        let in_w = humidity_ratio_from_rh(indoor_temp, indoor_rh);
        let wx = self.env.wind_speed * self.env.wind_angle.cos();
        let wy = self.env.wind_speed * self.env.wind_angle.sin();

        let ground_u = self.effective_ground_speed();
        let n = self.nx * self.ny;
        for i in 0..n {
            self.p[i] = 0.0;
            self.p_force[i] = 0.0;
            self.p_smooth[i] = 0.0;
            self.div[i] = 0.0;
            self.curl[i] = 0.0;
            self.smoke[i] = 0.0;
            self.wetness[i] = 0.0;
            self.stagnation[i] = 0.0;
            if self.solid[i] == 1 {
                self.u[i] = if self.solid_kind[i] == 4 { ground_u } else { 0.0 };
                self.v[i] = 0.0;
                self.temp[i] = 0.5 * (indoor_temp + self.env.outdoor_temp);
                self.hum_w[i] = in_w;
            } else if self.indoor[i] == 1 {
                self.u[i] = 0.0;
                self.v[i] = 0.0;
                self.temp[i] = indoor_temp;
                self.hum_w[i] = in_w;
            } else {
                self.u[i] = wx;
                self.v[i] = wy;
                self.temp[i] = self.env.outdoor_temp;
                self.hum_w[i] = out_w;
            }
        }
        self.pack_gpu_fields();
    }

    /// Rebuild effective solid mask, glass mask, floor heating grid, and indoor flood-fill mask.
    pub fn rebuild_masks(&mut self) {
        let nx = self.nx;
        let ny = self.ny;
        let n = nx * ny;

        self.solid.copy_from_slice(&self.base_wall);
        self.solid_cov.copy_from_slice(&self.base_wall_cov);
        self.solid_kind.fill(0);
        for i in 0..n {
            if self.base_wall[i] == 1 {
                self.solid_kind[i] = 1;
            }
        }
        self.floor_heat.fill(0.0);

        // Enclosure mask treats walls + all windows & doors as closed so exterior flood fill
        // cleanly distinguishes indoor rooms from outdoor surround even when windows are open.
        let mut enclosure = self.base_wall.clone();

        for f in &self.fixtures {
            match f.kind {
                FixtureKind::Window | FixtureKind::Door => {
                    let (x0, y0, x1, y1) = f.segment_grid(nx, ny);
                    // Seal in enclosure mask
                    rasterize_segment(&mut enclosure, nx, ny, x0, y0, x1, y1, 1.8, 1);

                    // Carve clean opening through wall thickness (even thick imported plans!)
                    rasterize_segment(&mut self.solid, nx, ny, x0, y0, x1, y1, 2.8, 0);
                    rasterize_segment(&mut self.solid_kind, nx, ny, x0, y0, x1, y1, 2.8, 0);
                    rasterize_segment_coverage(&mut self.solid_cov, nx, ny, x0, y0, x1, y1, 2.8, false);

                    let closed_kind = if f.kind == FixtureKind::Window { 2 } else { 3 };
                    let open = f.open_ratio.clamp(0.0, 1.0);
                    if open < 0.08 {
                        // Completely closed barrier
                        rasterize_segment(&mut self.solid, nx, ny, x0, y0, x1, y1, 1.05, 1);
                        rasterize_segment(
                            &mut self.solid_kind,
                            nx,
                            ny,
                            x0,
                            y0,
                            x1,
                            y1,
                            1.05,
                            closed_kind,
                        );
                    } else if open < 0.85 {
                        // Partially open (ajar door / cracked window): leave central gap proportional to open_ratio
                        let closed_frac = (1.0 - open) * 0.5;
                        let mx0 = x0 + (x1 - x0) * closed_frac;
                        let my0 = y0 + (y1 - y0) * closed_frac;
                        let mx1 = x1 - (x1 - x0) * closed_frac;
                        let my1 = y1 - (y1 - y0) * closed_frac;
                        rasterize_segment(&mut self.solid, nx, ny, x0, y0, mx0, my0, 1.0, 1);
                        rasterize_segment(
                            &mut self.solid_kind,
                            nx,
                            ny,
                            x0,
                            y0,
                            mx0,
                            my0,
                            1.0,
                            closed_kind,
                        );
                        rasterize_segment(&mut self.solid, nx, ny, mx1, my1, x1, y1, 1.0, 1);
                        rasterize_segment(
                            &mut self.solid_kind,
                            nx,
                            ny,
                            mx1,
                            my1,
                            x1,
                            y1,
                            1.0,
                            closed_kind,
                        );
                    }
                }
                FixtureKind::FloorHeat => {
                    if f.enabled {
                        let (x0, y0, x1, y1) = f.obb_bounds_grid(nx, ny);
                        for y in y0..=y1 {
                            let row = y * nx;
                            for x in x0..=x1 {
                                if self.solid[row + x] == 0 && f.contains_grid_cell(x, y, nx, ny) {
                                    let idx = row + x;
                                    self.floor_heat[idx] = self.floor_heat[idx].max(f.target_temp);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if self.solid_ground_y < 1.0 {
            let ny_f = ny as f32;
            let ground_u = self.effective_ground_speed();
            for j in 0..ny {
                if (j as f32 + 0.5) / ny_f >= self.solid_ground_y {
                    let row = j * nx;
                    for x in 0..nx {
                        let idx = row + x;
                        self.solid[idx] = 1;
                        self.solid_cov[idx] = 1.0;
                        self.solid_kind[idx] = 4;
                        enclosure[idx] = 1;
                        self.u[idx] = ground_u;
                        self.v[idx] = 0.0;
                    }
                }
            }
        }

        if self.solid_ceiling_y > 0.0 {
            let ny_f = ny as f32;
            for j in 0..ny {
                if (j as f32 + 0.5) / ny_f < self.solid_ceiling_y {
                    let row = j * nx;
                    for x in 0..nx {
                        let idx = row + x;
                        self.solid[idx] = 1;
                        self.solid_cov[idx] = 1.0;
                        self.solid_kind[idx] = 5;
                        enclosure[idx] = 1;
                        self.u[idx] = 0.0;
                        self.v[idx] = 0.0;
                    }
                }
            }
        }

        self.indoor = compute_indoor_mask(&enclosure, nx, ny);
        self.has_indoor = self.indoor.iter().any(|&v| v == 1);
        self.cached_min_air_gap_cells = self.measure_air_gap().min_gap_cells;

        // Compute bounded Manhattan distance to nearest solid cell (0=solid, 1..3=wall band, 4=free air)
        // and precompute fluid-neighbor degree (0..=4) for fast Red-Black SOR (keeping p == 0 on solids).
        for i in 0..n {
            if self.solid[i] == 1 {
                self.wall_dist[i] = 0;
                self.p[i] = 0.0;
                self.p_force[i] = 0.0;
            } else {
                self.wall_dist[i] = 4;
            }
            self.p_deg[i] = 0;
        }
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 0 {
                    self.p_deg[i] = (self.solid[i - 1] == 0) as u8
                        + (self.solid[i + 1] == 0) as u8
                        + (self.solid[i - nx] == 0) as u8
                        + (self.solid[i + nx] == 0) as u8;
                }
            }
        }
        for _ in 0..3 {
            for y in 1..ny - 1 {
                let row = y * nx;
                for x in 1..nx - 1 {
                    let i = row + x;
                    let cur = self.wall_dist[i];
                    if cur == 0 {
                        continue;
                    }
                    let nb = self.wall_dist[i - 1]
                        .min(self.wall_dist[i + 1])
                        .min(self.wall_dist[i - nx])
                        .min(self.wall_dist[i + nx]);
                    let next = nb.saturating_add(1).min(4);
                    if next < cur {
                        self.wall_dist[i] = next;
                    }
                }
            }
        }
    }

    pub fn set_smoke_rake(&mut self, cfg: SmokeRakeConfig) {
        self.smoke_rake = SmokeRakeConfig {
            mode: cfg.mode.min(2),
            bands: cfg.bands.clamp(1, 15),
            x: cfg.x.clamp(0.02, 0.98),
            y: cfg.y.clamp(0.02, 0.98),
            length: cfg.length.clamp(0.02, 0.9),
            angle: cfg.angle,
            intensity: cfg.intensity.clamp(0.0, 1.5),
            pulse_gain: cfg.pulse_gain.clamp(0.0, 1.5),
            temp_delta: cfg.temp_delta.clamp(-15.0, 15.0),
        };
    }

    pub fn set_smoke_rake_pulse(&mut self, gain: f32) {
        self.smoke_rake.pulse_gain = gain.clamp(0.0, 1.5);
    }

    /// Fire a clean one-shot volumetric dye pulse at normalized `(x, y)` or along active rake.
    pub fn trigger_dye_pulse(
        &mut self,
        intensity: f32,
        nx_pos: f32,
        ny_pos: f32,
        radius_cells: f32,
        temp_delta: f32,
    ) {
        let gain = intensity.clamp(0.1, 1.5);
        if nx_pos >= 0.0 && ny_pos >= 0.0 {
            self.inject_pointer(
                nx_pos.clamp(0.02, 0.98),
                ny_pos.clamp(0.02, 0.98),
                0.0,
                0.0,
                radius_cells.clamp(2.5, 18.0),
                0.9 * gain,
                temp_delta.clamp(-12.0, 12.0),
            );
        } else if self.smoke_rake.mode != 0 {
            let prev = self.smoke_rake.pulse_gain;
            self.smoke_rake.pulse_gain = (gain * 1.35).min(1.5);
            self.apply_smoke_rake(0.16);
            self.smoke_rake.pulse_gain = prev;
        }
    }

    /// Interactive pointer stir / tracer brush in normalized [0..1] coordinates.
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
        let cx = nx_pos * self.nx as f32;
        let cy = ny_pos * self.ny as f32;
        let r = radius_cells.clamp(1.5, 18.0);
        let r2 = r * r;
        let x0 = ((cx - r).floor().max(1.0) as usize).min(self.nx - 2);
        let x1 = ((cx + r).ceil().max(1.0) as usize).min(self.nx - 2);
        let y0 = ((cy - r).floor().max(1.0) as usize).min(self.ny - 2);
        let y1 = ((cy + r).ceil().max(1.0) as usize).min(self.ny - 2);

        for y in y0..=y1 {
            for x in x0..=x1 {
                let idx = y * self.nx + x;
                if self.solid[idx] == 1 {
                    continue;
                }
                let dx = (x as f32 + 0.5) - cx;
                let dy = (y as f32 + 0.5) - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    let w = (1.0 - d2 / r2).powi(2);
                    self.u[idx] = (self.u[idx] + vx * w).clamp(-MAX_VEL, MAX_VEL);
                    self.v[idx] = (self.v[idx] + vy * w).clamp(-MAX_VEL, MAX_VEL);
                    self.smoke[idx] = (self.smoke[idx] + add_smoke * w).clamp(0.0, 1.0);
                    if temp_delta.abs() > 1e-4 {
                        self.temp[idx] = (self.temp[idx] + temp_delta * w).clamp(-25.0, MAX_TEMP);
                    }
                }
            }
        }
    }

    /// Advance the coupled CFD + Thermal + Humidity simulation by `dt` seconds.
    /// Automatically splits into 2 CFL-safe substeps when wind or peak global air speed exceeds 7.5 m/s.
    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.002, 0.035);
        let need_substep =
            self.env.wind_speed > 7.5 || self.global_max_speed > 7.5 || self.stats_buf[6] > 7.5;
        let base_iters = if self.nx.max(self.ny) > 240 { 36 } else { 28 };
        let sub_iters = if self.nx.max(self.ny) > 240 { 28 } else { 22 };
        if need_substep {
            let half_dt = dt * 0.5;
            self.step_once(half_dt, sub_iters);
            self.step_once(half_dt, sub_iters);
        } else {
            self.step_once(dt, base_iters);
        }

        // Pack zero-copy GPU textures and update telemetry stats
        self.pack_gpu_fields();
    }

    fn step_once(&mut self, dt: f32, pressure_iters: usize) {
        self.sim_time += dt;
        self.last_sub_dt = dt.max(1e-5);

        // 1. Apply fixture forces (AC jets, heaters, floor heating, windows, steam, exhaust)
        self.apply_fixtures_and_outdoor(dt);

        // 2. Thermal + moisture buoyancy & vorticity confinement
        self.apply_buoyancy(dt);
        self.apply_vorticity_confinement(dt);

        // 3. Enforce solid no-slip & project velocity to divergence-free field.
        // In high-speed wind-tunnel regimes (`wind_speed >= 5.0`), exterior air (`indoor == 0`) uses
        // separate `p_force` so inlet/outlet sponge forcing does not contaminate convective aerodynamic
        // pressure `p`; enclosed indoor air (`indoor == 1`) shares warm-start pressure across both projections.
        self.enforce_velocity_bcs();
        if self.env.wind_speed >= 5.0 {
            if self.has_indoor {
                for (pf, (&p_val, &ind)) in self
                    .p_force
                    .iter_mut()
                    .zip(self.p.iter().zip(self.indoor.iter()))
                {
                    if ind == 1 {
                        *pf = p_val;
                    }
                }
            }
            std::mem::swap(&mut self.p, &mut self.p_force);
            self.project_pressure(pressure_iters);
            std::mem::swap(&mut self.p, &mut self.p_force);
            if self.has_indoor {
                for (p_val, (&pf, &ind)) in self
                    .p
                    .iter_mut()
                    .zip(self.p_force.iter().zip(self.indoor.iter()))
                {
                    if ind == 1 {
                        *p_val = pf;
                    }
                }
            }
        } else {
            self.project_pressure(pressure_iters);
        }

        // 4. Advect velocity (MacCormack 2nd-order TVD-clamped) & project convective aerodynamic pressure
        self.advect_velocity(dt);
        self.diffuse_velocity(dt);
        self.enforce_velocity_bcs();
        self.project_pressure(pressure_iters);

        // 5. Advect & diffuse temperature, absolute humidity ratio, and smoke tracer
        self.advect_scalars(dt);
        self.diffuse_thermal_and_humidity(dt);

        // 6. Psychrometric condensation clamp (excess moisture condenses out at 100% RH)
        self.apply_condensation(dt);

        // 7. Update smoothed pressure, wall-adjacent surface wetness, and indoor stagnation
        self.update_surface_and_flow_metrics(dt);
    }

    fn apply_fixtures_and_outdoor(&mut self, dt: f32) {
        let nx = self.nx;
        let ny = self.ny;
        let out_t = self.env.outdoor_temp;
        let out_w = humidity_ratio_from_rh(out_t, self.env.outdoor_rh);
        let wx = self.env.wind_speed * self.env.wind_angle.cos();
        let wy = self.env.wind_speed * self.env.wind_angle.sin();
        let t_scale = self.env.thermal_speed.clamp(0.2, 5.0);

        // Wind-tunnel exterior relaxation: smooth quadratic sponge ramp across edge_dist < 8
        // (eliminating Gibbs inflow ringing at 13.5+ m/s), transitioning cleanly to gentle
        // free-air relaxation so Karman wakes and Bernoulli roof suction emerge naturally.
        let relax_v_border = ((1.8 + 0.45 * self.env.wind_speed) * dt * 4.0).min(0.92);
        let relax_s_border = (1.6 * dt * t_scale * 4.0).min(0.92);
        let relax_v_free = (1.8 * dt * 0.08).min(0.85);
        let relax_s_free = (1.6 * dt * t_scale * 0.18).min(0.85);
        let smoke_damp_border = if self.smoke_rake.mode == 1 {
            (1.0 - 0.35 * dt).max(0.0)
        } else {
            (1.0 - 4.0 * dt).max(0.0)
        };
        let smoke_damp_free = if self.smoke_rake.mode == 1 {
            (1.0 - 0.08 * dt).max(0.0)
        } else if self.smoke_rake.mode == 2 {
            (1.0 - 0.16 * dt).max(0.0)
        } else {
            (1.0 - 0.65 * dt).max(0.0)
        };
        for y in 0..ny {
            let row = y * nx;
            for x in 0..nx {
                let idx = row + x;
                if self.solid[idx] == 1 {
                    continue;
                }
                if self.indoor[idx] == 0 {
                    let edge_dist = x.min(nx - 1 - x).min(y.min(ny - 1 - y));
                    let t_edge = if edge_dist < 8 {
                        let u = 1.0 - (edge_dist as f32 / 8.0);
                        u * u
                    } else {
                        0.0
                    };
                    let rv = relax_v_free + (relax_v_border - relax_v_free) * t_edge;
                    let rs = relax_s_free + (relax_s_border - relax_s_free) * t_edge;
                    let smoke_damp =
                        smoke_damp_free + (smoke_damp_border - smoke_damp_free) * t_edge;
                    self.u[idx] += (wx - self.u[idx]) * rv;
                    self.v[idx] += (wy - self.v[idx]) * rv;
                    self.temp[idx] += (out_t - self.temp[idx]) * rs;
                    self.hum_w[idx] += (out_w - self.hum_w[idx]) * rs;
                    self.smoke[idx] *= smoke_damp;
                }
            }
        }

        // Apply active HVAC fixtures
        // Clone fixtures list cheaply (usually 4-25 items) to avoid borrow conflict
        let fixtures = self.fixtures.clone();
        for f in &fixtures {
            match f.kind {
                FixtureKind::Window => {
                    let open = f.open_ratio.clamp(0.0, 1.0);
                    let (x0, y0, x1, y1) = f.segment_grid(nx, ny);
                    let dx = x1 - x0;
                    let dy = y1 - y0;
                    let len = (dx * dx + dy * dy).sqrt().max(1.0);
                    // Unit normal pointing across the window
                    let norm_x = -dy / len;
                    let norm_y = dx / len;
                    let wind_n = wx * norm_x + wy * norm_y;

                    let steps = (len * 1.5).ceil().max(1.0) as usize;
                    if open >= 0.08 {
                        // When ambient wind is active, couple outdoor wind & weather across open aperture.
                        // When wind_speed < 0.05, treat the open window as a pure zero-pressure open boundary
                        // so fan-driven outflow (e.g. Bernoulli 1m-back fan) is never damped toward zero.
                        if self.env.wind_speed >= 0.05 {
                            let tang_x = dx / len;
                            let tang_y = dy / len;
                            let wind_t = wx * tang_x + wy * tang_y;
                            let wind_mag = (wx * wx + wy * wy).sqrt();
                            let normal_align = if wind_mag > 1e-4 {
                                (wind_n.abs() / wind_mag).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };

                            // Determine outward normal (pointing from indoor -> exterior sky/air) for
                            // tangential Bernoulli/Venturi suction (e.g., dome oculus, car side windows).
                            let mid_x = 0.5 * (x0 + x1);
                            let mid_y = 0.5 * (y0 + y1);
                            let p_pos_x = (mid_x + norm_x * 4.0).clamp(1.0, (nx - 2) as f32) as usize;
                            let p_pos_y = (mid_y + norm_y * 4.0).clamp(1.0, (ny - 2) as f32) as usize;
                            let p_neg_x = (mid_x - norm_x * 4.0).clamp(1.0, (nx - 2) as f32) as usize;
                            let p_neg_y = (mid_y - norm_y * 4.0).clamp(1.0, (ny - 2) as f32) as usize;
                            let pos_indoor = self.indoor[p_pos_y * nx + p_pos_x] == 1;
                            let neg_indoor = self.indoor[p_neg_y * nx + p_neg_x] == 1;
                            let (out_nx, out_ny, has_outward) = if pos_indoor && !neg_indoor {
                                (-norm_x, -norm_y, true)
                            } else if neg_indoor && !pos_indoor {
                                (norm_x, norm_y, true)
                            } else {
                                (0.0, 0.0, false)
                            };
                            let bernoulli_suction = if has_outward && normal_align < 0.35 && wind_t.abs() > 2.5 {
                                (wind_t.abs() * 0.34).min(4.2) * (1.0 - normal_align) * open
                            } else {
                                0.0
                            };
                            // High-speed tangential shear over a side aperture in top-down mode
                            // (e.g. car side window at highway speed) creates Helmholtz B-pillar
                            // scooping: trailing edge deflects slipstream air inward while leading
                            // edge vents air outward, driving a realistic mass-conserving cabin flush.
                            let highway_scoop = !self.env.gravity_mode
                                && has_outward
                                && normal_align < 0.35
                                && wind_t.abs() > 4.0;
                            let scoop_strength = if highway_scoop {
                                (wind_t.abs() * 0.62).min(9.0) * (1.0 - normal_align) * open
                            } else {
                                0.0
                            };

                            let margin = (1.0 - open) * 0.5;
                            let rad: i32 = if bernoulli_suction > 0.05 || highway_scoop { 3 } else { 2 };
                            let rad2_norm = if rad == 3 { 11.5 } else { 6.5 };
                            for s in 0..=steps {
                                let frac = s as f32 / steps as f32;
                                if open < 0.85 && (frac < margin || frac > 1.0 - margin) {
                                    continue;
                                }
                                // Fraction measured along wind direction (0 = leading edge, 1 = trailing B-pillar)
                                let wind_frac = if wind_t >= 0.0 { frac } else { 1.0 - frac };
                                let cx = x0 + dx * frac;
                                let cy = y0 + dy * frac;
                                let ix = cx.round() as i32;
                                let iy = cy.round() as i32;
                                for oy in -rad..=rad {
                                    for ox in -rad..=rad {
                                        let px = ix + ox;
                                        let py = iy + oy;
                                        if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1
                                        {
                                            continue;
                                        }
                                        let idx = (py as usize) * nx + (px as usize);
                                        if self.solid[idx] == 1 {
                                            continue;
                                        }
                                        let d2 = (ox * ox + oy * oy) as f32;
                                        let falloff = (1.0 - d2 / rad2_norm).max(0.0);
                                        if falloff <= 0.0 {
                                            continue;
                                        }
                                        let cur_u = self.u[idx];
                                        let cur_v = self.v[idx];
                                        let cur_n = cur_u * norm_x + cur_v * norm_y;
                                        let cur_t = cur_u * tang_x + cur_v * tang_y;

                                        let venturi = 1.0 + (1.0 - open) * 0.35;
                                        let target_n = wind_n * (venturi + 0.25);
                                        let target_t = wind_t * venturi;
                                        let blend_n = (3.4 * dt * open * falloff * normal_align).min(0.65);
                                        let blend_t =
                                            (3.4 * dt * open * falloff * (0.22 + 0.78 * normal_align))
                                                .min(0.65);
                                        let mut next_u =
                                            (cur_n + (target_n - cur_n) * blend_n) * norm_x
                                                + (cur_t + (target_t - cur_t) * blend_t) * tang_x;
                                        let mut next_v =
                                            (cur_n + (target_n - cur_n) * blend_n) * norm_y
                                                + (cur_t + (target_t - cur_t) * blend_t) * tang_y;

                                        if highway_scoop {
                                            // Leading half vents outward (+out_n), trailing B-pillar half
                                            // scoops high-speed slipstream inward (-out_n) to drive turbulent flush.
                                            let scoop_dir = if wind_frac < 0.45 {
                                                1.0f32
                                            } else if wind_frac > 0.55 {
                                                -1.0f32
                                            } else {
                                                0.0f32
                                            };
                                            if scoop_dir.abs() > 0.1 {
                                                let s_blend = (8.5 * dt * falloff).min(0.72);
                                                let target_out = scoop_dir * scoop_strength;
                                                let cur_out = next_u * out_nx + next_v * out_ny;
                                                let delta_out = (target_out - cur_out) * s_blend;
                                                next_u += out_nx * delta_out;
                                                next_v += out_ny * delta_out;
                                            }
                                            // Strong tangential shear injection across open side window
                                            let shear_blend = (5.0 * dt * falloff).min(0.55);
                                            let cur_tan = next_u * tang_x + next_v * tang_y;
                                            let delta_tan = (wind_t * 0.78 - cur_tan) * shear_blend;
                                            next_u += tang_x * delta_tan;
                                            next_v += tang_y * delta_tan;
                                        } else if bernoulli_suction > 0.05 {
                                            // Tangential Bernoulli suction: skimming wind over a roof oculus
                                            // lowers external static pressure and draws indoor air out.
                                            let b_suck = (7.2 * dt * falloff).min(0.64);
                                            let cur_out = next_u * out_nx + next_v * out_ny;
                                            let add_out = (bernoulli_suction - cur_out).max(0.0) * b_suck;
                                            next_u += out_nx * add_out;
                                            next_v += out_ny * add_out;
                                        }

                                        self.u[idx] = next_u.clamp(-MAX_VEL, MAX_VEL);
                                        self.v[idx] = next_v.clamp(-MAX_VEL, MAX_VEL);

                                        // Couple outdoor temp/humidity across head-on openings and
                                        // highway trailing-edge B-pillar inflow; let pure Bernoulli
                                        // exhaust openings vent warm indoor plumes visibly outdoors.
                                        let scalar_align = if highway_scoop {
                                            if wind_frac > 0.55 {
                                                0.92
                                            } else {
                                                0.12
                                            }
                                        } else if bernoulli_suction > 0.05 {
                                            normal_align
                                        } else {
                                            0.18 + 0.82 * normal_align
                                        };
                                        let blend_s =
                                            (2.8 * dt * t_scale * open * falloff * scalar_align)
                                                .min(0.55);
                                        self.temp[idx] += (out_t - self.temp[idx]) * blend_s;
                                        self.hum_w[idx] += (out_w - self.hum_w[idx]) * blend_s;
                                        if self.env.wind_speed > 0.4 {
                                            self.smoke[idx] = (self.smoke[idx]
                                                + 0.35 * dt * open * falloff)
                                                .min(0.75);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Closed glass window: conductive thermal bridge to outdoor temperature!
                        // Cold winter glass chills adjacent indoor air (realistic drafts & window condensation).
                        let glass_k = (0.48 * dt * t_scale * (1.2 - 0.55 * self.env.insulation))
                            .clamp(0.015, 0.22);
                        for s in 0..=steps {
                            let frac = s as f32 / steps as f32;
                            let ix = (x0 + dx * frac).round() as i32;
                            let iy = (y0 + dy * frac).round() as i32;
                            for oy in -2i32..=2 {
                                for ox in -2i32..=2 {
                                    let px = ix + ox;
                                    let py = iy + oy;
                                    if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1
                                    {
                                        continue;
                                    }
                                    let idx = (py as usize) * nx + (px as usize);
                                    if self.solid[idx] == 0 && self.indoor[idx] == 1 {
                                        self.temp[idx] += (out_t - self.temp[idx]) * glass_k;
                                    }
                                }
                            }
                        }
                    }
                }

                FixtureKind::Ac => {
                    if !f.enabled {
                        continue;
                    }
                    let cx = f.x * nx as f32;
                    let cy = f.y * ny as f32;
                    let swing = if f.auto_swing {
                        (self.sim_time * 1.15 + f.id as f32 * 0.7).sin() * 0.46
                    } else {
                        0.0
                    };
                    let dir = f.angle + swing;
                    let dx = dir.cos();
                    let dy = dir.sin();
                    let perp_x = -dy;
                    let perp_y = dx;

                    let jet_speed = f.power.clamp(0.5, 6.0);
                    let half_span = (0.42 * f.width * nx as f32).clamp(2.2, 8.0);

                    // Sample return air temperature/humidity just behind/around the AC intake
                    let rx = (cx - dx * 2.5).clamp(1.0, (nx - 2) as f32) as usize;
                    let ry = (cy - dy * 2.5).clamp(1.0, (ny - 2) as f32) as usize;
                    let ridx = ry * nx + rx;
                    let intake_t = if self.solid[ridx] == 0 {
                        self.temp[ridx]
                    } else {
                        self.temp[(cy.clamp(1.0, (ny - 2) as f32) as usize) * nx
                            + (cx.clamp(1.0, (nx - 2) as f32) as usize)]
                    };
                    let intake_w = if self.solid[ridx] == 0 {
                        self.hum_w[ridx]
                    } else {
                        humidity_ratio_from_rh(intake_t, 50.0)
                    };

                    // Conditioned supply air based on AC mode
                    let (supply_t, supply_w) = match f.ac_mode {
                        AcMode::Cool => {
                            // Blow cold air slightly below target until room reaches target
                            let out_t = if intake_t > f.target_temp {
                                (f.target_temp - 3.5).clamp(11.0, 26.0)
                            } else {
                                f.target_temp
                            };
                            // Real AC evaporator coil runs at ~6-8°C, condensing moisture well below supply dew point
                            let coil_w = saturation_humidity_ratio(6.5) * 0.85;
                            (out_t, intake_w.min(coil_w))
                        }
                        AcMode::Heat => {
                            let out_t = if intake_t < f.target_temp {
                                (f.target_temp + 8.0).clamp(22.0, 44.0)
                            } else {
                                f.target_temp
                            };
                            (out_t, intake_w)
                        }
                        AcMode::Dry => {
                            let out_t = (intake_t - 0.8).clamp(18.0, 28.0);
                            // Real residential dry-mode evaporator settles around ~42% RH (never recursive 9% desert air)
                            let target_w = humidity_ratio_from_rh(out_t, 42.0);
                            let dry_w = intake_w.min(target_w);
                            (out_t, dry_w)
                        }
                        AcMode::Fan => (intake_t, intake_w),
                    };

                    // Inject conditioned jet forward along louver span
                    let n_steps = (half_span * 2.5).ceil().max(4.0) as usize;
                    for s in 0..=n_steps {
                        let lat = -half_span + (2.0 * half_span * s as f32 / n_steps as f32);
                        for fwd in 1..=6 {
                            let fdist = fwd as f32 * 0.9;
                            let gx = cx + perp_x * lat + dx * fdist;
                            let gy = cy + perp_y * lat + dy * fdist;
                            let ix = gx.round() as i32;
                            let iy = gy.round() as i32;
                            if ix < 1 || ix >= nx as i32 - 1 || iy < 1 || iy >= ny as i32 - 1 {
                                continue;
                            }
                            let idx = (iy as usize) * nx + (ix as usize);
                            if self.solid[idx] == 1 {
                                continue;
                            }
                            let lat_profile = 1.0 - (lat / (half_span + 1.0)).powi(2).min(0.8);
                            let fwd_falloff = 1.08 - 0.12 * fwd as f32;
                            let strength = (lat_profile * fwd_falloff).clamp(0.2, 1.0);
                            let bv = (14.0 * dt * strength).min(0.92);
                            let bs = (14.0 * dt * t_scale * strength).min(0.92);

                            self.u[idx] += (dx * jet_speed - self.u[idx]) * bv;
                            self.v[idx] += (dy * jet_speed - self.v[idx]) * bv;
                            if f.ac_mode != AcMode::Fan {
                                self.temp[idx] += (supply_t - self.temp[idx]) * bs;
                                self.hum_w[idx] += (supply_w - self.hum_w[idx]) * bs;
                            }
                            self.smoke[idx] =
                                (self.smoke[idx] + 1.15 * dt * strength).min(0.95);
                        }
                    }

                    // Gentle return intake suction slightly behind/sides of the AC unit for mass balance
                    for s in 0..=n_steps {
                        let lat = -half_span + (2.0 * half_span * s as f32 / n_steps as f32);
                        let gx = cx + perp_x * lat - dx * 1.4;
                        let gy = cy + perp_y * lat - dy * 1.4;
                        let ix = gx.round() as i32;
                        let iy = gy.round() as i32;
                        if ix < 1 || ix >= nx as i32 - 1 || iy < 1 || iy >= ny as i32 - 1 {
                            continue;
                        }
                        let idx = (iy as usize) * nx + (ix as usize);
                        if self.solid[idx] == 0 {
                            let bv = (3.0 * dt).min(0.35);
                            self.u[idx] += (dx * jet_speed * 0.45 - self.u[idx]) * bv;
                            self.v[idx] += (dy * jet_speed * 0.45 - self.v[idx]) * bv;
                        }
                    }
                }

                FixtureKind::Heater => {
                    if !f.enabled {
                        continue;
                    }
                    let cx = f.x * nx as f32;
                    let cy = f.y * ny as f32;
                    let dir = f.angle;
                    let dx = dir.cos();
                    let dy = dir.sin();
                    let perp_x = -dy;
                    let perp_y = dx;
                    let half_span = (0.45 * f.width * nx as f32).clamp(2.0, 9.0);
                    let heat_t = f.target_temp.clamp(26.0, 120.0);
                    let pwr = f.power.clamp(0.2, 3.0);

                    let n_steps = (half_span * 2.5).ceil().max(3.0) as usize;
                    for s in 0..=n_steps {
                        let lat = -half_span + (2.0 * half_span * s as f32 / n_steps as f32);
                        for fwd in -1..=3 {
                            let gx = cx + perp_x * lat + dx * (fwd as f32 * 0.85);
                            let gy = cy + perp_y * lat + dy * (fwd as f32 * 0.85);
                            let ix = gx.round() as i32;
                            let iy = gy.round() as i32;
                            if ix < 1 || ix >= nx as i32 - 1 || iy < 1 || iy >= ny as i32 - 1 {
                                continue;
                            }
                            let idx = (iy as usize) * nx + (ix as usize);
                            if self.solid[idx] == 1 {
                                continue;
                            }
                            let falloff = (1.0 - (fwd as f32).abs() / 4.2).max(0.2);
                            let bs = (4.5 * dt * t_scale * pwr * falloff).min(0.65);
                            self.temp[idx] += (heat_t - self.temp[idx]) * bs;

                            // Natural convective plume: wall-mounted radiators in vertical cross-section
                            // (`gravity_mode` with near-horizontal normal) rise strongly upward off the
                            // fins while spreading gently away from the wall.
                            let plume_speed = 0.72 * pwr * falloff;
                            let bv = (3.8 * dt).min(0.45);
                            let (pvx, pvy) = if self.env.gravity_mode && dy.abs() < 0.35 {
                                (dx * plume_speed * 0.28, -plume_speed * 0.95)
                            } else {
                                (dx * plume_speed, dy * plume_speed)
                            };
                            self.u[idx] += (pvx - self.u[idx]) * bv;
                            self.v[idx] += (pvy - self.v[idx]) * bv;
                            self.smoke[idx] =
                                (self.smoke[idx] + 0.55 * dt * falloff * pwr.min(1.5)).min(0.85);
                        }
                    }
                }

                FixtureKind::FloorHeat => {
                    if !f.enabled {
                        continue;
                    }
                    let (x0, y0, x1, y1) = f.obb_bounds_grid(nx, ny);
                    let is_cool_plate = f.ac_mode == AcMode::Cool;
                    let target = if is_cool_plate {
                        f.target_temp.clamp(-24.0, 20.0)
                    } else {
                        f.target_temp.clamp(21.0, 52.0)
                    };
                    let pwr = f.power.clamp(0.15, 3.0);
                    let bs = if is_cool_plate {
                        (3.6 * dt * t_scale * pwr).min(0.68)
                    } else {
                        (1.15 * dt * t_scale * pwr).min(0.32)
                    };

                    for y in y0..=y1 {
                        let row = y * nx;
                        for x in x0..=x1 {
                            let idx = row + x;
                            if self.solid[idx] == 1 || !f.contains_grid_cell(x, y, nx, ny) {
                                continue;
                            }
                            if is_cool_plate {
                                // Evaporator / chilled liner cools interior air cleanly so real Boussinesq
                                // gravity drives sinking cold plumes without artificial jets.
                                if self.temp[idx] > target {
                                    self.temp[idx] += (target - self.temp[idx]) * bs;
                                }
                                let cold_w = saturation_humidity_ratio(target.max(-18.0)) * 0.75;
                                self.hum_w[idx] = self.hum_w[idx].min(cold_w);
                                self.smoke[idx] = (self.smoke[idx] + 0.65 * dt * pwr).min(0.88);
                                continue;
                            }
                            // Gentle, uniform radiant warming across the oriented floor/wall zone
                            if self.temp[idx] < target {
                                self.temp[idx] += (target - self.temp[idx]) * bs;
                            }
                            // Subtle radiant convection cells (in gravity mode, spatially modulate upward
                            // buoyancy so Rayleigh-Benard plumes break symmetry immediately instead of
                            // cancelling under incompressible pressure projection).
                            let phase = self.sim_time * 0.7 + x as f32 * 0.14 + y as f32 * 0.11;
                            let micro = 0.08 * pwr * dt;
                            self.u[idx] += phase.cos() * micro;
                            self.v[idx] += if self.env.gravity_mode {
                                let roll =
                                    0.65 + 0.65 * (x as f32 * 0.18 + self.sim_time * 0.5).sin();
                                -1.1 * pwr * roll * dt
                            } else {
                                phase.sin() * micro
                            };
                        }
                    }
                }

                FixtureKind::Humidifier => {
                    if !f.enabled {
                        continue;
                    }
                    let cx = f.x * nx as f32;
                    let cy = f.y * ny as f32;
                    let dx = f.angle.cos();
                    let dy = f.angle.sin();
                    let steam_t = f.target_temp.clamp(14.0, 50.0);
                    let pwr = f.power.clamp(0.2, 3.0);
                    let sat_w = saturation_humidity_ratio(steam_t) * 0.96;

                    // Scale footprint with fixture width/height so wide evaporative basins (e.g. Badgir pool)
                    // condition the entire shaft cross-section while compact nozzles stay localized.
                    let rx = (0.5 * f.width * nx as f32).max(3.0);
                    let ry = (0.5 * f.height * ny as f32).max(3.0);
                    let ox_max = rx.ceil() as i32;
                    let oy_max = ry.ceil() as i32;
                    let ix_c = cx.round() as i32;
                    let iy_c = cy.round() as i32;

                    for oy in -oy_max..=oy_max {
                        for ox in -ox_max..=ox_max {
                            let px = ix_c + ox;
                            let py = iy_c + oy;
                            if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1 {
                                continue;
                            }
                            let idx = (py as usize) * nx + (px as usize);
                            if self.solid[idx] == 1 {
                                continue;
                            }
                            let nd2 = (ox as f32 / rx).powi(2) + (oy as f32 / ry).powi(2);
                            if nd2 > 1.05 {
                                continue;
                            }
                            let w = (1.0 - nd2 * nd2).clamp(0.0, 1.0);
                            let bs = (5.2 * dt * t_scale * pwr * w).min(0.8);
                            self.hum_w[idx] += (sat_w - self.hum_w[idx]) * bs;
                            let thermal_blend = if steam_t < self.temp[idx] {
                                // Evaporative cooling absorbs latent heat across the wet basin surface
                                (9.5 * dt * t_scale * pwr * w).min(0.92)
                            } else {
                                bs * 0.72
                            };
                            self.temp[idx] += (steam_t - self.temp[idx]) * thermal_blend;

                            let jet = if steam_t >= 25.0 {
                                0.8 * pwr * w
                            } else {
                                1.05 * pwr * w
                            };
                            let bv = (4.2 * dt).min(0.5);
                            self.u[idx] += (dx * jet - self.u[idx]) * bv;
                            self.v[idx] += (dy * jet - self.v[idx]) * bv;
                            self.smoke[idx] = (self.smoke[idx] + 1.4 * dt * w * pwr).min(1.0);
                        }
                    }
                }

                FixtureKind::ExhaustFan => {
                    if !f.enabled {
                        continue;
                    }
                    let cx = f.x * nx as f32;
                    let cy = f.y * ny as f32;
                    let dx = f.angle.cos();
                    let dy = f.angle.sin();
                    let perp_x = -dy;
                    let perp_y = dx;
                    let speed = f.power.clamp(0.5, 7.0);
                    let gscale = (nx as f32 / 240.0).max(0.45);

                    // Detect if the fan casing sits flush inside an open window aperture
                    // (within ~3.2% of domain width, ~7.7 cells at 240x150).
                    let flush_thresh = 0.032 * nx as f32;
                    let mut flush_to_window = false;
                    for other in &fixtures {
                        if other.kind == FixtureKind::Window && other.open_ratio >= 0.08 {
                            let (wx0, wy0, wx1, wy1) = other.segment_grid(nx, ny);
                            let vx = wx1 - wx0;
                            let vy = wy1 - wy0;
                            let len2 = (vx * vx + vy * vy).max(1e-4);
                            let t = (((cx - wx0) * vx + (cy - wy0) * vy) / len2).clamp(0.0, 1.0);
                            let proj_x = wx0 + t * vx;
                            let proj_y = wy0 + t * vy;
                            let dist = ((cx - proj_x).powi(2) + (cy - proj_y).powi(2)).sqrt();
                            if dist <= flush_thresh {
                                flush_to_window = true;
                                break;
                            }
                        }
                    }

                    // Core fan blades: intake suction (reaches ~2x radius behind fan) + directional discharge
                    let r_core = (5.0 * gscale).clamp(3.0, 6.0);
                    let r_intake = (r_core * 2.2).clamp(6.0, 12.0);
                    let r_int = r_intake.ceil() as i32;
                    let core_speed = if flush_to_window { speed * 0.72 } else { speed };
                    for oy in -r_int..=r_int {
                        for ox in -r_int..=r_int {
                            let px = cx.round() as i32 + ox;
                            let py = cy.round() as i32 + oy;
                            if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1 {
                                continue;
                            }
                            let idx = (py as usize) * nx + (px as usize);
                            if self.solid[idx] == 1 {
                                continue;
                            }
                            let rx = ox as f32;
                            let ry = oy as f32;
                            let dist = (rx * rx + ry * ry).sqrt();
                            let dot = rx * dx + ry * dy;
                            if dot >= -0.5 {
                                if dist > r_core + 0.2 {
                                    continue;
                                }
                                let falloff = (1.0 - dist / (r_core + 0.4)).max(0.0);
                                let bv = (9.0 * dt * falloff).min(0.8);
                                self.u[idx] += (dx * core_speed - self.u[idx]) * bv;
                                self.v[idx] += (dy * core_speed - self.v[idx]) * bv;
                            } else if dist > 0.5 && dist <= r_intake {
                                // Smooth radial intake suction behind fan housing
                                let inv_d = 1.0 / dist;
                                let falloff = (1.0 - dist / (r_intake + 0.5)).max(0.0);
                                let pull = core_speed * 0.85 * falloff;
                                let bv = (6.5 * dt * falloff).min(0.58);
                                self.u[idx] += (-rx * inv_d * pull - self.u[idx]) * bv;
                                self.v[idx] += (-ry * inv_d * pull - self.v[idx]) * bv;
                            }
                        }
                    }

                    if flush_to_window {
                        // Flush box-fan housing occupies/chokes the surrounding window aperture flanks,
                        // blocking lateral bypass entrainment around the shroud.
                        let shroud_half = (12.0 * gscale).ceil() as i32;
                        let core_half = (3.0 * gscale).max(1.8);
                        let depth = (2.5 * gscale).ceil() as i32;
                        let choke = (1.0 - 18.0 * dt).clamp(0.25, 0.85);
                        for lat in -shroud_half..=shroud_half {
                            if (lat as f32).abs() <= core_half {
                                continue;
                            }
                            for fwd in -depth..=depth {
                                let px = (cx + perp_x * lat as f32 + dx * fwd as f32).round() as i32;
                                let py = (cy + perp_y * lat as f32 + dy * fwd as f32).round() as i32;
                                if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1 {
                                    continue;
                                }
                                let idx = (py as usize) * nx + (px as usize);
                                if self.solid[idx] == 0 {
                                    self.u[idx] *= choke;
                                    self.v[idx] *= choke;
                                }
                            }
                        }
                    } else {
                        // Open-air Bernoulli shear entrainment cone ahead of the fan:
                        // high-velocity jet core creates a low-pressure shear envelope that pulls
                        // a wide plume of surrounding ambient room air straight forward!
                        let cone_len = (0.14 * nx as f32).round().max(10.0) as i32;
                        let start_fwd = (3.0 * gscale).round().max(2.0) as i32;
                        let max_lat = (0.085 * nx as f32).round().max(6.0) as i32;
                        for lat in -max_lat..=max_lat {
                            let lat_f = lat as f32;
                            for fwd in start_fwd..=cone_len {
                                let frac = fwd as f32 / cone_len as f32;
                                let cone_half = (3.2 * gscale) + frac * (0.072 * nx as f32);
                                if lat_f.abs() > cone_half {
                                    continue;
                                }
                                let px = (cx + dx * fwd as f32 + perp_x * lat_f).round() as i32;
                                let py = (cy + dy * fwd as f32 + perp_y * lat_f).round() as i32;
                                if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1 {
                                    break;
                                }
                                let idx = (py as usize) * nx + (px as usize);
                                if self.solid[idx] == 1 {
                                    // Wall blocks further entrainment along this ray
                                    break;
                                }
                                let lat_norm = (lat_f / cone_half).abs();
                                let lat_profile = (1.0 - lat_norm * lat_norm).max(0.0);
                                let axial_decay = 1.0 - 0.35 * frac;
                                let target_spd = speed * 0.92 * axial_decay * (0.45 + 0.55 * lat_profile);
                                // Gently pull lateral flank air inward toward the jet + drive it forward
                                let inward = if lat_f.abs() > 0.5 {
                                    -lat_f.signum() * speed * 0.16 * lat_norm * (1.0 - frac * 0.5)
                                } else {
                                    0.0
                                };
                                let tvx = dx * target_spd + perp_x * inward;
                                let tvy = dy * target_spd + perp_y * inward;
                                let bv = (4.6 * dt * lat_profile).min(0.45);
                                self.u[idx] = (self.u[idx] + (tvx - self.u[idx]) * bv)
                                    .clamp(-MAX_VEL, MAX_VEL);
                                self.v[idx] = (self.v[idx] + (tvy - self.v[idx]) * bv)
                                    .clamp(-MAX_VEL, MAX_VEL);
                                self.smoke[idx] = (self.smoke[idx] + 0.25 * dt * lat_profile).min(0.7);
                            }
                        }
                    }
                }

                FixtureKind::Door => {}
            }
        }

        if self.smoke_rake.mode != 0 {
            self.apply_smoke_rake(dt);
        }
    }

    /// Inject parallel wind-tunnel smoke rake bands (mode 1 = upwind edge, mode 2 = indoor line/point).
    fn apply_smoke_rake(&mut self, dt: f32) {
        let cfg = self.smoke_rake;
        let strength = cfg.intensity * cfg.pulse_gain;
        if cfg.mode == 0 || strength <= 0.01 {
            return;
        }
        let nx = self.nx;
        let ny = self.ny;
        let bands = cfg.bands.clamp(1, 15) as usize;
        let rate = (5.8 * dt * strength).min(0.95);
        let rad: i32 = 2;

        if cfg.mode == 1 {
            // Upwind edge F1 laminar rake: crisp spaced filaments perpendicular to wind direction
            let wx = self.env.wind_angle.cos();
            let wy = self.env.wind_angle.sin();
            let r_band: i32 = 1;
            let rate_rake = (11.0 * dt * strength).min(1.0);
            for b in 0..bands {
                let frac = (b as f32 + 0.5) / bands as f32;
                let span = 0.12 + frac * 0.76;
                let (cx, cy) = if wx.abs() >= wy.abs() {
                    let x = if wx >= 0.0 { 7.0 } else { (nx - 8) as f32 };
                    (x, span * ny as f32)
                } else {
                    let y = if wy >= 0.0 { 7.0 } else { (ny - 8) as f32 };
                    (span * nx as f32, y)
                };
                let ix = cx.round() as i32;
                let iy = cy.round() as i32;
                for oy in -r_band..=r_band {
                    for ox in -r_band..=r_band {
                        let px = ix + ox;
                        let py = iy + oy;
                        if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1 {
                            continue;
                        }
                        let d2 = (ox * ox + oy * oy) as f32;
                        if d2 > 2.2 {
                            continue;
                        }
                        let idx = (py as usize) * nx + (px as usize);
                        if self.solid[idx] == 1 {
                            continue;
                        }
                        let w = (1.0 - d2 / 2.6).max(0.0);
                        self.smoke[idx] = (self.smoke[idx] + rate_rake * w).min(1.0);
                        if cfg.temp_delta.abs() > 0.05 {
                            self.temp[idx] = (self.temp[idx] + cfg.temp_delta * 0.15 * w * dt)
                                .clamp(-25.0, MAX_TEMP);
                        }
                    }
                }
            }
        } else {
            // Mode 2: Indoor line or point dye emitter (works even with windSpeed == 0!)
            let tx = cfg.angle.cos();
            let ty = cfg.angle.sin();
            let half_len = 0.5 * cfg.length;
            for b in 0..bands {
                let f = if bands == 1 {
                    0.0
                } else {
                    (b as f32 / (bands - 1) as f32) * 2.0 - 1.0
                };
                let px_norm = (cfg.x + tx * half_len * f).clamp(0.02, 0.98);
                let py_norm = (cfg.y + ty * half_len * f).clamp(0.02, 0.98);
                let ix = (px_norm * nx as f32).round() as i32;
                let iy = (py_norm * ny as f32).round() as i32;
                for oy in -rad..=rad {
                    for ox in -rad..=rad {
                        let px = ix + ox;
                        let py = iy + oy;
                        if px < 1 || px >= nx as i32 - 1 || py < 1 || py >= ny as i32 - 1 {
                            continue;
                        }
                        let d2 = (ox * ox + oy * oy) as f32;
                        if d2 > 5.0 {
                            continue;
                        }
                        let idx = (py as usize) * nx + (px as usize);
                        if self.solid[idx] == 1 {
                            continue;
                        }
                        let w = (1.0 - d2 / 5.5).max(0.0);
                        self.smoke[idx] = (self.smoke[idx] + rate * w).min(1.0);
                        if cfg.temp_delta.abs() > 0.05 {
                            self.temp[idx] = (self.temp[idx] + cfg.temp_delta * 0.15 * w * dt)
                                .clamp(-25.0, MAX_TEMP);
                        }
                    }
                }
            }
        }
    }

    fn apply_buoyancy(&mut self, dt: f32) {
        let nx = self.nx;
        let ny = self.ny;
        // Reference indoor average temp for Boussinesq buoyancy
        let t_ref = if self.stats_buf[10] > 10.0 {
            self.stats_buf[0]
        } else {
            22.0
        };

        if self.env.gravity_mode {
            // Vertical cross-section mode: warm & humid air rises (-y), cold air sinks (+y).
            // Subtract the exact hydrostatic mean per contiguous horizontal air span [x0..x1]
            // (a horizontally uniform layer bounded by walls is a pure gradient with zero curl,
            // absorbed 100% by hydrostatic pressure — eliminating collocated-grid downward leak
            // inside stably stratified cold pools like open-top chest freezers while preserving
            // full baroclinic gravity currents wherever warm & cold air meet horizontally!).
            let beta_t = 0.24;
            let beta_w = 0.018;
            for y in 1..ny - 1 {
                let row = y * nx;
                let mut x = 1usize;
                while x < nx - 1 {
                    if self.solid[row + x] == 1 {
                        x += 1;
                        continue;
                    }
                    let span_start = x;
                    let mut sum_t = 0.0f32;
                    let mut sum_w = 0.0f32;
                    let mut count = 0usize;
                    while x < nx - 1 && self.solid[row + x] == 0 {
                        let idx = row + x;
                        sum_t += self.temp[idx];
                        sum_w += self.hum_w[idx];
                        count += 1;
                        x += 1;
                    }
                    let span_end = x;
                    let inv_c = 1.0 / (count.max(1) as f32);
                    let mean_t = sum_t * inv_c;
                    let mean_w = sum_w * inv_c;
                    // Subtract horizontal hydrostatic mean ONLY for bounded dense cold pools
                    // (mean_t < t_ref - 1.5), eliminating collocated-grid downward leakage inside
                    // open-top cold basins (like chest freezers) while preserving exact classic
                    // thermal plume buoyancy for all warm-heated rooms (Pantheon, Castle, Radiator).
                    let open_edge = span_start <= 1 || span_end >= nx - 1;
                    let ref_t = if !open_edge && mean_t < t_ref - 1.5 {
                        mean_t
                    } else {
                        t_ref
                    };
                    let ref_w = if !open_edge && mean_t < t_ref - 1.5 {
                        mean_w
                    } else {
                        9.0
                    };
                    for sx in span_start..span_end {
                        let idx = row + sx;
                        let dt_c = self.temp[idx] - ref_t;
                        let dw = self.hum_w[idx] - ref_w;
                        // +y is down in screen coords, so positive delta-T pushes in -y (upward!)
                        let ay = -(beta_t * dt_c + beta_w * dw);
                        self.v[idx] = (self.v[idx] + ay * dt).clamp(-MAX_VEL, MAX_VEL);
                    }
                }
            }
        } else {
            // Top-down floor-plan mode: horizontal thermal expansion & density-driven gravity currents!
            // Warm plumes naturally spread toward cooler air across doorways and rooms.
            let k_therm = 0.065 * dt;
            for y in 1..ny - 1 {
                let row = y * nx;
                for x in 1..nx - 1 {
                    let idx = row + x;
                    if self.solid[idx] == 1 {
                        continue;
                    }
                    let tl = if self.solid[idx - 1] == 0 {
                        self.temp[idx - 1]
                    } else {
                        self.temp[idx]
                    };
                    let tr = if self.solid[idx + 1] == 0 {
                        self.temp[idx + 1]
                    } else {
                        self.temp[idx]
                    };
                    let tu = if self.solid[idx - nx] == 0 {
                        self.temp[idx - nx]
                    } else {
                        self.temp[idx]
                    };
                    let td = if self.solid[idx + nx] == 0 {
                        self.temp[idx + nx]
                    } else {
                        self.temp[idx]
                    };
                    // Flow gently from hot regions toward cooler air (density current spreading)
                    let gx = tr - tl;
                    let gy = td - tu;
                    self.u[idx] = (self.u[idx] - gx * k_therm).clamp(-MAX_VEL, MAX_VEL);
                    self.v[idx] = (self.v[idx] - gy * k_therm).clamp(-MAX_VEL, MAX_VEL);
                }
            }
        }
    }

    fn apply_vorticity_confinement(&mut self, dt: f32) {
        let eps = self.env.vorticity.clamp(0.0, 4.5);
        if eps < 1e-3 {
            return;
        }
        let nx = self.nx;
        let ny = self.ny;
        self.curl.fill(0.0);

        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    continue;
                }
                let dv_dx = 0.5 * (self.v[i + 1] - self.v[i - 1]);
                let du_dy = 0.5 * (self.u[i + nx] - self.u[i - nx]);
                self.curl[i] = dv_dx - du_dy;
            }
        }

        let scale = eps * dt * 0.45;
        for y in 2..ny - 2 {
            let row = y * nx;
            for x in 2..nx - 2 {
                let i = row + x;
                if self.solid[i] == 1 {
                    continue;
                }
                // Skip immediately adjacent to solid walls to avoid wall-sticking artifacts
                if self.solid[i - 1] == 1
                    || self.solid[i + 1] == 1
                    || self.solid[i - nx] == 1
                    || self.solid[i + nx] == 1
                {
                    continue;
                }
                let dw_dx = 0.5 * (self.curl[i + 1].abs() - self.curl[i - 1].abs());
                let dw_dy = 0.5 * (self.curl[i + nx].abs() - self.curl[i - nx].abs());
                let mag = (dw_dx * dw_dx + dw_dy * dw_dy).sqrt() + 1e-5;
                let nx_v = dw_dx / mag;
                let ny_v = dw_dy / mag;
                let w = self.curl[i];
                self.u[i] = (self.u[i] + (ny_v * w) * scale).clamp(-MAX_VEL, MAX_VEL);
                self.v[i] = (self.v[i] - (nx_v * w) * scale).clamp(-MAX_VEL, MAX_VEL);
            }
        }
    }

    fn enforce_velocity_bcs(&mut self) {
        let nx = self.nx;
        let ny = self.ny;
        let ground_u = self.effective_ground_speed();
        // Stationary solid cells have zero velocity; moving-ground slab enforces tangential u = ground_u, v = 0.
        for i in 0..nx * ny {
            if self.solid[i] == 1 {
                self.u[i] = if self.solid_kind[i] == 4 { ground_u } else { 0.0 };
                self.v[i] = 0.0;
            }
        }
        // Open atmosphere zero-gradient outflow on non-solid outer boundary
        for x in 1..nx - 1 {
            let top = x;
            let bot = (ny - 1) * nx + x;
            if self.solid[top] == 0 {
                self.u[top] = self.u[top + nx];
                self.v[top] = self.v[top + nx];
            }
            if self.solid[bot] == 0 {
                self.u[bot] = self.u[bot - nx];
                self.v[bot] = self.v[bot - nx];
            }
        }
        for y in 0..ny {
            let left = y * nx;
            let right = left + (nx - 1);
            if self.solid[left] == 0 {
                self.u[left] = self.u[left + 1];
                self.v[left] = self.v[left + 1];
            }
            if self.solid[right] == 0 {
                self.u[right] = self.u[right - 1];
                self.v[right] = self.v[right - 1];
            }
        }
    }

    /// Red-Black SOR Poisson pressure projection with exact Neumann wall BCs and Dirichlet sky BCs.
    fn project_pressure(&mut self, iterations: usize) {
        let nx = self.nx;
        let ny = self.ny;

        // Compute divergence
        self.div.fill(0.0);
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    continue;
                }
                let ul = if self.solid[i - 1] == 1 {
                    0.0
                } else {
                    self.u[i - 1]
                };
                let ur = if self.solid[i + 1] == 1 {
                    0.0
                } else {
                    self.u[i + 1]
                };
                let vu = if self.solid[i - nx] == 1 {
                    0.0
                } else {
                    self.v[i - nx]
                };
                let vd = if self.solid[i + nx] == 1 {
                    0.0
                } else {
                    self.v[i + nx]
                };
                self.div[i] = -0.5 * ((ur - ul) + (vd - vu));
            }
        }

        // Warm-start pressure slightly damped for rapid convergence & zero drift
        for p_val in &mut self.p {
            *p_val *= 0.88;
        }
        // Zero pressure on outer domain boundary (open atmosphere)
        for x in 0..nx {
            self.p[x] = 0.0;
            self.p[(ny - 1) * nx + x] = 0.0;
        }
        for y in 0..ny {
            self.p[y * nx] = 0.0;
            self.p[y * nx + nx - 1] = 0.0;
        }

        // Red-Black SOR iterations (omega = 1.62 converges ~3x faster than Jacobi).
        // Invariant: `self.p[s] == 0.0` on all solid cells, so summing all 4 neighbors
        // without per-neighbor branches is mathematically identical to masking solid neighbors.
        let omega = 1.62f32;
        for _ in 0..iterations {
            for parity in 0..2 {
                for y in 1..ny - 1 {
                    let row = y * nx;
                    let start_x = 1 + ((y + parity) & 1);
                    let mut x = start_x;
                    while x < nx - 1 {
                        let i = row + x;
                        let deg = self.p_deg[i];
                        if deg != 0 {
                            let sum = self.div[i]
                                + self.p[i - 1]
                                + self.p[i + 1]
                                + self.p[i - nx]
                                + self.p[i + nx];
                            let target = if deg == 4 {
                                sum * 0.25
                            } else {
                                sum / deg as f32
                            };
                            self.p[i] += omega * (target - self.p[i]);
                        }
                        x += 2;
                    }
                }
            }
        }

        // Subtract pressure gradient from velocity
        let ground_u = self.effective_ground_speed();
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    self.u[i] = if self.solid_kind[i] == 4 { ground_u } else { 0.0 };
                    self.v[i] = 0.0;
                    continue;
                }
                let pc = self.p[i];
                let pl = if self.solid[i - 1] == 1 { pc } else { self.p[i - 1] };
                let pr = if self.solid[i + 1] == 1 { pc } else { self.p[i + 1] };
                let pu = if self.solid[i - nx] == 1 { pc } else { self.p[i - nx] };
                let pd = if self.solid[i + nx] == 1 { pc } else { self.p[i + nx] };
                self.u[i] = (self.u[i] - 0.5 * (pr - pl)).clamp(-MAX_VEL, MAX_VEL);
                self.v[i] = (self.v[i] - 0.5 * (pd - pu)).clamp(-MAX_VEL, MAX_VEL);
            }
        }
    }

    /// Bilinear sample with solid-cell wall clamping (prevents wall temperature/velocity bleeding).
    #[inline]
    fn sample_bilinear(
        field: &[f32],
        solid: &[u8],
        nx: usize,
        ny: usize,
        x: f32,
        y: f32,
        fallback: f32,
    ) -> (f32, f32, f32) {
        let cx = x.clamp(0.5, nx as f32 - 1.5);
        let cy = y.clamp(0.5, ny as f32 - 1.5);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let sx = cx - x0 as f32;
        let sy = cy - y0 as f32;

        let i00 = y0 * nx + x0;
        let i10 = y0 * nx + x1;
        let i01 = y1 * nx + x0;
        let i11 = y1 * nx + x1;

        let v00 = if solid[i00] == 1 { fallback } else { field[i00] };
        let v10 = if solid[i10] == 1 { fallback } else { field[i10] };
        let v01 = if solid[i01] == 1 { fallback } else { field[i01] };
        let v11 = if solid[i11] == 1 { fallback } else { field[i11] };

        let min_v = v00.min(v10).min(v01).min(v11);
        let max_v = v00.max(v10).max(v01).max(v11);

        let top = v00 + sx * (v10 - v00);
        let bot = v01 + sx * (v11 - v01);
        (top + sy * (bot - top), min_v, max_v)
    }

    /// Prevent high-CFL semi-Lagrangian traces from tunneling across thin solid walls/windows.
    #[inline]
    fn clamp_trace_solid(
        solid: &[u8],
        nx: usize,
        ny: usize,
        x: usize,
        y: usize,
        tx: f32,
        ty: f32,
    ) -> (f32, f32) {
        let xf = x as f32;
        let yf = y as f32;
        let dx = tx - xf;
        let dy = ty - yf;
        let max_d = dx.abs().max(dy.abs());
        if max_d <= 0.75 {
            return (tx, ty);
        }
        let steps = (max_d * 1.6).ceil() as usize;
        let max_x = (nx - 1) as f32;
        let max_y = (ny - 1) as f32;
        let mut lx = xf;
        let mut ly = yf;
        for s in 1..=steps {
            let frac = s as f32 / steps as f32;
            let cx = (xf + dx * frac).clamp(0.0, max_x);
            let cy = (yf + dy * frac).clamp(0.0, max_y);
            if solid[cy.round() as usize * nx + cx.round() as usize] == 1 {
                return (lx, ly);
            }
            lx = cx;
            ly = cy;
        }
        (tx, ty)
    }

    /// Bilinear sample directly from a velocity component field whose solid cells already hold
    /// exact boundary velocities (`0.0` on stationary walls, `ground_u` on rolling-road slab).
    #[inline]
    fn sample_bilinear_vel(field: &[f32], nx: usize, ny: usize, x: f32, y: f32) -> (f32, f32, f32) {
        let cx = x.clamp(0.5, nx as f32 - 1.5);
        let cy = y.clamp(0.5, ny as f32 - 1.5);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let sx = cx - x0 as f32;
        let sy = cy - y0 as f32;

        let i00 = y0 * nx + x0;
        let i10 = y0 * nx + x1;
        let i01 = y1 * nx + x0;
        let i11 = y1 * nx + x1;

        let v00 = field[i00];
        let v10 = field[i10];
        let v01 = field[i01];
        let v11 = field[i11];

        let min_v = v00.min(v10).min(v01).min(v11);
        let max_v = v00.max(v10).max(v01).max(v11);

        let top = v00 + sx * (v10 - v00);
        let bot = v01 + sx * (v11 - v01);
        (top + sy * (bot - top), min_v, max_v)
    }

    /// MacCormack 2nd-order TVD-clamped semi-Lagrangian advection for velocity,
    /// preserving exact rolling-road tangential velocity on `solid_kind == 4` ground cells.
    fn advect_velocity(&mut self, dt: f32) {
        let nx = self.nx;
        let ny = self.ny;
        let inv_dx = dt / self.cell_meters();
        let ground_u = self.effective_ground_speed();

        // Forward step (semi-Lagrangian)
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    self.u_hat[i] = if self.solid_kind[i] == 4 { ground_u } else { 0.0 };
                    self.v_hat[i] = 0.0;
                    continue;
                }
                let bx = x as f32 - self.u[i] * inv_dx;
                let by = y as f32 - self.v[i] * inv_dx;
                let (uh, _, _) = Self::sample_bilinear_vel(&self.u, nx, ny, bx, by);
                let (vh, _, _) = Self::sample_bilinear_vel(&self.v, nx, ny, bx, by);
                self.u_hat[i] = uh;
                self.v_hat[i] = vh;
            }
        }
        // Sync border ground cells in u_hat when rolling road is active
        if ground_u.abs() > 1e-5 && self.solid_ground_y < 1.0 {
            let g0 = ((self.solid_ground_y * ny as f32 - 0.5).ceil().max(0.0) as usize).min(ny);
            for y in g0..ny {
                let row = y * nx;
                self.u_hat[row] = ground_u;
                self.u_hat[row + nx - 1] = ground_u;
            }
            let last_row = (ny - 1) * nx;
            for x in 0..nx {
                if self.solid_kind[last_row + x] == 4 {
                    self.u_hat[last_row + x] = ground_u;
                }
            }
        }

        // Backward error estimate & TVD-clamped correction
        let drag = (1.0 - 0.14 * dt).clamp(0.9, 1.0);
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    self.u_tmp[i] = if self.solid_kind[i] == 4 { ground_u } else { 0.0 };
                    self.v_tmp[i] = 0.0;
                    continue;
                }
                let bx = x as f32 - self.u[i] * inv_dx;
                let by = y as f32 - self.v[i] * inv_dx;
                let fx = x as f32 + self.u[i] * inv_dx;
                let fy = y as f32 + self.v[i] * inv_dx;

                let (u_sl, u_min, u_max) = Self::sample_bilinear_vel(&self.u, nx, ny, bx, by);
                let (v_sl, v_min, v_max) = Self::sample_bilinear_vel(&self.v, nx, ny, bx, by);
                let (u_back, _, _) = Self::sample_bilinear_vel(&self.u_hat, nx, ny, fx, fy);
                let (v_back, _, _) = Self::sample_bilinear_vel(&self.v_hat, nx, ny, fx, fy);

                let u_mc = (u_sl + 0.5 * (self.u[i] - u_back)).clamp(u_min, u_max);
                let v_mc = (v_sl + 0.5 * (self.v[i] - v_back)).clamp(v_min, v_max);
                self.u_tmp[i] = (u_mc * drag).clamp(-MAX_VEL, MAX_VEL);
                self.v_tmp[i] = (v_mc * drag).clamp(-MAX_VEL, MAX_VEL);
            }
        }

        std::mem::swap(&mut self.u, &mut self.u_tmp);
        std::mem::swap(&mut self.v, &mut self.v_tmp);
    }

    fn diffuse_velocity(&mut self, dt: f32) {
        let a = (self.env.viscosity * dt / (self.cell_meters() * self.cell_meters())).clamp(0.0, 0.18);
        let nx = self.nx;
        let ny = self.ny;
        let ground_u = self.effective_ground_speed();
        if a >= 1e-5 {
            let inv = 1.0 / (1.0 + 4.0 * a);
            for y in 1..ny - 1 {
                let row = y * nx;
                for x in 1..nx - 1 {
                    let i = row + x;
                    if self.solid[i] == 1 {
                        self.u_tmp[i] = if self.solid_kind[i] == 4 { ground_u } else { 0.0 };
                        self.v_tmp[i] = 0.0;
                        continue;
                    }
                    self.u_tmp[i] = (self.u[i]
                        + a * (self.u[i - 1] + self.u[i + 1] + self.u[i - nx] + self.u[i + nx]))
                        * inv;
                    self.v_tmp[i] = (self.v[i]
                        + a * (self.v[i - 1] + self.v[i + 1] + self.v[i - nx] + self.v[i + nx]))
                        * inv;
                }
            }
            std::mem::swap(&mut self.u, &mut self.u_tmp);
            std::mem::swap(&mut self.v, &mut self.v_tmp);
        }

        // Tangential ground-wall boundary-layer shear coupling along the single fluid row
        // immediately above the solid ground slab (`solid_kind == 4`). Stationary floor
        // (`ground_u == 0`) develops a physical no-slip boundary layer; rolling road
        // (`ground_u == U_inf`) maintains tangential momentum without artificial ground drag.
        if self.solid_ground_y < 1.0 {
            let g0 = ((self.solid_ground_y * ny as f32 - 0.5).ceil().max(0.0) as usize).min(ny);
            if g0 >= 2 && g0 < ny {
                let y = g0 - 1;
                let row = y * nx;
                let ground_shear = (2.6 * dt).clamp(0.0, 0.30);
                for x in 1..nx - 1 {
                    let i = row + x;
                    if self.solid[i] == 0 && self.indoor[i] == 0 && self.solid_kind[i + nx] == 4 {
                        self.u[i] =
                            (self.u[i] + (ground_u - self.u[i]) * ground_shear).clamp(-MAX_VEL, MAX_VEL);
                    }
                }
            }
        }
    }

    fn advect_scalars(&mut self, dt: f32) {
        let nx = self.nx;
        let ny = self.ny;
        let inv_dx = dt / self.cell_meters();

        // Forward semi-Lagrangian pass for temp & hum_w
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    self.temp_hat[i] = self.temp[i];
                    self.hum_w_hat[i] = self.hum_w[i];
                    continue;
                }
                let du = self.u[i] * inv_dx;
                let dv = self.v[i] * inv_dx;
                let raw_bx = x as f32 - du;
                let raw_by = y as f32 - dv;
                let (bx, by) = if du.abs().max(dv.abs()) <= 0.75
                    || du.abs() + dv.abs() + 1.0 < self.wall_dist[i] as f32
                {
                    (raw_bx, raw_by)
                } else {
                    Self::clamp_trace_solid(&self.solid, nx, ny, x, y, raw_bx, raw_by)
                };
                let (th, _, _) =
                    Self::sample_bilinear(&self.temp, &self.solid, nx, ny, bx, by, self.temp[i]);
                let (wh, _, _) =
                    Self::sample_bilinear(&self.hum_w, &self.solid, nx, ny, bx, by, self.hum_w[i]);
                self.temp_hat[i] = th;
                self.hum_w_hat[i] = wh;
            }
        }

        // MacCormack TVD correction for temp & hum_w + semi-Lagrangian with gentle decay for smoke
        let smoke_decay = (1.0 - 0.34 * dt).clamp(0.85, 1.0);
        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                if self.solid[i] == 1 {
                    self.temp_tmp[i] = self.temp[i];
                    self.hum_w_tmp[i] = self.hum_w[i];
                    self.smoke_tmp[i] = 0.0;
                    continue;
                }
                let du = self.u[i] * inv_dx;
                let dv = self.v[i] * inv_dx;
                let raw_bx = x as f32 - du;
                let raw_by = y as f32 - dv;
                let raw_fx = x as f32 + du;
                let raw_fy = y as f32 + dv;
                let (bx, by, fx, fy) = if du.abs().max(dv.abs()) <= 0.75
                    || du.abs() + dv.abs() + 1.0 < self.wall_dist[i] as f32
                {
                    (raw_bx, raw_by, raw_fx, raw_fy)
                } else {
                    let (b0, b1) =
                        Self::clamp_trace_solid(&self.solid, nx, ny, x, y, raw_bx, raw_by);
                    let (f0, f1) =
                        Self::clamp_trace_solid(&self.solid, nx, ny, x, y, raw_fx, raw_fy);
                    (b0, b1, f0, f1)
                };

                let (t_sl, t_min, t_max) =
                    Self::sample_bilinear(&self.temp, &self.solid, nx, ny, bx, by, self.temp[i]);
                let (t_back, _, _) = Self::sample_bilinear(
                    &self.temp_hat,
                    &self.solid,
                    nx,
                    ny,
                    fx,
                    fy,
                    self.temp[i],
                );
                self.temp_tmp[i] =
                    (t_sl + 0.5 * (self.temp[i] - t_back)).clamp(t_min, t_max).clamp(-25.0, MAX_TEMP);

                let (w_sl, w_min, w_max) =
                    Self::sample_bilinear(&self.hum_w, &self.solid, nx, ny, bx, by, self.hum_w[i]);
                let (w_back, _, _) = Self::sample_bilinear(
                    &self.hum_w_hat,
                    &self.solid,
                    nx,
                    ny,
                    fx,
                    fy,
                    self.hum_w[i],
                );
                self.hum_w_tmp[i] =
                    (w_sl + 0.5 * (self.hum_w[i] - w_back)).clamp(w_min, w_max).max(0.0);

                let (s_sl, _, _) =
                    Self::sample_bilinear(&self.smoke, &self.solid, nx, ny, bx, by, 0.0);
                self.smoke_tmp[i] = (s_sl * smoke_decay).clamp(0.0, 1.0);
            }
        }

        std::mem::swap(&mut self.temp, &mut self.temp_tmp);
        std::mem::swap(&mut self.hum_w, &mut self.hum_w_tmp);
        std::mem::swap(&mut self.smoke, &mut self.smoke_tmp);

        // Keep 1-cell outer border synced with adjacent outdoor air (prevents border tinting)
        for x in 1..nx - 1 {
            let top = x;
            let bot = (ny - 1) * nx + x;
            self.temp[top] = self.temp[top + nx];
            self.hum_w[top] = self.hum_w[top + nx];
            self.smoke[top] = self.smoke[top + nx];
            self.temp[bot] = self.temp[bot - nx];
            self.hum_w[bot] = self.hum_w[bot - nx];
            self.smoke[bot] = self.smoke[bot - nx];
        }
        for y in 0..ny {
            let left = y * nx;
            let right = left + nx - 1;
            self.temp[left] = self.temp[left + 1];
            self.hum_w[left] = self.hum_w[left + 1];
            self.smoke[left] = self.smoke[left + 1];
            self.temp[right] = self.temp[right - 1];
            self.hum_w[right] = self.hum_w[right - 1];
            self.smoke[right] = self.smoke[right - 1];
        }
    }

    /// Conductive & turbulent thermal/humidity diffusion (walls insulate according to `env.insulation`).
    fn diffuse_thermal_and_humidity(&mut self, dt: f32) {
        let nx = self.nx;
        let ny = self.ny;
        let t_scale = self.env.thermal_speed.clamp(0.2, 5.0);
        let k_air = (self.env.thermal_diff * dt * t_scale * 10.0).clamp(0.0, 0.2);
        let k_hum = (k_air * 0.82).clamp(0.0, 0.18);
        // Wall thermal leakage scales inversely with insulation
        let k_wall = (k_air * (0.28 * (1.0 - self.env.insulation.clamp(0.0, 0.98)))).clamp(0.0, 0.05);

        self.temp_tmp.copy_from_slice(&self.temp);
        self.hum_w_tmp.copy_from_slice(&self.hum_w);

        for y in 1..ny - 1 {
            let row = y * nx;
            for x in 1..nx - 1 {
                let i = row + x;
                let tc = self.temp[i];
                let wc = self.hum_w[i];

                if self.solid[i] == 1 {
                    // Walls slowly conduct heat between inside and outside
                    let avg_t =
                        0.25 * (self.temp[i - 1] + self.temp[i + 1] + self.temp[i - nx] + self.temp[i + nx]);
                    self.temp_tmp[i] = tc + (avg_t - tc) * (k_wall * 2.5);
                    continue;
                }

                let mut sum_t = 0.0f32;
                let mut sum_w = 0.0f32;
                let mut w_t_tot = 0.0f32;
                let mut w_h_tot = 0.0f32;

                for n in [i - 1, i + 1, i - nx, i + nx] {
                    if self.solid[n] == 0 {
                        sum_t += self.temp[n] - tc;
                        w_t_tot += k_air;
                        sum_w += self.hum_w[n] - wc;
                        w_h_tot += k_hum;
                    } else if k_wall > 1e-5 && self.indoor[i] == 1 {
                        // Weak conductive heat exchange between walls/glass and indoor air
                        // (skip bleeding indoor heat back out into exterior atmosphere/skirt wake)
                        let kw = if self.solid_kind[n] == 2 {
                            k_wall * 3.5
                        } else {
                            k_wall
                        };
                        sum_t += (self.temp[n] - tc) * (kw / k_air.max(1e-5));
                        w_t_tot += kw;
                    }
                }
                let scale_t = if w_t_tot > 0.0 {
                    k_air.min(0.2)
                } else {
                    0.0
                };
                let scale_w = if w_h_tot > 0.0 {
                    k_hum.min(0.18)
                } else {
                    0.0
                };
                self.temp_tmp[i] = (tc + sum_t * scale_t).clamp(-25.0, MAX_TEMP);
                self.hum_w_tmp[i] = (wc + sum_w * scale_w).max(0.0);
            }
        }

        std::mem::swap(&mut self.temp, &mut self.temp_tmp);
        std::mem::swap(&mut self.hum_w, &mut self.hum_w_tmp);
    }

    /// Physical dew condensation: when absolute humidity exceeds saturation at local T,
    /// excess water vapor condenses out gradually (keeping RH realistically <= 100%).
    fn apply_condensation(&mut self, dt: f32) {
        let rate = (3.5 * dt).min(0.5);
        let mut last_t = f32::NAN;
        let mut last_w_sat = 0.0f32;
        for i in 0..self.nx * self.ny {
            if self.solid[i] == 1 {
                continue;
            }
            let t = self.temp[i];
            let w_sat = if t == last_t {
                last_w_sat
            } else {
                last_t = t;
                last_w_sat = saturation_humidity_ratio(t);
                last_w_sat
            };
            if self.hum_w[i] > w_sat {
                let excess = self.hum_w[i] - w_sat;
                self.hum_w[i] -= excess * rate;
                // Subtle visible condensation mist
                self.smoke[i] = (self.smoke[i] + (excess * 0.04).min(0.25) * dt).min(0.85);
            }
        }
    }

    /// Update smoothed pressure, physical wall-boundary moisture/frost accumulator,
    /// and strictly indoor-gated stagnant dead-air residence metric.
    fn update_surface_and_flow_metrics(&mut self, dt: f32) {
        let n = self.nx * self.ny;
        let p_alpha = (12.0 * dt).clamp(0.12, 0.35);
        for i in 0..n {
            if self.solid[i] == 1 {
                self.p_smooth[i] = 0.0;
                self.wetness[i] = 0.0;
                self.stagnation[i] = 0.0;
                continue;
            }
            self.p_smooth[i] += (self.p[i] - self.p_smooth[i]) * p_alpha;

            // Surface wetness / frost accumulates along cold wall/glass boundaries (wall_dist 1..2)
            // and evaporates visibly when warm dry airflow sweeps across it.
            let wd = self.wall_dist[i];
            let is_in = self.indoor[i] == 1;
            if wd == 1 || wd == 2 {
                let t = self.temp[i];
                let rh = rh_from_humidity_ratio(t, self.hum_w[i]);
                let dew_r = if rh >= 65.0 { condensation_risk(t, rh) } else { 0.0 };
                let wall_weight = if wd == 1 { 1.0 } else { 0.65 };
                if dew_r > 0.30 {
                    let grow = (dew_r - 0.26) * 0.42 * wall_weight * dt;
                    self.wetness[i] = (self.wetness[i] + grow).min(1.0);
                } else {
                    let speed = (self.u[i] * self.u[i] + self.v[i] * self.v[i]).sqrt();
                    let dry = (0.14 + 0.48 * speed.min(3.0)) * (1.0 - dew_r) * dt;
                    self.wetness[i] = (self.wetness[i] - dry).max(0.0);
                }
            } else if self.wetness[i] > 0.0 {
                self.wetness[i] = (self.wetness[i] - 0.6 * dt).max(0.0);
            }

            // Stagnation is strictly indoor-gated so calm exterior skies stay 100% spotless.
            if is_in {
                let speed = (self.u[i] * self.u[i] + self.v[i] * self.v[i]).sqrt();
                if speed < 0.16 {
                    let calm = 1.0 - (speed / 0.16);
                    self.stagnation[i] = (self.stagnation[i] + calm * 0.28 * dt).min(1.0);
                } else {
                    let flush = (0.38 + speed * 0.95) * dt;
                    self.stagnation[i] = (self.stagnation[i] - flush).max(0.0);
                }
            } else {
                self.stagnation[i] = 0.0;
            }
        }
    }

    /// Integrate surface pressure forces around all obstacle walls (`solid_kind` in `1..=3`)
    /// across the full simulation domain.
    pub fn compute_aero_forces(&self) -> AeroForces {
        self.compute_aero_forces_in_rect(0.0, 0.0, 1.0, 1.0)
    }

    /// Integrate surface pressure forces around obstacle walls (`solid_kind` in `1..=3`) inside
    /// normalized rectangle `[u0..u1] x [v0..v1]`, excluding ground/ceiling slabs and outer 1-cell border.
    pub fn compute_aero_forces_in_rect(&self, u0: f32, v0: f32, u1: f32, v1: f32) -> AeroForces {
        let u_inf = self.env.wind_speed;
        let nx = self.nx;
        let ny = self.ny;
        if !u_inf.is_finite() || u_inf < 0.05 || nx < 4 || ny < 4 {
            return AeroForces::default();
        }

        let u_lo = u0.min(u1).clamp(0.0, 1.0);
        let u_hi = u0.max(u1).clamp(0.0, 1.0);
        let v_lo = v0.min(v1).clamp(0.0, 1.0);
        let v_hi = v0.max(v1).clamp(0.0, 1.0);
        let x_min = ((u_lo * nx as f32).floor() as usize).clamp(1, nx - 2);
        let x_max = ((u_hi * nx as f32).ceil() as usize).clamp(x_min, nx - 2);
        let y_min = ((v_lo * ny as f32).floor() as usize).clamp(1, ny - 2);
        let y_max = ((v_hi * ny as f32).ceil() as usize).clamp(y_min, ny - 2);

        let ex = self.env.wind_angle.cos();
        let ey = self.env.wind_angle.sin();

        // Sample upstream freestream static pressure `p_inf` along upwind edge of the rect
        let mut p_inf_sum = 0.0f64;
        let mut p_inf_cnt = 0u32;
        if ex.abs() >= ey.abs() {
            let (sx0, sx1) = if ex >= 0.0 {
                let s0 = x_min.max(2);
                (s0, (s0 + 6).min(x_max))
            } else {
                let s1 = x_max.min(nx - 3);
                (s1.saturating_sub(6).max(x_min), s1)
            };
            for y in y_min..=y_max {
                let row = y * nx;
                for x in sx0..=sx1 {
                    let i = row + x;
                    if self.solid[i] == 0 && self.indoor[i] == 0 {
                        p_inf_sum += self.p_smooth[i] as f64;
                        p_inf_cnt += 1;
                    }
                }
            }
        } else {
            let (sy0, sy1) = if ey >= 0.0 {
                let s0 = y_min.max(2);
                (s0, (s0 + 6).min(y_max))
            } else {
                let s1 = y_max.min(ny - 3);
                (s1.saturating_sub(6).max(y_min), s1)
            };
            for y in sy0..=sy1 {
                let row = y * nx;
                for x in x_min..=x_max {
                    let i = row + x;
                    if self.solid[i] == 0 && self.indoor[i] == 0 {
                        p_inf_sum += self.p_smooth[i] as f64;
                        p_inf_cnt += 1;
                    }
                }
            }
        }
        if p_inf_cnt == 0 {
            for y in y_min..=y_max {
                let row = y * nx;
                for x in x_min..=x_max {
                    let i = row + x;
                    if self.solid[i] == 0 {
                        p_inf_sum += self.p_smooth[i] as f64;
                        p_inf_cnt += 1;
                    }
                }
            }
        }
        let p_inf = if p_inf_cnt > 0 {
            (p_inf_sum / p_inf_cnt as f64) as f32
        } else {
            0.0
        };

        let dx = self.cell_meters();
        let p_scale = RHO_AIR * (dx / self.last_sub_dt.max(1e-5));
        let mut force_x_front = 0.0f64;
        let mut force_x_rear = 0.0f64;
        let mut force_y = 0.0f64;
        let mut surface_faces = 0usize;
        let mut obstacle_cells = 0usize;
        let mut min_along = f32::INFINITY;
        let mut max_along = f32::NEG_INFINITY;
        let mut min_perp = f32::INFINITY;
        let mut max_perp = f32::NEG_INFINITY;

        for y in y_min..=y_max {
            let row = y * nx;
            for x in x_min..=x_max {
                let i = row + x;
                let kind = self.solid_kind[i];
                if kind == 0 || kind > 3 {
                    continue;
                }
                obstacle_cells += 1;
                let xf = x as f32;
                let yf = y as f32;
                let along = xf * ex + yf * ey;
                let perp = -xf * ey + yf * ex;
                if along < min_along {
                    min_along = along;
                }
                if along > max_along {
                    max_along = along;
                }
                if perp < min_perp {
                    min_perp = perp;
                }
                if perp > max_perp {
                    max_perp = perp;
                }

                // Integrate exposed exterior solid-to-fluid faces with outward normal `n = (nx_f, ny_f)`
                let neighbors: [(usize, f32, f32); 4] = [
                    (i - 1, -1.0, 0.0),
                    (i + 1, 1.0, 0.0),
                    (i - nx, 0.0, -1.0),
                    (i + nx, 0.0, 1.0),
                ];
                for (ni, n_x, n_y) in neighbors {
                    if self.solid[ni] == 0 && self.indoor[ni] == 0 {
                        let p_pa = (self.p_smooth[ni] - p_inf) * p_scale;
                        let n_dot_w = n_x * ex + n_y * ey;
                        let df_drag = (-p_pa * n_dot_w * dx) as f64;
                        if n_dot_w < -1e-6 {
                            force_x_front += df_drag;
                        } else if n_dot_w > 1e-6 {
                            force_x_rear += df_drag;
                        }
                        // Grid +y is down; aerodynamic +lift is upward (-y_grid), so dF_lift = +p_pa * n_y * dx.
                        force_y += (p_pa * n_y * dx) as f64;
                        surface_faces += 1;
                    }
                }
            }
        }

        if obstacle_cells == 0 || surface_faces == 0 {
            return AeroForces::default();
        }

        let frontal_cells_f = (max_perp - min_perp + 1.0).max(1.0);
        let chord_cells_f = (max_along - min_along + 1.0).max(1.0);
        let ref_height_cells = frontal_cells_f.round().max(1.0) as usize;
        let ref_frontal_m = frontal_cells_f * dx;
        let ref_chord_m = chord_cells_f * dx;
        let q_inf = 0.5 * RHO_AIR * u_inf * u_inf;

        let fx_f = force_x_front as f32;
        let fx_r = force_x_rear as f32;
        let fx = fx_f + fx_r;
        let fy = force_y as f32;
        let inv_qf = 1.0 / (q_inf * ref_frontal_m).max(1e-6);
        let inv_qc = 1.0 / (q_inf * ref_chord_m).max(1e-6);

        let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
        let cd_front = clean(fx_f * inv_qf);
        let cd_rear = clean(fx_r * inv_qf);

        AeroForces {
            force_x: clean(fx),
            force_x_front: clean(fx_f),
            force_x_rear: clean(fx_r),
            force_y: clean(fy),
            cd: clean(cd_front + cd_rear),
            cd_front,
            cd_rear,
            cl: clean(fy * inv_qf),
            cl_chord: clean(fy * inv_qc),
            p_ref_pa: clean(p_inf * p_scale),
            ref_frontal_m,
            ref_chord_m,
            ref_height_cells,
            surface_faces,
        }
    }

    /// Pack zero-copy GPU RGBA32F buffers and compute indoor + aerodynamic telemetry stats.
    pub fn pack_gpu_fields(&mut self) {
        let n = self.nx * self.ny;
        let mut sum_t = 0.0f64;
        let mut min_t = f32::INFINITY;
        let mut max_t = f32::NEG_INFINITY;
        let mut sum_rh = 0.0f64;
        let mut max_rh = 0.0f32;
        let mut sum_speed = 0.0f64;
        let mut max_speed = 0.0f32;
        let mut sum_comfort = 0.0f64;
        let mut sum_dew = 0.0f64;
        let mut cond_cells = 0u32;
        let mut indoor_count = 0u32;
        let mut wall_adj_indoor = 0u32;
        let mut mold_cells = 0u32;
        let mut stagnant_cells = 0u32;
        let mut sum_smoke = 0.0f64;
        let mut wake_drag_sum = 0.0f64;
        let mut wake_drag_cnt = 0u32;
        let mut global_max_speed = 0.0f32;

        let nx = self.nx;
        let ny = self.ny;

        // Compute mean fluid pressure so p_norm is centered cleanly at 0 (strictly monotonic scale)
        let mut p_sum = 0.0f64;
        let mut p_cnt = 0u32;
        for i in 0..n {
            if self.solid[i] == 0 {
                p_sum += self.p_smooth[i] as f64;
                p_cnt += 1;
            }
        }
        let p_mean = if p_cnt > 0 {
            (p_sum / p_cnt as f64) as f32
        } else {
            0.0
        };
        let p_scale = (0.30 + 0.09 * self.env.wind_speed).max(0.30);
        let curl_scale = (0.90 + 0.22 * self.env.wind_speed).max(0.90);

        let mut last_t_rh = f32::NAN;
        let mut last_w_rh = f32::NAN;
        let mut last_rh = 50.0f32;

        for i in 0..n {
            let x = i % nx;
            let y = i / nx;
            let u = self.u[i];
            let v = self.v[i];
            let mut t = self.temp[i];
            let w_cur = self.hum_w[i];
            let mut rh = if t == last_t_rh && w_cur == last_w_rh {
                last_rh
            } else {
                last_t_rh = t;
                last_w_rh = w_cur;
                last_rh = rh_from_humidity_ratio(t, w_cur);
                last_rh
            };
            let mut p_val = self.p_smooth[i] - p_mean;
            let mut wet = self.wetness[i];
            // For solid cells, pack the average temp/RH/pressure of adjacent fluid cells (preferring exterior
            // air on outer hull faces) so 16-tap Catmull-Rom bicubic interpolation never bleeds stair-stepped
            // halos along diagonal walls, and copy peak adjacent wall wetness onto the glass/wall edge!
            if self.solid[i] == 1 {
                let mut ext_t = 0.0f32;
                let mut ext_rh = 0.0f32;
                let mut ext_p = 0.0f32;
                let mut ext_cnt = 0.0f32;
                let mut all_t = 0.0f32;
                let mut all_rh = 0.0f32;
                let mut all_p = 0.0f32;
                let mut all_cnt = 0.0f32;
                let mut max_wet = 0.0f32;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let nx_i = x as isize + dx;
                    let ny_i = y as isize + dy;
                    if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                        let ni = (ny_i as usize) * nx + (nx_i as usize);
                        if self.solid[ni] == 0 {
                            let nt = self.temp[ni];
                            let nrh = rh_from_humidity_ratio(nt, self.hum_w[ni]);
                            let np = self.p_smooth[ni] - p_mean;
                            all_t += nt;
                            all_rh += nrh;
                            all_p += np;
                            all_cnt += 1.0;
                            if self.wetness[ni] > max_wet {
                                max_wet = self.wetness[ni];
                            }
                            if self.indoor[ni] == 0 {
                                ext_t += nt;
                                ext_rh += nrh;
                                ext_p += np;
                                ext_cnt += 1.0;
                            }
                        }
                    }
                }
                if ext_cnt > 0.0 {
                    t = ext_t / ext_cnt;
                    rh = ext_rh / ext_cnt;
                    p_val = ext_p / ext_cnt;
                } else if all_cnt > 0.0 {
                    t = all_t / all_cnt;
                    rh = all_rh / all_cnt;
                    p_val = all_p / all_cnt;
                }
                wet = max_wet * 0.90;
            }
            let speed = (u * u + v * v).sqrt();
            if self.solid[i] == 0 && speed > global_max_speed {
                global_max_speed = speed;
            }
            let dew_r = if self.solid[i] == 0 && rh >= 65.0 {
                condensation_risk(t, rh)
            } else {
                0.0
            };

            let o = i * 4;
            self.gpu_field_a[o] = u;
            self.gpu_field_a[o + 1] = v;
            self.gpu_field_a[o + 2] = t;
            self.gpu_field_a[o + 3] = rh * 0.01;

            let solid_vis = match self.solid_kind[i] {
                1 | 4 | 5 => self.solid_cov[i].max(0.55),
                2 | 3 => 0.42, // seals particles cleanly while vector overlay draws crisp glass/door
                _ => self.solid_cov[i],
            };
            let fh_norm = if self.floor_heat[i] > 18.0 {
                ((self.floor_heat[i] - 18.0) / 22.0).clamp(0.0, 1.0)
            } else {
                0.0
            };

            self.gpu_field_b[o] = solid_vis;
            self.gpu_field_b[o + 1] = fh_norm;
            self.gpu_field_b[o + 2] = dew_r;
            self.gpu_field_b[o + 3] = self.smoke[i];

            let p_norm = (p_val / p_scale).tanh().clamp(-1.0, 1.0);
            // Wall-damped Q-criterion swirl so straight laminar walls never get false glowing outlines
            let mut curl_norm = 0.0f32;
            let wd = self.wall_dist[i];
            if self.solid[i] == 0 && wd >= 3 && x > 1 && x + 2 < nx && y > 1 && y + 2 < ny {
                let du_dx = 0.5 * (self.u[i + 1] - self.u[i - 1]);
                let dv_dy = 0.5 * (self.v[i + nx] - self.v[i - nx]);
                let dv_dx = 0.5 * (self.v[i + 1] - self.v[i - 1]);
                let du_dy = 0.5 * (self.u[i + nx] - self.u[i - nx]);
                let omega = dv_dx - du_dy;
                let s_xy = 0.5 * (dv_dx + du_dy);
                let strain2 = du_dx * du_dx + dv_dy * dv_dy + 2.0 * s_xy * s_xy;
                let rot2 = 0.5 * omega * omega;
                let swirl_ratio = (rot2 / (rot2 + strain2 + 0.04)).clamp(0.0, 1.0);
                let wall_fade = if wd == 3 { 0.55 } else { 1.0 };
                curl_norm = ((omega / curl_scale).tanh() * swirl_ratio * wall_fade).clamp(-1.0, 1.0);
            }

            self.gpu_field_c[o] = p_norm;
            self.gpu_field_c[o + 1] = curl_norm;
            self.gpu_field_c[o + 2] = wet.clamp(0.0, 1.0);
            self.gpu_field_c[o + 3] = self.stagnation[i].clamp(0.0, 1.0);

            if self.solid[i] == 0 && (wd == 1 || wd == 2) {
                wake_drag_sum += p_norm.abs() as f64;
                wake_drag_cnt += 1;
            }

            if self.solid[i] == 0 && self.indoor[i] == 1 {
                indoor_count += 1;
                sum_t += t as f64;
                if t < min_t {
                    min_t = t;
                }
                if t > max_t {
                    max_t = t;
                }
                sum_rh += rh as f64;
                if rh > max_rh {
                    max_rh = rh;
                }
                sum_speed += speed as f64;
                if speed > max_speed {
                    max_speed = speed;
                }
                sum_comfort += comfort_score(t, rh, speed) as f64;
                sum_dew += dew_point_c(t, rh) as f64;
                sum_smoke += self.smoke[i] as f64;
                if dew_r > 0.45 {
                    cond_cells += 1;
                }
                if wd == 1 || wd == 2 {
                    wall_adj_indoor += 1;
                    if self.wetness[i] > 0.30 || dew_r > 0.55 {
                        mold_cells += 1;
                    }
                }
                if self.stagnation[i] > 0.45 {
                    stagnant_cells += 1;
                }
            }
        }

        // Fallback to all fluid cells if there is no enclosed room yet (e.g., blank open canvas)
        if indoor_count == 0 {
            for i in 0..n {
                if self.solid[i] == 0 {
                    let t = self.temp[i];
                    let rh = rh_from_humidity_ratio(t, self.hum_w[i]);
                    let speed = (self.u[i] * self.u[i] + self.v[i] * self.v[i]).sqrt();
                    indoor_count += 1;
                    sum_t += t as f64;
                    min_t = min_t.min(t);
                    max_t = max_t.max(t);
                    sum_rh += rh as f64;
                    max_rh = max_rh.max(rh);
                    sum_speed += speed as f64;
                    max_speed = max_speed.max(speed);
                    sum_comfort += comfort_score(t, rh, speed) as f64;
                    sum_dew += dew_point_c(t, rh) as f64;
                    sum_smoke += self.smoke[i] as f64;
                    if condensation_risk(t, rh) > 0.45 {
                        cond_cells += 1;
                    }
                }
            }
        }

        let inv = if indoor_count > 0 {
            1.0 / indoor_count as f64
        } else {
            0.0
        };
        let mold_pct = if wall_adj_indoor > 0 {
            ((mold_cells as f64 / wall_adj_indoor as f64) * 100.0) as f32
        } else {
            0.0
        };
        let stag_pct = ((stagnant_cells as f64 * inv) * 100.0) as f32;
        let smoke_avg = (sum_smoke * inv) as f32;
        let wake_drag = if wake_drag_cnt > 0 {
            ((wake_drag_sum / wake_drag_cnt as f64) * 100.0) as f32
        } else {
            0.0
        };
        self.global_max_speed = global_max_speed;
        let aero = self.compute_aero_forces();
        let moving_ground_speed = self.effective_ground_speed();
        self.stats_buf = [
            (sum_t * inv) as f32,
            if min_t.is_finite() { min_t } else { 20.0 },
            if max_t.is_finite() { max_t } else { 20.0 },
            (sum_rh * inv) as f32,
            max_rh,
            (sum_speed * inv) as f32,
            max_speed,
            ((sum_comfort * inv) * 100.0) as f32,
            ((cond_cells as f64 * inv) * 100.0) as f32,
            self.sim_time,
            indoor_count as f32,
            (sum_dew * inv) as f32,
            mold_pct,
            stag_pct,
            smoke_avg,
            wake_drag,
            aero.cd,
            aero.cd_front,
            aero.cd_rear,
            aero.cl,
            aero.force_x,
            aero.force_y,
            self.cached_min_air_gap_cells as f32,
            moving_ground_speed,
        ];
    }

    /// Sample exact physical quantities at normalized [0..1] coordinate `(nx_pos, ny_pos)`.
    /// Returns `[u, v, speed, temp_c, rh_pct, dew_point_c, comfort_0_100, is_indoor, is_solid, dew_risk]`.
    pub fn sample_point(&self, nx_pos: f32, ny_pos: f32) -> [f32; 10] {
        let gx = (nx_pos * self.nx as f32).clamp(0.0, (self.nx - 1) as f32);
        let gy = (ny_pos * self.ny as f32).clamp(0.0, (self.ny - 1) as f32);
        let ix = gx.round() as usize;
        let iy = gy.round() as usize;
        let idx = iy * self.nx + ix;

        let u = self.u[idx];
        let v = self.v[idx];
        let speed = (u * u + v * v).sqrt();
        let t = self.temp[idx];
        let rh = rh_from_humidity_ratio(t, self.hum_w[idx]);
        let dew = dew_point_c(t, rh);
        let comf = comfort_score(t, rh, speed) * 100.0;
        let risk = condensation_risk(t, rh);

        [
            u,
            v,
            speed,
            t,
            rh,
            dew,
            comf,
            self.indoor[idx] as f32,
            self.solid[idx] as f32,
            risk,
        ]
    }
}
