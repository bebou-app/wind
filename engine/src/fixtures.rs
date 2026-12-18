//! HVAC & architectural fixtures: Windows, Doors, AC units, Heaters,
//! Radiant Floor/Wall Heating zones, Steam/Humidifiers, and Exhaust Fans.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FixtureKind {
    Window = 0,
    Door = 1,
    Ac = 2,
    Heater = 3,
    FloorHeat = 4,
    Humidifier = 5,
    ExhaustFan = 6,
}

impl FixtureKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Window),
            1 => Some(Self::Door),
            2 => Some(Self::Ac),
            3 => Some(Self::Heater),
            4 => Some(Self::FloorHeat),
            5 => Some(Self::Humidifier),
            6 => Some(Self::ExhaustFan),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AcMode {
    Cool = 0,
    Heat = 1,
    Dry = 2,
    Fan = 3,
}

impl AcMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Heat,
            2 => Self::Dry,
            3 => Self::Fan,
            _ => Self::Cool,
        }
    }
}

/// Unified fixture descriptor stored in normalized grid coordinates [0..1]
/// so fixtures survive grid changes cleanly and map trivially to screen space.
#[derive(Clone, Debug)]
pub struct Fixture {
    pub id: u32,
    pub kind: FixtureKind,
    /// Center position `(x, y)` in [0..1].
    pub x: f32,
    pub y: f32,
    /// Width / length in normalized [0..1] grid units (relative to `nx`).
    pub width: f32,
    /// Height in normalized [0..1] grid units (relative to `ny`, used by FloorHeat).
    pub height: f32,
    /// Orientation angle in radians:
    /// - Window/Door: wall tangent angle
    /// - AC / Heater / Humidifier / ExhaustFan: jet discharge direction
    /// - FloorHeat: oriented box rotation (0 = axis-aligned floor, PI/2 = vertical wall flue)
    pub angle: f32,
    /// Enabled/active toggle (for AC/Heater/FloorHeat/Humidifier/ExhaustFan).
    pub enabled: bool,
    /// Opening fraction [0..1] for Window & Door (0 = closed, 0.4 = ajar/cracked, 1 = open).
    pub open_ratio: f32,
    /// Target temperature (°C) for AC / Heater / FloorHeat / Humidifier.
    pub target_temp: f32,
    /// Output strength: fan jet speed (m/s) for AC/Fan, thermal power for Heater/Floor, steam rate for Humidifier.
    pub power: f32,
    /// AC mode (Cool / Heat / Dry / Fan).
    pub ac_mode: AcMode,
    /// Auto-swing louvers for AC.
    pub auto_swing: bool,
}

impl Fixture {
    /// Segment endpoints in grid coordinates `(x0, y0, x1, y1)` for Window/Door/Heater.
    pub fn segment_grid(&self, nx: usize, ny: usize) -> (f32, f32, f32, f32) {
        let cx = self.x * nx as f32;
        let cy = self.y * ny as f32;
        let half = 0.5 * self.width * nx as f32;
        let dx = self.angle.cos() * half;
        let dy = self.angle.sin() * half;
        (cx - dx, cy - dy, cx + dx, cy + dy)
    }

    /// Rectangle bounds in grid coordinates `(x0, y0, x1, y1)` for axis-aligned FloorHeat.
    pub fn rect_grid(&self, nx: usize, ny: usize) -> (usize, usize, usize, usize) {
        let cx = self.x * nx as f32;
        let cy = self.y * ny as f32;
        let hw = 0.5 * self.width * nx as f32;
        let hh = 0.5 * self.height * ny as f32;
        let x0 = ((cx - hw).floor().max(1.0) as usize).min(nx - 2);
        let y0 = ((cy - hh).floor().max(1.0) as usize).min(ny - 2);
        let x1 = ((cx + hw).ceil().max(1.0) as usize).min(nx - 2);
        let y1 = ((cy + hh).ceil().max(1.0) as usize).min(ny - 2);
        (x0, y0, x1, y1)
    }

    /// Axis-aligned bounding box in grid coordinates covering the (possibly rotated) FloorHeat OBB.
    pub fn obb_bounds_grid(&self, nx: usize, ny: usize) -> (usize, usize, usize, usize) {
        if self.angle.abs() < 1e-4 {
            return self.rect_grid(nx, ny);
        }
        let cx = self.x * nx as f32;
        let cy = self.y * ny as f32;
        let hw = 0.5 * self.width * nx as f32;
        let hh = 0.5 * self.height * ny as f32;
        let c = self.angle.cos().abs();
        let s = self.angle.sin().abs();
        let ex = hw * c + hh * s;
        let ey = hw * s + hh * c;
        let x0 = ((cx - ex).floor().max(1.0) as usize).min(nx - 2);
        let y0 = ((cy - ey).floor().max(1.0) as usize).min(ny - 2);
        let x1 = ((cx + ex).ceil().max(1.0) as usize).min(nx - 2);
        let y1 = ((cy + ey).ceil().max(1.0) as usize).min(ny - 2);
        (x0, y0, x1, y1)
    }

    /// True if grid cell `(x, y)` lies inside the (possibly rotated) FloorHeat oriented box.
    #[inline]
    pub fn contains_grid_cell(&self, x: usize, y: usize, nx: usize, ny: usize) -> bool {
        if self.angle.abs() < 1e-4 {
            return true;
        }
        let cx = self.x * nx as f32;
        let cy = self.y * ny as f32;
        let hw = 0.5 * self.width * nx as f32;
        let hh = 0.5 * self.height * ny as f32;
        let dx = (x as f32 + 0.5) - cx;
        let dy = (y as f32 + 0.5) - cy;
        let c = self.angle.cos();
        let s = self.angle.sin();
        let lx = dx * c + dy * s;
        let ly = -dx * s + dy * c;
        lx.abs() <= hw && ly.abs() <= hh
    }
}
