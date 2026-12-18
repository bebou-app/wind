//! Psychrometric thermodynamics: Magnus-Tetens saturation vapor pressure,
//! absolute humidity ratio (g/kg), relative humidity (%), dew point (°C),
//! condensation excess, and thermal comfort scoring.

const ATM_PRESSURE_HPA: f32 = 1013.25;

/// Saturation vapor pressure in hPa using Magnus-Tetens approximation.
#[inline]
pub fn saturation_vapor_pressure_hpa(temp_c: f32) -> f32 {
    let t = temp_c.clamp(-40.0, 80.0);
    6.1094 * ((17.625 * t) / (t + 243.04)).exp()
}

/// Saturation humidity ratio in g water / kg dry air at standard sea-level pressure.
#[inline]
pub fn saturation_humidity_ratio(temp_c: f32) -> f32 {
    let es = saturation_vapor_pressure_hpa(temp_c).min(ATM_PRESSURE_HPA * 0.85);
    621.98 * es / (ATM_PRESSURE_HPA - es)
}

/// Convert temperature (°C) and relative humidity (0..100 %) to absolute humidity ratio (g/kg).
#[inline]
pub fn humidity_ratio_from_rh(temp_c: f32, rh_pct: f32) -> f32 {
    let rh = (rh_pct * 0.01).clamp(0.0, 1.0);
    let e = rh * saturation_vapor_pressure_hpa(temp_c);
    let e_clamped = e.min(ATM_PRESSURE_HPA * 0.85);
    621.98 * e_clamped / (ATM_PRESSURE_HPA - e_clamped)
}

/// Convert temperature (°C) and absolute humidity ratio (g/kg) to relative humidity (0..100 %).
#[inline]
pub fn rh_from_humidity_ratio(temp_c: f32, w_g_kg: f32) -> f32 {
    let w = w_g_kg.max(0.0);
    let es = saturation_vapor_pressure_hpa(temp_c);
    if es <= 1e-5 {
        return 0.0;
    }
    let e = (w * ATM_PRESSURE_HPA) / (621.98 + w);
    ((e / es) * 100.0).clamp(0.0, 100.0)
}

/// Dew point temperature (°C) from air temperature (°C) and relative humidity (%).
#[inline]
pub fn dew_point_c(temp_c: f32, rh_pct: f32) -> f32 {
    let t = temp_c.clamp(-40.0, 80.0);
    let rh = rh_pct.clamp(1.0, 100.0) * 0.01;
    let gamma = rh.ln() + (17.625 * t) / (t + 243.04);
    (243.04 * gamma) / (17.625 - gamma)
}

/// Condensation & mold risk in [0, 1].
/// Rises smoothly when RH > 72% or air approaches dew point (T - T_dew < 3°C).
#[inline]
pub fn condensation_risk(temp_c: f32, rh_pct: f32) -> f32 {
    let dew = dew_point_c(temp_c, rh_pct);
    let margin = temp_c - dew;
    let rh_factor = ((rh_pct - 72.0) / 26.0).clamp(0.0, 1.0);
    let dew_factor = ((3.5 - margin) / 3.5).clamp(0.0, 1.0);
    (rh_factor * 0.65 + dew_factor * 0.35).clamp(0.0, 1.0)
}

/// Signed thermal comfort index in [-1.0, +1.0]:
///   -1.0 = too cold, 0.0 = ideal comfort (~21.5°C, 45-55% RH, gentle air), +1.0 = too hot/muggy.
/// Includes convective wind-chill cooling effect for moving air.
#[inline]
pub fn thermal_comfort_signed(temp_c: f32, rh_pct: f32, speed_m_s: f32) -> f32 {
    // Moving air provides convective cooling (~2.4°C perceived cooling at 1.5 m/s)
    let draft_cool = 2.2 * (speed_m_s.clamp(0.0, 4.0) / (0.65 + speed_m_s.clamp(0.0, 4.0)));
    // High humidity increases perceived warmth above 20°C
    let humid_heat = if temp_c > 20.0 {
        ((rh_pct - 50.0).max(0.0) * 0.035) * ((temp_c - 20.0) / 10.0).min(1.5)
    } else {
        0.0
    };
    let effective_t = temp_c - draft_cool + humid_heat;
    ((effective_t - 21.5) / 8.5).clamp(-1.0, 1.0)
}

/// Comfort quality score in [0, 1] where 1.0 is ideal (19.5..24°C effective, 35..65% RH, draft < 1.2 m/s).
#[inline]
pub fn comfort_score(temp_c: f32, rh_pct: f32, speed_m_s: f32) -> f32 {
    let t_signed = thermal_comfort_signed(temp_c, rh_pct, speed_m_s).abs();
    let t_score = (1.0 - (t_signed / 0.55).powf(1.4)).clamp(0.0, 1.0);
    let rh_dist = if rh_pct < 35.0 {
        (35.0 - rh_pct) / 25.0
    } else if rh_pct > 62.0 {
        (rh_pct - 62.0) / 28.0
    } else {
        0.0
    };
    let rh_score = (1.0 - rh_dist).clamp(0.0, 1.0);
    let draft_pen = ((speed_m_s - 1.4).max(0.0) / 2.5).clamp(0.0, 0.5);
    (t_score * 0.72 + rh_score * 0.28 - draft_pen).clamp(0.0, 1.0)
}
