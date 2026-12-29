//! Fast floorplan image vectorizer & wall mask processor (Rust/WASM).
//! Converts an uploaded PNG/JPG/SVG floorplan into a clean binary wall grid:
//!   1. Aspect-preserving downsample with outdoor margin
//!   2. Auto-Otsu or manual luminance thresholding (supports dark-on-light & blueprints)
//!   3. Connected-component small-clutter filter (strips text labels & furniture icons)
//!   4. Morphological closing + optional thickening to seal hairline scan gaps

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub struct ImportParams {
    /// Luminance threshold in [0.05, 0.95]. If <= 0.0, Otsu auto-threshold is used.
    pub threshold: f32,
    /// Invert luminance (true for dark-background CAD / blueprints).
    pub invert: bool,
    /// Clutter removal level in [0.0, 1.0]: removes isolated components smaller than proportional size.
    pub clean_level: f32,
    /// Wall thickness dilation iterations (0, 1, or 2).
    pub thicken: u8,
    /// Outdoor margin fraction on each side (e.g. 0.07).
    pub margin: f32,
}

impl Default for ImportParams {
    fn default() -> Self {
        Self {
            threshold: 0.0, // auto Otsu
            invert: false,
            clean_level: 0.45,
            thicken: 0,
            margin: 0.07,
        }
    }
}

/// Convert RGBA image bytes into a clean `nx * ny` wall mask (0 = air, 1 = wall).
/// Returns `(mask, computed_threshold)`.
pub fn vectorize_floorplan(
    rgba: &[u8],
    img_w: usize,
    img_h: usize,
    nx: usize,
    ny: usize,
    params: ImportParams,
) -> (Vec<u8>, f32) {
    let total = nx * ny;
    let mut mask = vec![0u8; total];
    if img_w == 0 || img_h == 0 || rgba.len() < img_w * img_h * 4 {
        return (mask, 0.5);
    }

    // Reserve an outdoor margin around the plan so exterior wind circulates cleanly.
    let margin = params.margin.clamp(0.02, 0.2);
    let avail_w = (nx as f32) * (1.0 - 2.0 * margin);
    let avail_h = (ny as f32) * (1.0 - 2.0 * margin);
    let scale = (avail_w / img_w as f32).min(avail_h / img_h as f32);
    let dst_w = (img_w as f32 * scale).max(1.0);
    let dst_h = (img_h as f32 * scale).max(1.0);
    let off_x = (nx as f32 - dst_w) * 0.5;
    let off_y = (ny as f32 - dst_h) * 0.5;

    // Sample darkness/wallness score in [0, 1] using min-pool inside each grid cell
    // so thin architectural wall lines in high-res floorplans never disappear on downsample!
    let mut wall_score = vec![0.0f32; total];
    let mut active = vec![false; total];
    let mut hist = [0u32; 256];
    let mut sample_count = 0u32;

    for gy in 0..ny {
        let fy0 = (gy as f32 - off_y) / scale;
        let fy1 = ((gy + 1) as f32 - off_y) / scale;
        if fy1 <= 0.0 || fy0 >= img_h as f32 {
            continue;
        }
        let sy0 = (fy0.floor().max(0.0) as usize).min(img_h - 1);
        let sy1 = (fy1.ceil().max(1.0) as usize).min(img_h);

        for gx in 0..nx {
            let fx0 = (gx as f32 - off_x) / scale;
            let fx1 = ((gx + 1) as f32 - off_x) / scale;
            if fx1 <= 0.0 || fx0 >= img_w as f32 {
                continue;
            }
            let sx0 = (fx0.floor().max(0.0) as usize).min(img_w - 1);
            let sx1 = (fx1.ceil().max(1.0) as usize).min(img_w);

            // Stride sampling for huge images (e.g. 4000x3000) to keep wasm < 4ms
            let step_x = ((sx1 - sx0) / 4).max(1);
            let step_y = ((sy1 - sy0) / 4).max(1);

            let mut max_ink = 0.0f32;
            let mut sum_ink = 0.0f32;
            let mut cnt = 0u32;

            let mut py = sy0;
            while py < sy1 {
                let row = py * img_w;
                let mut px = sx0;
                while px < sx1 {
                    let i = (row + px) * 4;
                    let r = rgba[i] as f32 / 255.0;
                    let g = rgba[i + 1] as f32 / 255.0;
                    let b = rgba[i + 2] as f32 / 255.0;
                    let a = rgba[i + 3] as f32 / 255.0;
                    // Composite over white paper for transparent PNG/SVG plans
                    let lum = (0.299 * r + 0.587 * g + 0.114 * b) * a + (1.0 - a);
                    let ink = if params.invert { lum } else { 1.0 - lum };
                    if ink > max_ink {
                        max_ink = ink;
                    }
                    sum_ink += ink;
                    cnt += 1;
                    px += step_x;
                }
                py += step_y;
            }

            if cnt > 0 {
                // Blend 65% peak ink + 35% mean ink: preserves crisp thin walls while rejecting single-pixel noise
                let score = (0.65 * max_ink + 0.35 * (sum_ink / cnt as f32)).clamp(0.0, 1.0);
                let idx = gy * nx + gx;
                wall_score[idx] = score;
                active[idx] = true;
                let bin = ((score * 255.0).round() as usize).min(255);
                hist[bin] += 1;
                sample_count += 1;
            }
        }
    }

    let thresh = if params.threshold > 0.01 {
        params.threshold.clamp(0.05, 0.95)
    } else {
        otsu_threshold(&hist, sample_count).clamp(0.22, 0.78)
    };

    for i in 0..total {
        if active[i] && wall_score[i] >= thresh {
            mask[i] = 1;
        }
    }

    // Morphological 3x3 closing pass to bridge 1-cell hairline gaps in scanned walls
    if params.clean_level > 0.05 {
        mask = morph_close(&mask, nx, ny);
    }

    // Remove isolated small clutter (text labels, dimension ticks, small furniture icons)
    if params.clean_level > 0.01 {
        let min_cells = ((params.clean_level * params.clean_level) * 55.0).round() as usize;
        if min_cells >= 2 {
            strip_small_components(&mut mask, nx, ny, min_cells);
        }
    }

    // Optional wall thickening
    for _ in 0..params.thicken.min(2) {
        mask = dilate_4(&mask, nx, ny);
    }

    // Never leave walls on the very outermost 2-cell boundary (keeps outdoor wind boundary clean)
    for y in 0..ny {
        for x in 0..nx {
            if x < 2 || x + 2 >= nx || y < 2 || y + 2 >= ny {
                mask[y * nx + x] = 0;
            }
        }
    }

    (mask, thresh)
}

fn otsu_threshold(hist: &[u32; 256], total: u32) -> f32 {
    if total == 0 {
        return 0.45;
    }
    let total_f = total as f64;
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += (i as f64) * (c as f64);
    }
    let mut sum_b = 0.0f64;
    let mut w_b = 0.0f64;
    let mut max_var = -1.0f64;
    let mut best = 115usize;

    for (t, &c) in hist.iter().enumerate() {
        w_b += c as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total_f - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += (t as f64) * (c as f64);
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let diff = m_b - m_f;
        let between = w_b * w_f * diff * diff;
        if between > max_var {
            max_var = between;
            best = t;
        }
    }
    // Bias slightly upward so faint floor hatching stays air
    ((best as f32) / 255.0).max(0.32)
}

fn dilate_4(src: &[u8], nx: usize, ny: usize) -> Vec<u8> {
    let mut dst = src.to_vec();
    for y in 1..ny - 1 {
        for x in 1..nx - 1 {
            let i = y * nx + x;
            if src[i] == 1 {
                dst[i - 1] = 1;
                dst[i + 1] = 1;
                dst[i - nx] = 1;
                dst[i + nx] = 1;
            }
        }
    }
    dst
}

fn morph_close(src: &[u8], nx: usize, ny: usize) -> Vec<u8> {
    let d = dilate_4(src, nx, ny);
    let mut out = vec![0u8; nx * ny];
    for y in 1..ny - 1 {
        for x in 1..nx - 1 {
            let i = y * nx + x;
            if d[i] == 1 && d[i - 1] == 1 && d[i + 1] == 1 && d[i - nx] == 1 && d[i + nx] == 1 {
                out[i] = 1;
            }
        }
    }
    // Preserve original thin walls that would otherwise vanish under erosion
    for i in 0..src.len() {
        if src[i] == 1 {
            out[i] = 1;
        }
    }
    out
}

fn strip_small_components(mask: &mut [u8], nx: usize, ny: usize, min_cells: usize) {
    let total = nx * ny;
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();

    for start in 0..total {
        if mask[start] == 0 || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        comp.clear();

        while let Some(idx) = queue.pop_front() {
            comp.push(idx);
            let x = idx % nx;
            let y = idx / nx;
            // 8-connectivity so diagonal walls stay intact
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx_i = x as i32 + dx;
                    let ny_i = y as i32 + dy;
                    if nx_i >= 0 && nx_i < nx as i32 && ny_i >= 0 && ny_i < ny as i32 {
                        let nidx = (ny_i as usize) * nx + (nx_i as usize);
                        if mask[nidx] == 1 && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back(nidx);
                        }
                    }
                }
            }
        }

        if comp.len() < min_cells {
            for &c in &comp {
                mask[c] = 0;
            }
        }
    }
}

/// Rasterize a thick line segment onto a grid buffer (values set to `val`).
pub fn rasterize_segment(
    buf: &mut [u8],
    nx: usize,
    ny: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    val: u8,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    let r_ceil = (radius + 1.0).ceil() as i32;
    let min_x = (x0.min(x1).floor() as i32 - r_ceil).max(1);
    let max_x = (x0.max(x1).ceil() as i32 + r_ceil).min(nx as i32 - 2);
    let min_y = (y0.min(y1).floor() as i32 - r_ceil).max(1);
    let max_y = (y0.max(y1).ceil() as i32 + r_ceil).min(ny as i32 - 2);
    let r_hit = radius + 0.15;

    for py in min_y..=max_y {
        let cy = py as f32 + 0.5;
        let row = (py as usize) * nx;
        for px in min_x..=max_x {
            let cx = px as f32 + 0.5;
            let dist = if len2 < 1e-6 {
                ((cx - x0).powi(2) + (cy - y0).powi(2)).sqrt()
            } else {
                let t = (((cx - x0) * dx + (cy - y0) * dy) / len2).clamp(0.0, 1.0);
                let qx = x0 + t * dx;
                let qy = y0 + t * dy;
                ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt()
            };
            if dist <= r_hit {
                buf[row + px as usize] = val;
            }
        }
    }
}

/// Rasterize analytical sub-cell coverage [0..1] for razor-smooth anti-aliased diagonal walls.
pub fn rasterize_segment_coverage(
    cov: &mut [f32],
    nx: usize,
    ny: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    add: bool,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    let r_ceil = (radius + 2.0).ceil() as i32;
    let min_x = (x0.min(x1).floor() as i32 - r_ceil).max(1);
    let max_x = (x0.max(x1).ceil() as i32 + r_ceil).min(nx as i32 - 2);
    let min_y = (y0.min(y1).floor() as i32 - r_ceil).max(1);
    let max_y = (y0.max(y1).ceil() as i32 + r_ceil).min(ny as i32 - 2);

    for py in min_y..=max_y {
        let cy = py as f32 + 0.5;
        let row = (py as usize) * nx;
        for px in min_x..=max_x {
            let cx = px as f32 + 0.5;
            let dist = if len2 < 1e-6 {
                ((cx - x0).powi(2) + (cy - y0).powi(2)).sqrt()
            } else {
                let t = (((cx - x0) * dx + (cy - y0) * dy) / len2).clamp(0.0, 1.0);
                let qx = x0 + t * dx;
                let qy = y0 + t * dy;
                ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt()
            };
            // Smooth 1.2-cell anti-aliased SDF edge around segment radius
            let alpha = ((radius + 0.65 - dist) / 1.25).clamp(0.0, 1.0);
            if alpha > 0.0 {
                let idx = row + px as usize;
                if add {
                    cov[idx] = cov[idx].max(alpha);
                } else {
                    cov[idx] = (cov[idx] * (1.0 - alpha)).clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Minimum open vertical air-channel height (in grid cells) required to prevent
/// numerical boundary-layer bridging between stacked bodies (e.g., car roof + roof box).
/// Documented target range: 3..=5 cells at 288x512 and 240x150 grids.
pub const MIN_AIR_GAP_CELLS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AirGapReport {
    pub stacked_columns: usize,
    pub open_columns: usize,
    pub bridged_columns: usize,
    pub min_gap_cells: usize,
    pub median_gap_cells: usize,
    pub max_gap_cells: usize,
    pub meets_min_gap: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct AlphaMaskParams {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub alpha_thresh: u8,
    pub erode_passes: u8,
    pub min_gap_cells: usize,
    pub max_bridge_width_cells: usize,
}

impl Default for AlphaMaskParams {
    fn default() -> Self {
        Self {
            u0: 0.0,
            v0: 0.0,
            u1: 1.0,
            v1: 1.0,
            alpha_thresh: 128,
            erode_passes: 1,
            min_gap_cells: MIN_AIR_GAP_CELLS,
            max_bridge_width_cells: 4,
        }
    }
}

/// 4-connected morphological erosion (shrinks solid islands by 1 cell per pass).
pub fn erode_4(src: &[u8], nx: usize, ny: usize) -> Vec<u8> {
    let mut dst = vec![0u8; nx * ny];
    if nx < 3 || ny < 3 || src.len() < nx * ny {
        return dst;
    }
    for y in 1..ny - 1 {
        let row = y * nx;
        for x in 1..nx - 1 {
            let i = row + x;
            if src[i] == 1
                && src[i - 1] == 1
                && src[i + 1] == 1
                && src[i - nx] == 1
                && src[i + nx] == 1
            {
                dst[i] = 1;
            }
        }
    }
    dst
}

#[derive(Clone, Copy, Debug)]
struct ColGapInfo {
    /// Gap start row (inclusive, first air cell below upper solid run)
    gap_y0: usize,
    /// Gap end row (inclusive, last air cell above lower solid run)
    gap_y1: usize,
    /// Upper solid run `(start_y, end_y)` inclusive
    upper: (usize, usize),
    /// Lower solid run `(start_y, end_y)` inclusive
    lower: (usize, usize),
}

impl ColGapInfo {
    #[inline]
    fn gap_len(self) -> usize {
        self.gap_y1 + 1 - self.gap_y0
    }
}

/// Scan vertical solid runs in column `x` over `y_lo..=y_hi`.
/// Returns `Some(ColGapInfo)` if at least 2 disjoint solid runs exist (an air channel between them),
/// plus the bounding `(first_solid_y, last_solid_y)` if any solid exists in the column.
fn scan_column_gap(
    mask: &[u8],
    nx: usize,
    x: usize,
    y_lo: usize,
    y_hi: usize,
) -> (Option<ColGapInfo>, Option<(usize, usize)>) {
    let mut runs: [(usize, usize); 4] = [(0, 0); 4];
    let mut run_count = 0usize;
    let mut in_run = false;
    let mut run_start = 0usize;
    let mut first_solid = None;
    let mut last_solid = 0usize;

    for y in y_lo..=y_hi {
        let solid = mask[y * nx + x] != 0;
        if solid {
            if first_solid.is_none() {
                first_solid = Some(y);
            }
            last_solid = y;
            if !in_run {
                in_run = true;
                run_start = y;
            }
        } else if in_run {
            if run_count < runs.len() {
                runs[run_count] = (run_start, y - 1);
                run_count += 1;
            }
            in_run = false;
        }
    }
    if in_run && run_count < runs.len() {
        runs[run_count] = (run_start, y_hi);
        run_count += 1;
    }

    let bounds = first_solid.map(|f| (f, last_solid));
    if run_count >= 2 {
        let upper = runs[0];
        let lower = runs[1];
        if lower.0 > upper.1 + 1 {
            return (
                Some(ColGapInfo {
                    gap_y0: upper.1 + 1,
                    gap_y1: lower.0 - 1,
                    upper,
                    lower,
                }),
                bounds,
            );
        }
    }
    (None, bounds)
}

/// Measure vertical air-gap channel statistics between stacked solid regions inside `y_min..=y_max`.
pub fn measure_air_gap(
    mask: &[u8],
    nx: usize,
    ny: usize,
    y_min: usize,
    y_max: usize,
    required_min_gap: usize,
) -> AirGapReport {
    if nx == 0 || ny == 0 || mask.len() < nx * ny {
        return AirGapReport::default();
    }
    let y_lo = y_min.min(ny - 1);
    let y_hi = y_max.min(ny - 1);
    if y_lo > y_hi {
        return AirGapReport::default();
    }

    let mut col_gaps = vec![None; nx];
    let mut col_bounds = vec![None; nx];
    let mut open_xs = Vec::new();
    let mut open_lens = Vec::new();

    for x in 0..nx {
        let (gap, bounds) = scan_column_gap(mask, nx, x, y_lo, y_hi);
        col_gaps[x] = gap;
        col_bounds[x] = bounds;
        if let Some(g) = gap {
            open_xs.push(x);
            open_lens.push(g.gap_len());
        }
    }

    if open_xs.is_empty() {
        return AirGapReport::default();
    }

    let first_open = open_xs[0];
    let last_open = *open_xs.last().unwrap();

    // Estimate typical channel y band from open columns
    let mut gap_y0s: Vec<usize> = open_xs.iter().map(|&x| col_gaps[x].unwrap().gap_y0).collect();
    let mut gap_y1s: Vec<usize> = open_xs.iter().map(|&x| col_gaps[x].unwrap().gap_y1).collect();
    gap_y0s.sort_unstable();
    gap_y1s.sort_unstable();
    let med_y0 = gap_y0s[gap_y0s.len() / 2];
    let med_y1 = gap_y1s[gap_y1s.len() / 2];

    let mut bridged_columns = 0usize;

    // 1. Interior bridged columns: columns strictly inside [first_open..=last_open] with no open gap
    //    whose single solid run spans across the neighboring open channel band.
    let mut x = first_open;
    while x <= last_open {
        if col_gaps[x].is_some() {
            x += 1;
            continue;
        }
        let run_start = x;
        while x <= last_open && col_gaps[x].is_none() {
            x += 1;
        }
        let run_end = x - 1;
        let left_g = col_gaps[run_start - 1].unwrap();
        let right_g = col_gaps[run_end + 1].unwrap();
        let band_lo = left_g.gap_y0.min(right_g.gap_y0);
        let band_hi = left_g.gap_y1.max(right_g.gap_y1);
        for bx in run_start..=run_end {
            if let Some((sy0, sy1)) = col_bounds[bx] {
                if sy0 < band_lo && sy1 > band_hi {
                    bridged_columns += 1;
                }
            }
        }
    }

    // 2. Thin edge bridges blocking the inlet/outlet of a small channel (e.g. end-mounted feet)
    let med_gap = (med_y1 + 1).saturating_sub(med_y0);
    if med_gap <= (y_hi - y_lo + 1) / 4 {
        // Left edge bridge check
        let left_g = col_gaps[first_open].unwrap();
        let mut lb = 0usize;
        let mut lx = first_open;
        while lx > 0 && lb < 4 {
            let cx = lx - 1;
            if let Some((sy0, sy1)) = col_bounds[cx] {
                if sy0 <= left_g.upper.1 && sy1 >= left_g.lower.0 {
                    lb += 1;
                    lx = cx;
                    continue;
                }
            }
            break;
        }
        if lb > 0 && lx > 0 {
            let outer_clear = match col_bounds[lx - 1] {
                None => true,
                Some((oy0, _)) => oy0 > left_g.gap_y0,
            };
            if outer_clear {
                bridged_columns += lb;
            }
        }
        // Right edge bridge check
        let right_g = col_gaps[last_open].unwrap();
        let mut rb = 0usize;
        let mut rx = last_open + 1;
        while rx < nx && rb < 4 {
            if let Some((sy0, sy1)) = col_bounds[rx] {
                if sy0 <= right_g.upper.1 && sy1 >= right_g.lower.0 {
                    rb += 1;
                    rx += 1;
                    continue;
                }
            }
            break;
        }
        if rb > 0 && rx < nx {
            let outer_clear = match col_bounds[rx] {
                None => true,
                Some((oy0, _)) => oy0 > right_g.gap_y0,
            };
            if outer_clear {
                bridged_columns += rb;
            }
        }
    }

    open_lens.sort_unstable();
    let open_columns = open_lens.len();
    let stacked_columns = open_columns + bridged_columns;
    let raw_min = open_lens[0];
    let median_gap_cells = open_lens[open_columns / 2];
    let max_gap_cells = *open_lens.last().unwrap();
    let min_gap_cells = if bridged_columns > 0 { 0 } else { raw_min };
    let meets_min_gap =
        open_columns > 0 && bridged_columns == 0 && min_gap_cells >= required_min_gap;

    AirGapReport {
        stacked_columns,
        open_columns,
        bridged_columns,
        min_gap_cells,
        median_gap_cells,
        max_gap_cells,
        meets_min_gap,
    }
}

/// Strip narrow 2D-dam vertical bridges (e.g. crossbar feet of width `<= max_bridge_width_cells`)
/// and widen any open channel columns below `min_gap_cells` inside `y_min..=y_max`.
pub fn preserve_air_gap_channel(
    mask: &mut [u8],
    nx: usize,
    ny: usize,
    y_min: usize,
    y_max: usize,
    min_gap_cells: usize,
    max_bridge_width_cells: usize,
) -> AirGapReport {
    if nx == 0 || ny == 0 || mask.len() < nx * ny {
        return AirGapReport::default();
    }
    let y_lo = y_min.min(ny - 1);
    let y_hi = y_max.min(ny - 1);
    if y_lo > y_hi {
        return AirGapReport::default();
    }
    let req_gap = min_gap_cells.max(1);

    let mut col_gaps = vec![None; nx];
    let mut col_bounds = vec![None; nx];
    let mut open_xs = Vec::new();
    for x in 0..nx {
        let (gap, bounds) = scan_column_gap(mask, nx, x, y_lo, y_hi);
        col_gaps[x] = gap;
        col_bounds[x] = bounds;
        if gap.is_some() {
            open_xs.push(x);
        }
    }

    if open_xs.is_empty() {
        return AirGapReport::default();
    }

    // 1. Carve narrow interior vertical bridges flanked by open-gap columns
    if max_bridge_width_cells > 0 {
        let first_open = open_xs[0];
        let last_open = *open_xs.last().unwrap();
        let mut x = first_open;
        while x <= last_open {
            if col_gaps[x].is_some() {
                x += 1;
                continue;
            }
            let run_start = x;
            while x <= last_open && col_gaps[x].is_none() {
                x += 1;
            }
            let run_end = x - 1;
            let width = run_end - run_start + 1;
            if width <= max_bridge_width_cells {
                let left_g = col_gaps[run_start - 1].unwrap();
                let right_g = col_gaps[run_end + 1].unwrap();
                let lc = 0.5 * (left_g.gap_y0 as f32 + left_g.gap_y1 as f32);
                let rc = 0.5 * (right_g.gap_y0 as f32 + right_g.gap_y1 as f32);
                if (lc - rc).abs() <= (req_gap as f32 + 6.0).max(8.0) {
                    let target_h = req_gap.max(left_g.gap_len().min(right_g.gap_len()));
                    for bx in run_start..=run_end {
                        if let Some((sy0, sy1)) = col_bounds[bx] {
                            let t = (bx - run_start + 1) as f32 / (width + 1) as f32;
                            let cy = lc + t * (rc - lc);
                            let mut c0 = (cy - 0.5 * (target_h as f32 - 1.0)).round() as isize;
                            let mut c1 = c0 + target_h as isize - 1;
                            // Keep at least 1 solid cell on top and bottom if possible
                            let min_c0 = (sy0 + 1) as isize;
                            let max_c1 = sy1.saturating_sub(1) as isize;
                            if c0 < min_c0 {
                                let shift = min_c0 - c0;
                                c0 += shift;
                                c1 += shift;
                            }
                            if c1 > max_c1 {
                                let shift = c1 - max_c1;
                                c0 = (c0 - shift).max(min_c0);
                                c1 = max_c1;
                            }
                            if c0 <= c1 {
                                for y in (c0.max(y_lo as isize) as usize)
                                    ..=(c1.min(y_hi as isize) as usize)
                                {
                                    mask[y * nx + bx] = 0;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Carve narrow edge bridges (end-mounted feet blocking the channel inlet/outlet)
        let left_g = col_gaps[first_open].unwrap();
        let mut lb = 0usize;
        let mut lx = first_open;
        while lx > 0 && lb < max_bridge_width_cells {
            let cx = lx - 1;
            if let Some((sy0, sy1)) = col_bounds[cx] {
                if sy0 <= left_g.upper.1 && sy1 >= left_g.lower.0 {
                    lb += 1;
                    lx = cx;
                    continue;
                }
            }
            break;
        }
        if lb > 0 && lx > 0 {
            let outer_clear = match col_bounds[lx - 1] {
                None => true,
                Some((oy0, _)) => oy0 > left_g.gap_y0,
            };
            if outer_clear {
                let target_h = req_gap.max(left_g.gap_len());
                let cy = 0.5 * (left_g.gap_y0 as f32 + left_g.gap_y1 as f32);
                let c0 = ((cy - 0.5 * (target_h as f32 - 1.0)).round().max(y_lo as f32)) as usize;
                let c1 = (c0 + target_h - 1).min(y_hi);
                for bx in lx..first_open {
                    for y in c0..=c1 {
                        mask[y * nx + bx] = 0;
                    }
                }
            }
        }

        let right_g = col_gaps[last_open].unwrap();
        let mut rb = 0usize;
        let mut rx = last_open + 1;
        while rx < nx && rb < max_bridge_width_cells {
            if let Some((sy0, sy1)) = col_bounds[rx] {
                if sy0 <= right_g.upper.1 && sy1 >= right_g.lower.0 {
                    rb += 1;
                    rx += 1;
                    continue;
                }
            }
            break;
        }
        if rb > 0 && rx < nx {
            let outer_clear = match col_bounds[rx] {
                None => true,
                Some((oy0, _)) => oy0 > right_g.gap_y0,
            };
            if outer_clear {
                let target_h = req_gap.max(right_g.gap_len());
                let cy = 0.5 * (right_g.gap_y0 as f32 + right_g.gap_y1 as f32);
                let c0 = ((cy - 0.5 * (target_h as f32 - 1.0)).round().max(y_lo as f32)) as usize;
                let c1 = (c0 + target_h - 1).min(y_hi);
                for bx in (last_open + 1)..rx {
                    for y in c0..=c1 {
                        mask[y * nx + bx] = 0;
                    }
                }
            }
        }
    }

    // 3. Widen any remaining open stacked column whose gap is below `req_gap`
    for x in 0..nx {
        let (Some(g), _) = scan_column_gap(mask, nx, x, y_lo, y_hi) else {
            continue;
        };
        let mut g0 = g.gap_y0;
        let mut g1 = g.gap_y1;
        let mut cur = g.gap_len();
        let upper_floor = g.upper.0 + 1; // try to keep >= 1 solid cell of upper roofbox
        let lower_ceil = g.lower.1.saturating_sub(1); // try to keep >= 1 solid cell of lower roof
        let mut toggle = false;
        while cur < req_gap {
            let can_up = g0 > upper_floor && g0 > y_lo;
            let can_dn = g1 < lower_ceil && g1 < y_hi;
            if !can_up && !can_dn {
                // Fallback: carve further if needed to guarantee channel openness
                if g0 > y_lo {
                    g0 -= 1;
                    mask[g0 * nx + x] = 0;
                    cur += 1;
                } else if g1 < y_hi {
                    g1 += 1;
                    mask[g1 * nx + x] = 0;
                    cur += 1;
                } else {
                    break;
                }
                continue;
            }
            if (!toggle && can_up) || !can_dn {
                g0 -= 1;
                mask[g0 * nx + x] = 0;
                cur += 1;
            } else {
                g1 += 1;
                mask[g1 * nx + x] = 0;
                cur += 1;
            }
            toggle = !toggle;
        }
    }

    measure_air_gap(mask, nx, ny, y_lo, y_hi, req_gap)
}

/// Rasterize an RGBA alpha silhouette into an `nx * ny` solid mask inside normalized
/// `[u0..u1] x [v0..v1]` using area-mean alpha downsampling (never peak-dilating thin gaps),
/// optional 4-connected erosion, and crossbar air-gap channel preservation.
pub fn rasterize_alpha_mask(
    rgba: &[u8],
    img_w: usize,
    img_h: usize,
    nx: usize,
    ny: usize,
    params: AlphaMaskParams,
) -> (Vec<u8>, AirGapReport) {
    let total = nx * ny;
    let mut mask = vec![0u8; total];
    if img_w == 0 || img_h == 0 || nx < 3 || ny < 3 || rgba.len() < img_w * img_h * 4 {
        return (mask, AirGapReport::default());
    }

    let u_lo = params.u0.min(params.u1).clamp(0.0, 1.0);
    let u_hi = params.u0.max(params.u1).clamp(0.0, 1.0);
    let v_lo = params.v0.min(params.v1).clamp(0.0, 1.0);
    let v_hi = params.v0.max(params.v1).clamp(0.0, 1.0);
    let du = (u_hi - u_lo).max(1e-6);
    let dv = (v_hi - v_lo).max(1e-6);

    let gx_min = ((u_lo * nx as f32).floor() as usize).clamp(1, nx - 2);
    let gx_max = ((u_hi * nx as f32).ceil() as usize).clamp(gx_min, nx - 2);
    let gy_min = ((v_lo * ny as f32).floor() as usize).clamp(1, ny - 2);
    let gy_max = ((v_hi * ny as f32).ceil() as usize).clamp(gy_min, ny - 2);
    let thresh = params.alpha_thresh as f32;

    for gy in gy_min..=gy_max {
        let fy0 = ((gy as f32 / ny as f32) - v_lo) / dv * img_h as f32;
        let fy1 = (((gy + 1) as f32 / ny as f32) - v_lo) / dv * img_h as f32;
        if fy1 <= 0.0 || fy0 >= img_h as f32 {
            continue;
        }
        let sy0 = (fy0.floor().max(0.0) as usize).min(img_h - 1);
        let sy1 = (fy1.ceil().max(1.0) as usize).min(img_h);
        let step_y = ((sy1 - sy0) / 8).max(1);

        let row = gy * nx;
        for gx in gx_min..=gx_max {
            let fx0 = ((gx as f32 / nx as f32) - u_lo) / du * img_w as f32;
            let fx1 = (((gx + 1) as f32 / nx as f32) - u_lo) / du * img_w as f32;
            if fx1 <= 0.0 || fx0 >= img_w as f32 {
                continue;
            }
            let sx0 = (fx0.floor().max(0.0) as usize).min(img_w - 1);
            let sx1 = (fx1.ceil().max(1.0) as usize).min(img_w);
            let step_x = ((sx1 - sx0) / 8).max(1);

            let mut sum_a = 0u64;
            let mut cnt = 0u64;
            let mut py = sy0;
            while py < sy1 {
                let img_row = py * img_w;
                let mut px = sx0;
                while px < sx1 {
                    sum_a += rgba[(img_row + px) * 4 + 3] as u64;
                    cnt += 1;
                    px += step_x;
                }
                py += step_y;
            }
            if cnt > 0 && (sum_a as f32 / cnt as f32) >= thresh {
                mask[row + gx] = 1;
            }
        }
    }

    for _ in 0..params.erode_passes.min(3) {
        mask = erode_4(&mask, nx, ny);
    }

    let report = if params.min_gap_cells > 0 {
        preserve_air_gap_channel(
            &mut mask,
            nx,
            ny,
            gy_min,
            gy_max,
            params.min_gap_cells,
            params.max_bridge_width_cells,
        )
    } else {
        measure_air_gap(&mask, nx, ny, gy_min, gy_max, MIN_AIR_GAP_CELLS)
    };

    (mask, report)
}

/// Flood-fill from the grid perimeter to identify outdoor (0) vs indoor (1) cells.
/// `enclosure` should be 1 on walls and all exterior openings (windows & doors on the shell).
pub fn compute_indoor_mask(enclosure: &[u8], nx: usize, ny: usize) -> Vec<u8> {
    let total = nx * ny;
    let mut outside = vec![false; total];
    let mut queue = VecDeque::new();

    for x in 0..nx {
        let top = x;
        let bot = (ny - 1) * nx + x;
        if enclosure[top] == 0 && !outside[top] {
            outside[top] = true;
            queue.push_back(top);
        }
        if enclosure[bot] == 0 && !outside[bot] {
            outside[bot] = true;
            queue.push_back(bot);
        }
    }
    for y in 0..ny {
        let left = y * nx;
        let right = y * nx + (nx - 1);
        if enclosure[left] == 0 && !outside[left] {
            outside[left] = true;
            queue.push_back(left);
        }
        if enclosure[right] == 0 && !outside[right] {
            outside[right] = true;
            queue.push_back(right);
        }
    }

    while let Some(idx) = queue.pop_front() {
        let x = idx % nx;
        let y = idx / nx;
        if x > 0 {
            let n = idx - 1;
            if enclosure[n] == 0 && !outside[n] {
                outside[n] = true;
                queue.push_back(n);
            }
        }
        if x + 1 < nx {
            let n = idx + 1;
            if enclosure[n] == 0 && !outside[n] {
                outside[n] = true;
                queue.push_back(n);
            }
        }
        if y > 0 {
            let n = idx - nx;
            if enclosure[n] == 0 && !outside[n] {
                outside[n] = true;
                queue.push_back(n);
            }
        }
        if y + 1 < ny {
            let n = idx + nx;
            if enclosure[n] == 0 && !outside[n] {
                outside[n] = true;
                queue.push_back(n);
            }
        }
    }

    let mut indoor = vec![0u8; total];
    for i in 0..total {
        if !outside[i] && enclosure[i] == 0 {
            indoor[i] = 1;
        }
    }
    indoor
}
