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
