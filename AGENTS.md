# Wind: notes for agents

Real-time 2D indoor airflow, temperature, and humidity simulator (`wind.bebou.app`). English only; minimal Bebou style (`#FFD23F`, `#2B1A10`, `#D3336A`, light/dark mode, 320–390 px mobile checks, header links to `bebou.app` and `@pierre_paci`).

## Commands

- `npm run dev`: builds the Rust/WASM CFD engine into `public/wasm/`, then runs Next.js dev server
- `npm run build:wasm`: compiles `engine/` with `wasm-pack` (`+simd128`) into `public/wasm/`
- `npm run test:rust`: runs Rust release physics & floorplan vectorizer tests (`engine/src/tests.rs`)
- `npm run ci`: runs `npm run test:rust && npm test && npm run typecheck && npm run build:all`

## Architecture rules

- All 2D Navier-Stokes CFD, psychrometric thermodynamics, and floorplan image vectorization live in `engine/` (Rust compiled to WebAssembly with `+simd128`). Do not reimplement fluid simulation or image thresholding in TypeScript.
- Zero-copy GPU upload (`src/lib/wasm.ts` -> `src/lib/webgpu.ts`): expose `Float32Array`/`Uint8Array` views straight into `wasm.memory.buffer` (`gpu_field_a`: `[u, v, temp_c, rh_norm]`, `gpu_field_b`: `[solid_vis, floor_heat_norm, dew_risk, smoke]`, `gpu_field_c`: `[p_norm, curl_norm (wall-damped Q-swirl), wetness (wall dew/frost), stagnation (indoor-only)]`, plus `indoor` mask packed into 256-byte-aligned `r8unorm` rows) and upload via `device.queue.writeTexture`.
- WebGPU pipeline (`src/lib/webgpu.ts`): 49,152 GPU compute-advected directional comet particles (RK2 midpoint), ping-pong `rgba16float` trail persistence, composite-pass 8-tap `#2B1A10` alpha-dilation ink casing (never draw dark ink into ping-pong trails), 16-tap Catmull-Rom bicubic field interpolation, 1:1 uploaded `backdropTex` with local `3×3` high-pass dark-ink edge preservation, single-pass GPU X-Ray Scanner Wipe (`curtain` / `loupe` / `radial`, supporting `'raw'` clean room), backlit volumetric smoke plumes + upwind/indoor F1 smoke rake, organic wall-locked condensation/frost/mold bloom, indoor stagnant dead-air haze, localized Schlieren refraction (`<= 1.5px`), pressure cushion/suction rim, wall-damped free-eddy highlights, and native-resolution GPU camera zoom/pan. Keep `Canvas2DFluidFallback` synced for browsers without WebGPU.
- Studio production API (`window.__windStudio` + deep-link URL params `?fx=baseline|aero_rake|mold_bloom|schlieren|xray_wipe`, `?units=metric|imperial`, `?prewarm=14`, `?labels=0`, `?smokeRake=1`, `?dim=0.3`, `?timeScale=0.5`, `?zoom=1.5`): exposes `animateWipe` (seamless `from` continuation + `stopAt` split holds), `animateLoupe`, `applyShaderPreset`, `setShaderFx`, `setBackdropDim`, `setFocusSpot`, `setSmokeRake`, `resetPulseClock`, `triggerDyePulse`, `setTimeScale`, `animateCamera`, `prewarm`, `setUnits`, and `getCueLog` / `resetCueLog` for frame-exact voiceover & Lyria beat alignment. Keep all shader tuning off the visible UI chrome (zero extra mode pills or sliders; `Flow | Thermal IR | Airflow | Humidity | Comfort` stays 5 pills on `320px–390px` mobile).
- Track conserved absolute humidity ratio `w` (g/kg) during advection/mixing and derive Relative Humidity `%` and Dew Point `°C` via Magnus-Tetens (`engine/src/psychro.rs`) so heating lowers RH, cooling/cold glass raises RH toward condensation, and AC cooling coils genuinely dehumidify. Extended 16-float `stats_buf` also reports truthful `moldRiskPct`, `stagnantPct`, `smokeAvg`, and `wakeDragProxy`.
- Physics advances by real elapsed time accumulated in fixed steps (`FIXED_DT = 1/60`) so 60 Hz and 120 Hz displays move at the same speed.
- Keep `src/lib/overlayRenderer.ts` blueprint trace mapping locked to the `240×150` grid margin math in `engine/src/plan.rs` so imported floorplan overlays align 1:1 with vectorized walls.
