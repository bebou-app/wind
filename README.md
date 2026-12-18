# Wind (`wind.bebou.app`)

Real-time 2D indoor airflow, temperature, and humidity simulator powered by Rust/WebAssembly (`+simd128`) and WebGPU.

## Features

- **Real-time 2D CFD & Hygrothermal Engine (Rust/WASM)**: 240×150 incompressible Navier-Stokes solver with MacCormack TVD advection, vorticity confinement, Red-Black SOR pressure projection, thermal buoyancy, and Magnus-Tetens psychrometrics (conserved absolute humidity `g/kg` → Relative Humidity `%`, Dew Point `°C`, condensation risk, and thermal comfort).
- **WebGPU Compute & Analytical Visualization**: 49,152 GPU-advected flow particles with RK2 midpoint streamlines, ping-pong ribbon trails, 16-tap Catmull-Rom bicubic field smoothing, analytical `fwidth` isotherms & iso-humidity contours, and anti-aliased sub-cell architectural walls.
- **5 Visualization Modes & 2 Studio Looks**: Flow + Temp, Thermal IR (FLIR), Airflow Speed, Humidity & Dew Point, and Thermal Comfort across Studio Light and Dark Wind Tunnel looks.
- **Import Any House Floor Plan**: Drop a PNG, JPG, WebP, or SVG floor plan and vectorize walls in Rust/WASM with live Otsu threshold, text/furniture clutter removal, and wall thickness calibration.
- **Interactive Fixtures & Outdoor Weather**: Place, drag, aim, and toggle Windows, Doors, AC Split Units (Cool/Heat/Dry/Fan + auto-swing louvers), Radiators, Radiant Floor Heating zones, Steam/Humidifiers, VMC Exhaust Fans, and live Room Sensor Probes with rolling sparklines.
- **Broadcast Tools**: Built-in 60 fps composite video recorder, Cinema Mode (`C`), and 1-click choreographed Director Demo.

## Development

```bash
npm install
npm run dev
```

Run the full verification suite:

```bash
npm run ci
```
