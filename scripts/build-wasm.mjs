// Compiles the Rust CFD & floorplan engine (engine/) to WebAssembly into public/wasm/.
// Prerequisites: rustup target add wasm32-unknown-unknown && cargo install wasm-pack
import { execSync } from 'node:child_process';
import { existsSync, rmSync } from 'node:fs';

// Homebrew installs rustup without putting cargo on PATH
const rustup = '/opt/homebrew/opt/rustup/bin';
const env = { ...process.env };
if (existsSync(rustup) && !env.PATH?.split(':').includes(rustup)) {
  env.PATH = `${rustup}:${env.PATH ?? ''}`;
}

const has = (cmd) => {
  try {
    execSync(`${cmd} --version`, { stdio: 'ignore', env });
    return true;
  } catch {
    return false;
  }
};
const built = existsSync('public/wasm/wind_engine_bg.wasm');

if (!has('wasm-pack') || !has('cargo')) {
  console.warn(
    `\n⚠  ${has('cargo') ? 'wasm-pack' : 'cargo'} not found: ${
      built ? 'keeping the existing public/wasm/' : 'the fluid engine will not run'
    }.`
  );
  console.warn('   Install: rustup target add wasm32-unknown-unknown && cargo install wasm-pack\n');
  process.exit(process.env.CI ? 1 : 0);
}

execSync(
  'wasm-pack build engine --target web --release --out-dir ../public/wasm --out-name wind_engine --no-pack',
  {
    stdio: 'inherit',
    env: { ...env, RUSTFLAGS: `${env.RUSTFLAGS ?? ''} -C target-feature=+simd128`.trim() },
  }
);

for (const f of ['.gitignore', 'package.json', 'README.md']) {
  const p = `public/wasm/${f}`;
  if (existsSync(p)) rmSync(p);
}
console.log('✓ WebAssembly CFD engine ready in public/wasm/');
