// Runs cargo tests for the Rust CFD & floorplan engine.
import { execSync } from 'node:child_process';
import { existsSync } from 'node:fs';

const rustup = '/opt/homebrew/opt/rustup/bin';
const env = { ...process.env };
if (existsSync(rustup) && !env.PATH?.split(':').includes(rustup)) {
  env.PATH = `${rustup}:${env.PATH ?? ''}`;
}

execSync('cargo test --release --manifest-path engine/Cargo.toml', {
  stdio: 'inherit',
  env,
});
