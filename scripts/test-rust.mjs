// Runs cargo tests (unit + integration TDD/non-regression suites) for the Rust CFD & floorplan engine.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';

const rustup = '/opt/homebrew/opt/rustup/bin';
const env = { ...process.env };
if (existsSync(rustup) && !env.PATH?.split(':').includes(rustup)) {
  env.PATH = `${rustup}:${env.PATH ?? ''}`;
}

const extraArgs = process.argv.slice(2);
const res = spawnSync(
  'cargo',
  ['test', '--release', '--manifest-path', 'engine/Cargo.toml', ...extraArgs],
  { stdio: 'inherit', env }
);

if (res.status !== 0) {
  process.exit(res.status ?? 1);
}
