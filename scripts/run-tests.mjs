import { readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';

const mode = process.argv[2];
if (!['unit', 'integration'].includes(mode)) {
  process.stderr.write('Usage: node scripts/run-tests.mjs <unit|integration>\n');
  process.exit(2);
}

const testFiles = readdirSync('test')
  .filter((name) => name.endsWith('.test.ts'))
  .filter((name) => (mode === 'integration' ? name.endsWith('.e2e.test.ts') : !name.endsWith('.e2e.test.ts')))
  .sort()
  .map((name) => resolve('test', name));

const unit = mode === 'unit';
const args = unit ? ['--import', './test/unit-network.mjs'] : [];
const result = spawnSync(process.execPath, ['--import', 'tsx', ...args, '--test', ...testFiles], {
  stdio: 'inherit',
  env: unit ? { PATH: process.env.PATH, TMPDIR: process.env.TMPDIR, NODE_ENV: 'test', ICN_SEMANTIC_PLAN_ENABLED: 'true', DOTENV_CONFIG_PATH: '/dev/null' } : process.env,
});
if (result.error) throw result.error;
process.exit(result.status ?? 1);
