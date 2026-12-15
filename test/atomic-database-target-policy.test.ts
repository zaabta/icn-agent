import test from 'node:test';
import assert from 'node:assert/strict';
import { validateAtomicSqlDatabaseTarget as validate } from '../src/agent/semantic/atomic-database-target.js';
const policy = { production: true, enabled: true, allowedTarget: 'private-tunnel:15432/atomic', expectedDatabase: 'atomic' };
const url = 'postgresql://reader:example@private-tunnel:15432/atomic';
test('local test compatibility', () => { assert.equal(validate('postgresql://localhost/atomic_ai_test?schema=public').search, ''); });
test('explicit production opt-in and exact endpoint', () => {
  assert.equal(validate(url, policy).hostname, 'private-tunnel');
  assert.throws(() => validate(url, {...policy, enabled: false}));
  assert.throws(() => validate(url.replace('15432', '30432'), policy));
  assert.throws(() => validate(url, {...policy, expectedDatabase: 'other'}));
});
test('reject connection option overrides', () => {
  for (const option of ['host=other', 'dbname=other', 'port=30432', 'options=x']) assert.throws(() => validate(`${url}?${option}`, policy));
});
