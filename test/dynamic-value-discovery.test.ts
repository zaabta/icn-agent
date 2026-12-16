import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateAtomicSql } from '../src/agent/semantic/sql-query-validator.js';
import { ATOMIC_SQL_SCHEMA } from '../src/agent/semantic/atomic-sql-business-context.js';

const validate = (predicate: string, params: string[]) => validateAtomicSql(
  `SELECT SUM(r.overtime_manhour) AS hours FROM report_assistant.reports r WHERE ${predicate} LIMIT 100`, params, ATOMIC_SQL_SCHEMA);
test('direct authorized text equality is bound to its real source and parameter', async () => {
  const result = await validate('r.report_date >= $1::date AND r.status = $2::text', ['2026-11-01', 'published']);
  assert.deepEqual(result.textEqualityBindings, [{ relation: 'report_assistant.reports', column: 'status', parameterIndex: 1 }]);
});
test('discovery is generic for authorized text columns', async () => {
  const result = await validate('r.shift = $1::text', ['night']);
  assert.deepEqual(result.textEqualityBindings, [{ relation: 'report_assistant.reports', column: 'shift', parameterIndex: 0 }]);
});
test('OR, NOT, computed comparisons and shared parameters are not discovery bindings', async () => {
  for (const predicate of ['r.status = $1::text OR r.shift = $1::text', 'NOT (r.status = $1::text)', 'lower(r.status) = lower($1::text)', 'r.status = $1::text AND r.shift = $1::text']) {
    assert.deepEqual((await validate(predicate, ['published'])).textEqualityBindings, []);
  }
});
test('protected fields remain rejected', async () => {
  await assert.rejects(validate('r.id = $1::text', ['example']), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
});
