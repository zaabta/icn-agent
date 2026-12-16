import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateAtomicSql } from '../src/agent/semantic/sql-query-validator.js';
import { ATOMIC_SQL_SCHEMA } from '../src/agent/semantic/atomic-sql-business-context.js';

const left = 'SELECT SUM(overtime_manhour) AS hours FROM report_assistant.reports WHERE report_date >= $1::date AND report_date < $2::date';
const right = 'SELECT SUM(total_fm_hours) AS hours FROM public.fm_monthly_records WHERE year = $3::int AND month = $4::int';
const params = ['2026-11-01', '2026-12-01', '2026', '11'];
const query = (a: string, b: string) => `WITH a AS (${a}), b AS (${b}) SELECT a.hours AS report_hours, b.hours AS personnel_hours, a.hours - b.hours AS difference FROM a CROSS JOIN b LIMIT 100`;
test('independent scalar totals can be compared in one validated statement', async () => {
  await validateAtomicSql(query(left, right), params, ATOMIC_SQL_SCHEMA);
});
test('raw, grouped, limited and filtered aggregate results cannot cross join', async () => {
  for (const candidate of [right.replace('SUM(total_fm_hours)', 'total_fm_hours'), right + ' GROUP BY department_name', right + ' LIMIT 1', right + ' HAVING SUM(total_fm_hours) > $3::int']) {
    await assert.rejects(validateAtomicSql(query(left, candidate), params, ATOMIC_SQL_SCHEMA), /SQL_JOIN_RELATIONSHIP_NOT_VERIFIED/);
  }
});
