import assert from 'node:assert/strict';
import test from 'node:test';
import { ATOMIC_SQL_SCHEMA, ATOMIC_SQL_BUSINESS_CONTEXT } from '../src/agent/semantic/atomic-sql-business-context.js';
import { validateAtomicSql, getApprovedSqlRelationships } from '../src/agent/semantic/sql-query-validator.js';

test('monthly FM can count distinct personnel by current job title without projecting identity', async () => {
  const result = await validateAtomicSql(`SELECT p.title AS title, count(DISTINCT f.personnel_id) AS employees,
    sum(f.total_fm_hours) AS overtime_hours FROM public.fm_monthly_records f
    JOIN public.personnel p ON f.personnel_id = p.id
    WHERE f.year = $1::integer AND f.month = $2::integer AND f.excess_fm_hours > $3::numeric
    GROUP BY p.title LIMIT 100`, ['2026','11','0'], ATOMIC_SQL_SCHEMA, getApprovedSqlRelationships());
  assert.equal(result.columns.length, 3);
});

test('personnel expansion does not authorize names or unapproved daily sources', () => {
  assert.equal(ATOMIC_SQL_SCHEMA['public.personnel'].columns.id.selectable, false);
  assert.equal(Object.hasOwn(ATOMIC_SQL_SCHEMA['public.personnel'].columns, 'first_name'), false);
  assert.equal(Object.hasOwn(ATOMIC_SQL_SCHEMA, 'public.fm_daily_source_snapshots'), false);
  assert.equal(Object.hasOwn(ATOMIC_SQL_SCHEMA, 'public.violations'), false);
  assert.equal(Object.hasOwn(ATOMIC_SQL_SCHEMA['public.attendance_devamsiz_deliveries'].columns, 'employee_details'), false);
  assert.match(ATOMIC_SQL_BUSINESS_CONTEXT, /Notification recipient identity is not absent employee identity/);
});
