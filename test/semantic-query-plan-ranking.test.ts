import assert from 'node:assert/strict';
import test from 'node:test';
import { compileSemanticQueryPlan, semanticQueryPlanSchema } from '../src/agent/semantic/semantic-query-plan.js';
import { validateAtomicSql, type SqlSchema } from '../src/agent/semantic/sql-query-validator.js';
const source = 'public.fm_monthly_records';
const schema: SqlSchema = { [source]: { columns: {
  month: { type: 'integer', classification: 'INTERNAL', selectable: true },
  department_name: { type: 'text', classification: 'INTERNAL', selectable: true },
  total_fm_hours: { type: 'numeric', classification: 'AGGREGATE', selectable: true },
  personnel_id: { type: 'uuid', classification: 'PERSONAL', selectable: false },
} } };
const month = `${source}.month`, department = `${source}.department_name`;
const base = { source, dimensions: [month, department], measure: { operation: 'sum', column: `${source}.total_fm_hours` }, filters: [], top: 2 };
const compile = (extra: object = {}) => compileSemanticQueryPlan(semanticQueryPlanSchema.parse({ ...base, ...extra }), schema, [], 100);
test('legacy global ranking and ascending ranking', async () => {
  assert.match(compile().sql, /measure_value DESC NULLS LAST/);
  const result = compile({ direction: 'asc' });
  assert.match(result.sql, /measure_value ASC NULLS LAST/);
  await validateAtomicSql(result.sql, result.parameters, schema, []);
});
test('partitioned ranking binds cutoff and preserves outer cap', async () => {
  const result = compile({ partitionBy: [month], withTies: true });
  assert.match(result.sql, /RANK\(\) OVER \(PARTITION BY "dimension_1_month"/);
  assert.match(result.sql, /semantic_rank <= \$1::integer/);
  assert.match(result.sql, /LIMIT 100$/);
  assert.deepEqual(result.parameters, ['2']);
  await validateAtomicSql(result.sql, result.parameters, schema, []);
});
test('exact per-partition N uses deterministic secondary ordering', async () => {
  const result = compile({ partitionBy: [month], direction: 'asc' });
  assert.match(result.sql, /ROW_NUMBER\(\).*measure_value ASC NULLS LAST, "dimension_1_month" ASC, "dimension_2_department_name" ASC/);
  await validateAtomicSql(result.sql, result.parameters, schema, []);
});
test('invalid partitions and protected identities fail closed', () => {
  for (const extra of [{ partitionBy: [month, department] }, { partitionBy: [month, month] }, { partitionBy: [`${source}.personnel_id`] }, { dimensions: [month, `${source}.personnel_id`] }, { top: null, partitionBy: [month] }]) {
    assert.throws(() => compile(extra), /SQL_SEMANTIC_PLAN_INVALID/);
  }
});
