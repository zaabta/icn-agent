import assert from 'node:assert/strict';
import test from 'node:test';
import { compileSemanticQueryPlan, semanticQueryPlanSchema } from '../src/agent/semantic/semantic-query-plan.js';
import { validateAtomicSql, type SqlSchema } from '../src/agent/semantic/sql-query-validator.js';
const source = 'public.fm_monthly_records';
const identityColumn = `${source}.personnel_id`;
const identityRelationship = { columns: `${identityColumn}=public.personnel.id`, cardinality: 'many-to-one' as const, many: source, one: 'public.personnel' };
const relationships = [identityRelationship];
const schema: SqlSchema = { [source]: { columns: {
  year: { type: 'integer', classification: 'INTERNAL', selectable: true },
  month: { type: 'integer', classification: 'INTERNAL', selectable: true },
  department_name: { type: 'text', classification: 'INTERNAL', selectable: true },
  total_fm_hours: { type: 'numeric', classification: 'AGGREGATE', selectable: true },
  personnel_id: { type: 'uuid', classification: 'PERSONAL', selectable: false },
} }, 'public.personnel': { columns: { id: { type: 'uuid', classification: 'PERSONAL', selectable: false } } } };
const month = `${source}.month`, department = `${source}.department_name`;
const base = { source, dimensions: [month, department], measure: { operation: 'sum', column: `${source}.total_fm_hours` }, filters: [], top: 2 };
const compile = (extra: object = {}, identityContext?: { authorized: boolean; references: ReadonlyMap<string, { id: string }> }) =>
  compileSemanticQueryPlan(semanticQueryPlanSchema.parse({ ...base, ...extra }), schema, relationships, 100, identityContext);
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

test('authorized personnel identity ranking compiles into partitioned SQL and enrichable output', async () => {
  const result = compile({
    dimensions: [month], identity: { column: identityColumn, reference: null, include: true },
    partitionBy: [month], top: 3, direction: 'desc', withTies: false,
  }, { authorized: true, references: new Map() });
  assert.match(result.sql, /GROUP BY s0\."month", s0\."personnel_id"/);
  assert.match(result.sql, /ROW_NUMBER\(\) OVER \(PARTITION BY "dimension_1_month" ORDER BY measure_value DESC NULLS LAST, "dimension_1_month" ASC, "personnel_ref" ASC/);
  assert.match(result.sql, /"personnel_ref" AS "personnel_ref"/);
  await validateAtomicSql(result.sql, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: true, ids: [],
  });
  const forgedAlias = result.sql.replace(
    'ROW_NUMBER() OVER (PARTITION BY "dimension_1_month" ORDER BY measure_value DESC NULLS LAST, "dimension_1_month" ASC, "personnel_ref" ASC) AS semantic_rank',
    '"personnel_ref" AS semantic_rank',
  );
  await assert.rejects(validateAtomicSql(forgedAlias, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: true, ids: [],
  }), /SQL_(?:PERSONAL_|PROTECTED_COLUMN_PROJECTION)/);
  const protectedFirst = result.sql.replace(
    'ORDER BY measure_value DESC NULLS LAST, "dimension_1_month" ASC, "personnel_ref" ASC',
    'ORDER BY "personnel_ref" ASC, measure_value DESC NULLS LAST, "dimension_1_month" ASC',
  );
  await assert.rejects(validateAtomicSql(protectedFirst, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: true, ids: [],
  }), /SQL_PERSONAL_/);
  await assert.rejects(validateAtomicSql(result.sql, result.parameters, schema, relationships), /SQL_PERSONAL_/);
});

test('global personnel Top-N uses a protected-key tie-break inside the validated ranking window', async () => {
  const result = compile({ dimensions: [], identity: { column: identityColumn, reference: null, include: true },
    top: 10, direction: 'desc' }, { authorized: true, references: new Map() });
  assert.match(result.sql, /ROW_NUMBER\(\) OVER \(ORDER BY measure_value DESC NULLS LAST, "personnel_ref" ASC\)/);
  assert.match(result.sql, /ORDER BY semantic_rank ASC LIMIT 100$/);
  await validateAtomicSql(result.sql, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: true, ids: [],
  });
});

test('same-measure period comparisons keep independent period filters and calculate differences in PostgreSQL', async () => {
  const result = compile({
    dimensions: [department],
    top: null,
    periodComparison: {
      firstLabel: 'October 2026',
      firstFilters: [
        { column: `${source}.year`, operator: '=', value: '2026' },
        { column: month, operator: '=', value: '10' },
      ],
      secondLabel: 'November 2026',
      secondFilters: [
        { column: month, operator: '=', value: '11' },
        { column: `${source}.year`, operator: '=', value: '2026' },
      ],
    },
  });
  assert.match(result.sql, /SUM\(s0\."total_fm_hours"\) FILTER \(WHERE .*year.*month.*\) AS first_value/);
  assert.match(result.sql, /second_value - period_values\.first_value\) AS difference/);
  assert.match(result.sql, /AS percentage_change/);
  assert.ok('periods' in result.operation);
  assert.deepEqual(result.operation.periods.map(period => [period.labelParameter, ...period.filters.map(f => f.parameter)]),
    [['$5','$1','$2'],['$6','$3','$4']]);
  assert.deepEqual(result.operation.result, ['first_period_label','first_period_value','second_period_label','second_period_value','difference','percentage_change']);
  assert.deepEqual(result.parameters, ['2026', '10', '11', '2026', 'October 2026', 'November 2026', '0', '100']);
  await validateAtomicSql(result.sql, result.parameters, schema, relationships);
});

test('period comparison rejects different time dimensions and identical periods', () => {
  const first = [{ column: month, operator: '=', value: '10' }];
  for (const secondFilters of [
    [{ column: `${source}.year`, operator: '=', value: '2026' }],
    [{ column: month, operator: '=', value: '10' }],
  ]) {
    assert.throws(() => compile({ top: null, periodComparison: {
      firstLabel: 'Earlier', firstFilters: first, secondLabel: 'Later', secondFilters,
    } }), /SQL_SEMANTIC_PLAN_INVALID/);
  }
});

test('authorized opaque identity reference compiles to a validated protected-key filter', async () => {
  const id = '11111111-1111-4111-8111-111111111111';
  const result = compile({
    dimensions: [], top: null, filters: [],
    identity: { column: identityColumn, reference: '⟦VALUE:STRING:request-token⟧', include: false },
  }, { authorized: true, references: new Map([['⟦VALUE:STRING:request-token⟧', { id }]]) });
  assert.deepEqual(result.parameters, [id]);
  await validateAtomicSql(result.sql, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: false, ids: [id],
  });
  await assert.rejects(validateAtomicSql(result.sql, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: false, ids: [],
  }), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
  assert.throws(() => compile({ identity: { column: identityColumn, reference: 'foreign-request-token', include: false } },
    { authorized: true, references: new Map() }), /SQL_SEMANTIC_IDENTITY_REFERENCE_INVALID/);
  assert.throws(() => compile({ identity: { column: identityColumn, reference: '⟦VALUE:STRING:request-token⟧', include: false } },
    { authorized: false, references: new Map([['⟦VALUE:STRING:request-token⟧', { id }]]) }), /SQL_SEMANTIC_PLAN_INVALID/);
});

test('positive-value filtering remains a bound aggregate condition for lowest rankings', async () => {
  const result = compile({
    dimensions: [], identity: { column: identityColumn, reference: null, include: true },
    top: 1, direction: 'asc', withTies: true, having: { operator: '>', value: '0' },
  }, { authorized: true, references: new Map() });
  assert.match(result.sql, /HAVING SUM\(s0\."total_fm_hours"\) > \$1::numeric/);
  assert.deepEqual(result.parameters, ['0', '1']);
  await validateAtomicSql(result.sql, result.parameters, schema, relationships, {
    column: identityColumn, outputAlias: 'personnel_ref', include: true, ids: [],
  });
});
