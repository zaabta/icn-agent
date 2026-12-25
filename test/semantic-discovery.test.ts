import assert from 'node:assert/strict';
import test from 'node:test';
import { PGlite } from '@electric-sql/pglite';
import { compileSemanticQueryPlan, semanticQueryPlanSchema } from '../src/agent/semantic/semantic-query-plan.js';
import { validateAtomicSql } from '../src/agent/semantic/sql-query-validator.js';
import { ATOMIC_SQL_SCHEMA } from '../src/agent/semantic/atomic-sql-business-context.js';

const source = 'report_assistant.reports';
const measure = { operation: 'discover', column: null };
const compile = (columns: string[], extra = {}, cap = 100) => compileSemanticQueryPlan(
  semanticQueryPlanSchema.parse({ source, dimensions: columns.map(c => source + '.' + c),
    measure, filters: [], top: null, ...extra }), ATOMIC_SQL_SCHEMA, [], cap);

test('discovery rejects protected, unknown, numeric measure and incompatible dimensions and expressions', () => {
  for (const columns of [[], ['id'], ['unknown'], ['manhour'], ['company', 'company'], ['lower(company)']])
    assert.throws(() => compile(columns));
  for (const extra of [{ top: 2 }, { measure: { ...measure, calendar: 'year' } },
    { measure: { ...measure, column: source + '.company' } }, { having: { operator: '>', value: '0' } }])
    assert.throws(() => compile(['company'], extra));
});

test('validated discovery executes distinct nullable tuples, empty scopes, caps and chronological date parts', async () => {
  const db = new PGlite();
  try {
    await db.exec(`create schema report_assistant;
      create table report_assistant.reports(company text, shift text, report_date date);
      insert into report_assistant.reports values ('B','x','2026-11-01'), ('B','x','2026-11-02'),
        ('A','y','2025-12-01'),(null,'x',null)`);
    const run = async (plan: ReturnType<typeof compile>) => {
      assert.equal(plan.operation.kind, 'discovery');
      const checked = await validateAtomicSql(plan.sql, plan.parameters, ATOMIC_SQL_SCHEMA, []);
      return (await db.query<Record<string, unknown>>(checked.sql, checked.parameters)).rows.map(r => Object.values(r));
    };
    assert.deepEqual(await run(compile(['company','shift'])), [['A','y'],['B','x'],[null,'x']]);
    assert.deepEqual(await run(compile(['company'], {}, 1)), [['A']]);
    assert.deepEqual(await run(compile(['company'], { filters: [{column: source+'.shift', operator:'=', value:'z'}] })), []);
    assert.deepEqual(await run(compile(['report_date'], { measure: { ...measure, calendar:'year_month' } })),
      [[2025,12],[2026,11],[null,null]]);
  } finally { await db.close(); }
});
