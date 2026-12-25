import assert from 'node:assert/strict';
import test from 'node:test';
import { PGlite } from '@electric-sql/pglite';
import { ATOMIC_SQL_SCHEMA as schema } from '../src/agent/semantic/atomic-sql-business-context.js';
import { compileSemanticQueryPlan, semanticQueryPlanSchema } from '../src/agent/semantic/semantic-query-plan.js';
import { getApprovedSqlRelationships, validateAtomicSql, type SqlIdentityAuthorization } from '../src/agent/semantic/sql-query-validator.js';

const first = '11111111-1111-4111-8111-111111111111';
const second = '22222222-2222-4222-8222-222222222222';
const fact = 'public.fm_monthly_records';
const people = 'public.personnel';
const relationships = getApprovedSqlRelationships();
const context = { authorized: true, references: new Map([['first', { id: first }], ['second', { id: second }]]) };
const grant = (source: string, column: string, ids: string[], include = false): SqlIdentityAuthorization =>
  ({ source, column, ids, include, outputAlias: 'personnel_ref', requestId: 'request-1', tenantId: 'tenant-1', userId: 'user-1' });
const period = (month: string) => [{ column: fact + '.year', operator: '=', value: '2026' }, { column: fact + '.month', operator: '=', value: month }];
const compile = (plan: unknown) => compileSemanticQueryPlan(semanticQueryPlanSchema.parse(plan), schema, relationships, 100, context);
const base = { source: fact, dimensions: [], measure: { operation: 'sum', column: fact + '.total_fm_hours' }, filters: period('11'), top: null,
  identity: { column: fact + '.personnel_id', reference: 'first', include: false } };
const lookup = { source: people, dimensions: [people + '.department'], measure: { operation: 'lookup', column: null }, filters: [], top: null,
  identity: { column: people + '.id', reference: 'first', include: false } };

test('compiled identity predicates execute when PostgreSQL receives text parameters, as with Prisma', async () => {
  const db = new PGlite();
  try {
    await db.exec(`
      CREATE TABLE public.personnel(id uuid PRIMARY KEY, department text);
      CREATE TABLE public.fm_monthly_records(personnel_id uuid, year integer, month integer, total_fm_hours numeric);
      INSERT INTO personnel VALUES ('${first}','PLANLAMA'), ('${second}','KALITE');
      INSERT INTO fm_monthly_records VALUES ('${first}',2026,10,20), ('${first}',2026,11,99), ('${second}',2026,11,88);
    `);
    const cases = [
      { plan: base, auth: grant(fact, fact + '.personnel_id', [first]), verify: (rows: any[]) => assert.equal(Number(rows[0].measure_value), 99) },
      { plan: { ...base, filters: [], periodComparison: { firstLabel: 'October', firstFilters: period('10'),
        secondLabel: 'November', secondFilters: period('11') } }, auth: grant(fact, fact + '.personnel_id', [first]),
        verify: (rows: any[]) => { assert.equal(Number(rows[0].first_period_value), 20); assert.equal(Number(rows[0].second_period_value), 99); assert.equal(Number(rows[0].difference), 79); } },
      { plan: lookup, auth: grant(people, people + '.id', [first]), verify: (rows: any[]) => assert.deepEqual(rows, [{ dimension_1_department: 'PLANLAMA' }]) },
      { plan: { ...lookup, identity: { column: people + '.id', reference: null, include: true, references: ['first', 'second'] } },
        auth: grant(people, people + '.id', [first, second], true), verify: (rows: any[]) => assert.deepEqual(new Set(rows.map(r => r.dimension_1_department)), new Set(['PLANLAMA', 'KALITE'])) },
    ];
    for (const [index, { plan, auth, verify }] of cases.entries()) {
      const candidate = compile(plan);
      const result = await validateAtomicSql(candidate.sql, candidate.parameters, schema, relationships, auth);
      const types = result.parameters.map(() => 'text').join(', ');
      // PREPARE fixes the input OIDs to text instead of allowing PostgreSQL to infer uuid.
      // This reproduces the actual uuid = text error from Prisma on a synthetic database.
      await assert.rejects(db.exec(`PREPARE legacy_${index}(${types}) AS ${result.sql.replace(/::uuid/g, '')}`), { code: '42883' });
      await db.exec(`PREPARE fixed_${index}(${types}) AS ${result.sql}`);
      const literals = result.parameters.map(value => "'" + String(value).replaceAll("'", "''") + "'").join(', ');
      verify((await db.query(`EXECUTE fixed_${index}(${literals})`)).rows);
      await assert.rejects(validateAtomicSql(candidate.sql, candidate.parameters, schema, relationships), auth.include ? /SQL_PROTECTED_COLUMN_PROJECTION/ : /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
      await assert.rejects(validateAtomicSql(candidate.sql, candidate.parameters, schema, relationships, { ...auth, ids: [] }), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
    }
  } finally { await db.close(); }
});

test('UUID casts remain unavailable outside an authorized direct identity binding', async () => {
  const auth = grant(people, people + '.id', [first]);
  const validate = (sql: string, parameters = [first], authorization = auth) => validateAtomicSql(sql, parameters, schema, relationships, authorization);
  const candidate = compile(lookup);
  await assert.rejects(validate(candidate.sql, [second]), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
  await assert.rejects(validate(candidate.sql, ['invalid'], { ...auth, ids: ['invalid'] }), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
  for (const sql of [
    'SELECT $1::uuid AS exposed FROM public.personnel p LIMIT 1',
    'SELECT p.department AS department FROM public.personnel p WHERE p.department = $1::uuid LIMIT 1',
    'SELECT p.department AS department FROM public.personnel p WHERE p.id = ($1::text)::uuid LIMIT 1',
    'SELECT p.department AS department FROM public.personnel p WHERE p.id = $1::uuid OR p.department = $2::text LIMIT 1',
    'SELECT $1::uuid AS exposed FROM public.personnel p WHERE p.id = $1::uuid LIMIT 1',
  ]) await assert.rejects(validate(sql, sql.includes('$2') ? [first, 'PLANLAMA'] : [first]), /SQL_(CAST_NOT_ALLOWED|PERSONAL_FILTER_NOT_ALLOWED)/);
});
