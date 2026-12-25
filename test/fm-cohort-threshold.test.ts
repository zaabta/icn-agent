import assert from 'node:assert/strict';
import test from 'node:test';
import { PGlite } from '@electric-sql/pglite';
import { ATOMIC_SQL_SCHEMA as schema } from '../src/agent/semantic/atomic-sql-business-context.js';
import { compileSemanticQueryPlan, resolveCohortOrganization, semanticQueryPlanSchema, type SemanticQueryPlan } from '../src/agent/semantic/semantic-query-plan.js';
import { getApprovedSqlRelationships, validateAtomicSql } from '../src/agent/semantic/sql-query-validator.js';
import { runAtomicSqlQuestion } from '../src/agent/semantic/atomic-sql-agent.js';
import { createPrivacyGateway } from '../src/privacy/privacy-gateway.js';
import { renderVerifiedScalar } from '../src/agent/semantic/result-renderer.js';

const source = 'public.fm_monthly_records';
const relationships = getApprovedSqlRelationships();
const key = source + '.personnel_id';
const dept = 'REAKTÖR 2 PROJE MÜDÜRLÜĞÜ';
const division = 'REAKTÖR 2';
const base = semanticQueryPlanSchema.parse({
  source, dimensions: [], measure: { operation: 'sum', column: source + '.total_fm_hours' },
  filters: [{ column: source + '.year', operator: '=', value: '2026' }, { column: source + '.month', operator: '=', value: '11' }],
  top: null, cohort: { key }, having: { operator: '>', value: '50' },
});
const org = (label: string, level: 'department' | 'division' | 'unspecified' = 'department', scope: 'monthly' | 'master' = 'monthly'): SemanticQueryPlan =>
  ({ ...base, cohort: { key, organization: { label, level, scope } } });
const compile = (plan: SemanticQueryPlan) => compileSemanticQueryPlan(plan, schema, relationships, 100);

test('cohort semantic plan resolves monthly/master scopes, counts distinct qualifying totals and preserves empty versus zero', async () => {
  const db = new PGlite();
  try {
    await db.exec(`
      CREATE TABLE public.fm_monthly_records(personnel_id uuid, year integer, month integer, total_fm_hours numeric,
        department_name text, division_name text, master_department_name text, master_division_name text);
      INSERT INTO fm_monthly_records VALUES
        ('11111111-1111-4111-8111-111111111111',2026,11,30,'${dept}','${division}','${dept}','${division}'),
        ('11111111-1111-4111-8111-111111111111',2026,11,25,'${dept}','${division}','${dept}','${division}'),
        ('22222222-2222-4222-8222-222222222222',2026,11,50,'${dept}','${division}','${dept}','${division}'),
        ('33333333-3333-4333-8333-333333333333',2026,11,70,'OTHER','OTHER','${dept}','${division}'),
        ('44444444-4444-4444-8444-444444444444',2026,11,15,'LOW','LOW','LOW','LOW'),
        ('55555555-5555-4555-8555-555555555555',2026,10,99,'${dept}','${division}','${dept}','${division}'),
        ('66666666-6666-4666-8666-666666666666',2026,11,NULL,'NULL DEPT','NULL DIV','NULL DEPT','NULL DIV'),
        (NULL,2026,11,99,'${dept}','${division}','${dept}','${division}');
    `);
    let calls = 0;
    const execute = async (sql: string, parameters: string[]) => {
      calls++;
      const validated = await validateAtomicSql(sql, parameters, schema, relationships);
      const rows = (await db.query<Record<string, unknown>>(validated.sql, validated.parameters)).rows.map(row =>
        Object.fromEntries(Object.entries(row).map(([k, v]) => [k, typeof v === 'bigint' ? String(v) : v])));
      return { rows, columns: validated.columns, rowCount: rows.length, limitReached: rows.length >= validated.limit,
        hasOrdering: validated.hasOrdering, resultStructure: validated.resultStructure };
    };
    const load = async (column: string, filters: SemanticQueryPlan['filters']) => {
      const probe = compile({ source, dimensions: [column], measure: { operation: 'count', column: null }, filters, top: null });
      return execute(probe.sql, probe.parameters);
    };
    for (const [plan, expected] of [
      [org('reaktör 2 proje müdürlüğü'), 1],
      [semanticQueryPlanSchema.parse({ ...base, cohort: { key, organization: { label: dept, level: 'department' } } }), 1],
      [org('reaktör2', 'unspecified'), 1],
      [org(dept, 'department', 'master'), 2],
      [org('LOW'), 0],
      [org('NULL DEPT'), null],
      [{ ...base, having: { operator: '>=', value: '50' } }, 3],
    ] as const) {
      const resolved = await resolveCohortOrganization(plan as SemanticQueryPlan, load);
      const candidate = compile(resolved);
      const result = await execute(candidate.sql, candidate.parameters);
      assert.deepEqual(result.columns.map(c => c.name), ['personnel_count']);
      if (expected === null) assert.equal(result.rows.length, 0);
      else assert.equal(Number(result.rows[0]?.personnel_count), expected);
      assert.doesNotMatch(JSON.stringify(result.rows), /11111111|cohort_key/);
    }
    await assert.rejects(resolveCohortOrganization(org('MISSING'), load), /SQL_SEMANTIC_PLAN_INVALID/);
    await assert.rejects(resolveCohortOrganization(org('LOW', 'unspecified'), load), /SQL_SEMANTIC_PLAN_INVALID/);
    await assert.rejects(resolveCohortOrganization(org(dept), async () => ({ rows: [], rowCount: 0, limitReached: true })), /SQL_SEMANTIC_PLAN_INVALID/);
    await assert.rejects(resolveCohortOrganization({ ...base, filters: [...base.filters, { column: source + '.master_department_name', operator: '=', value: dept }] }, load), /SQL_SEMANTIC_PLAN_INVALID/);
    assert.throws(() => compile({ ...base, cohort: { key: source + '.id' } }), /SQL_SEMANTIC_PLAN_INVALID/);
    assert.throws(() => compile({ ...base, identity: { column: key, reference: null, include: true } }), /SQL_SEMANTIC_PLAN_INVALID/);
    assert.throws(() => compile({ ...base, filters: [...base.filters, { column: base.measure.column!, operator: '>', value: '50' }] }), /SQL_SEMANTIC_PLAN_INVALID/);
    assert.throws(() => compile(org(dept)), /SQL_SEMANTIC_PLAN_INVALID/);

    const flag = process.env.ICN_SEMANTIC_PLAN_ENABLED;
    process.env.ICN_SEMANTIC_PLAN_ENABLED = 'true';
    try {
      let plans = 0, reviews = 0;
      const question = 'REAKTÖR 2, Kasım 2026, kaç kişi 50 saat fazla mesaiyi geçti?';
      const before = calls;
      const result = await runAtomicSqlQuestion({
        service: { getSchemaCatalog: () => schema, getRelationships: () => relationships, execute } as any,
        principal: { tenantId: 'test', userId: 'test', authMethod: 'jwt' }, question, history: [],
        requestId: 'threshold-test', signal: new AbortController().signal, privacy: createPrivacyGateway(),
        runtime: { provider: 'openai', model: 'offline', apiKey: 'test' } as any,
        model: { withStructuredOutput: (shape: any) => ({ invoke: async (messages: unknown[]) => {
          assert.doesNotMatch(JSON.stringify(messages), /11111111-1111-4111-8111-111111111111/);
          if (shape.shape.planJson) { plans++; return { parsed: { planJson: JSON.stringify(org('reaktör2', 'unspecified')) } }; }
          if (shape.shape.resultScope) {
            reviews++;
            const payload = JSON.stringify(messages);
            assert.match(payload, /unique_normalized_label/);
            assert.match(payload, /after entity aggregation/);
            assert.match(payload, /no rows without eligible population/);
            assert.match(payload, /noMatches/);
            return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } }; }
          throw new Error('RAW_SQL_FALLBACK_NOT_EXPECTED');
        } }) },
      });
      assert.equal(Number(result.rows[0]?.personnel_count), 1);
      assert.equal(plans, 1); assert.equal(reviews, 1); assert.equal(calls - before, 3);
      const answer = renderVerifiedScalar({ raw: result, protectedResult: result, fields: [], authorized: true,
        presentation: { locale: 'tr' }, restore: value => value });
      assert.match(answer ?? '', /Personel Sayısı/i);
    } finally {
      if (flag === undefined) delete process.env.ICN_SEMANTIC_PLAN_ENABLED;
      else process.env.ICN_SEMANTIC_PLAN_ENABLED = flag;
    }
  } finally { await db.close(); }
});
