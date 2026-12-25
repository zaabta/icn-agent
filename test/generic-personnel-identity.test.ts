import assert from 'node:assert/strict';
import test from 'node:test';
import { createPrivacyGateway } from '../src/privacy/privacy-gateway.js';
import { ATOMIC_SQL_SCHEMA } from '../src/agent/semantic/atomic-sql-business-context.js';
import { runAtomicSqlQuestion } from '../src/agent/semantic/atomic-sql-agent.js';
import { resolveLocalPersonnelNames } from '../src/agent/semantic/local-personnel-identity.js';
import { getApprovedSqlRelationships } from '../src/agent/semantic/sql-query-validator.js';
import { AtomicSqlAnalyticsService } from '../src/agent/semantic/atomic-sql-analytics.service.js';

const personName = 'Omar Yılmaz';
const personId = '11111111-1111-4111-8111-111111111111';
const runtime = { provider: 'openai', model: 'identity-test', apiKey: 'test' } as any;
const previousSemanticPlanFlag = process.env.ICN_SEMANTIC_PLAN_ENABLED;
process.env.ICN_SEMANTIC_PLAN_ENABLED = 'true';
test.after(() => {
  if (previousSemanticPlanFlag === undefined) delete process.env.ICN_SEMANTIC_PLAN_ENABLED;
  else process.env.ICN_SEMANTIC_PLAN_ENABLED = previousSemanticPlanFlag;
});

function modelFor(plan: (reference: string | undefined) => unknown, resultScope: 'all_matching' | 'requested_top_n' = 'all_matching', getReference: () => string | undefined = () => undefined) {
  const payloads: string[] = [];
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async (messages: unknown[]) => {
      const payload = JSON.stringify(messages);
      payloads.push(payload);
      if (schema.shape?.planJson) {
        const reference = getReference() ?? payload.match(/⟦VALUE:STRING:[^⟧]+⟧/)?.[0];
        const value = plan(reference);
        return { parsed: { planJson: JSON.stringify(value) } };
      }
      if (schema.shape?.resultScope) return { parsed: { decision: 'accept', resultScope, issueCodes: [], repairGuidance: null } };
      throw new Error('SQL_GENERATION_SHOULD_NOT_RUN');
    } }),
  };
  return { model, payloads };
}

function planWithIdentity(reference: string | undefined, include: boolean) {
  return {
    source: 'public.fm_monthly_records',
    dimensions: [],
    measure: { operation: 'sum', column: 'public.fm_monthly_records.total_fm_hours' },
    filters: [{ column: 'public.fm_monthly_records.year', operator: '=', value: '2026' }],
    top: null,
    identity: { column: 'public.fm_monthly_records.personnel_id', reference: include ? null : reference, include },
  };
}

function service(execute: (identity?: unknown) => unknown, resolution: unknown = { status: 'exact', person: { id: personId, name: personName } }, authorized = true) {
  return {
    getSchemaCatalog: () => ATOMIC_SQL_SCHEMA,
    getRelationships: () => getApprovedSqlRelationships(),
    resolvePersonnelIdentity: async () => resolution,
    canUsePersonnelIdentity: () => authorized,
    authorizePersonnelIdentity: async (input: { column: string; source: string; include: boolean; name?: string; principal: { tenantId: string; userId: string } }) => {
      if (!authorized) throw new Error('SQL_SEMANTIC_IDENTITY_UNAUTHORIZED');
      if (input.source !== 'public.fm_monthly_records' || input.column !== 'public.fm_monthly_records.personnel_id') return undefined;
      if (input.include) return Object.freeze({ ...input, tenantId: input.principal.tenantId, userId: input.principal.userId, outputAlias: 'personnel_ref', ids: Object.freeze([]), requestId: 'generic-identity-test' });
      if (resolution.status !== 'exact' || !input.name) return undefined;
      return Object.freeze({ ...input, tenantId: input.principal.tenantId, userId: input.principal.userId, outputAlias: 'personnel_ref', ids: Object.freeze([personId]), requestId: 'generic-identity-test' });
    },
    execute: async (_sql: string, _parameters: unknown[], _signal: AbortSignal, _timeout: number, identity: unknown) => execute(identity),
  } as any;
}

function run(input: {
  plan: (reference: string | undefined) => unknown;
  service: any;
  privacy?: ReturnType<typeof createPrivacyGateway>;
  authorize?: boolean;
  resultScope?: 'all_matching' | 'requested_top_n';
  question?: string;
}) {
  const privacy = input.privacy ?? createPrivacyGateway();
  let identityReference: string | undefined;
  identityReference = privacy.protectIdentityText(input.question ?? `${personName.toLocaleLowerCase('tr')} 2026 yılında kaç saat fazla mesai yaptı?`)
    .match(/⟦VALUE:STRING:[^⟧]+⟧/)?.[0];
  const { model, payloads } = modelFor(input.plan, input.resultScope, () => identityReference);
  return {
    payloads,
    privacy,
    promise: runAtomicSqlQuestion({
      principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
      service: input.service,
      question: input.question ?? `${personName.toLocaleLowerCase('tr')} 2026 yılında kaç saat fazla mesai yaptı?`,
      originalRequest: input.question ?? `${personName.toLocaleLowerCase('tr')} 2026 yılında kaç saat fazla mesai yaptı?`,
      history: [], runtime, requestId: 'generic-identity-test', signal: new AbortController().signal,
      privacy, model,
    }),
  };
}

test('generic semantic plan filters an opaque authorized identity and keeps its value out of every model payload', async () => {
  let executions = 0;
  let executionIdentity: any;
  const attempt = run({
    plan: reference => planWithIdentity(reference, false),
    service: service(identity => {
      executions++;
      executionIdentity = identity;
      return { columns: [{ name: 'hours', type: 'number' }], rows: [{ hours: '42' }], rowCount: 1, provenance: { executionId: 'safe-test' } };
    }),
  });
  const result = await attempt.promise;
  assert.equal(executions, 1);
  assert.deepEqual(executionIdentity.ids, [personId]);
  assert.match(attempt.payloads.at(-1)!, /bound_single/);
  assert.deepEqual(result.rows, [{ hours: '42' }]);
  assert.ok(attempt.payloads.every(payload => !payload.includes(personName) && !payload.includes(personId)));
});

test('generic identity ranking enriches rows locally and masks display names before they leave the SQL tool', async () => {
  let executionIdentity: any;
  const attempt = run({
    question: 'Rank personnel by overtime hours.',
    plan: () => ({
      source: 'public.fm_monthly_records', dimensions: [],
      measure: { operation: 'sum', column: 'public.fm_monthly_records.total_fm_hours' }, filters: [],
      top: 1, direction: 'desc', withTies: true,
      identity: { column: 'public.fm_monthly_records.personnel_id', reference: null, include: true },
    }),
    resultScope: 'requested_top_n',
    service: service(identity => {
      executionIdentity = identity;
      return {
        columns: [{ name: 'personnel_ref', type: 'string', classification: 'PERSONAL' }, { name: 'measure_value', type: 'number' }],
        rows: [{ personnel_ref: personName, measure_value: '42' }, { personnel_ref: 'Another Person', measure_value: '41' }],
        rowCount: 2, provenance: { executionId: 'preserved' },
      };
    }),
  });
  const result = await attempt.promise;
  assert.equal(executionIdentity.include, true);
  const review = attempt.payloads.at(-1)!;
  assert.match(review, /compiledOperation/);
  assert.match(review, /local after execution/);
  assert.match(review, /cutoffParameter/);
  assert.doesNotMatch(review, /bound_single/);
  assert.equal(result.rows.length, 2);
  assert.equal(result.rowCount, 2);
  assert.deepEqual(result.provenance, { executionId: 'preserved' });
  assert.equal(result.rows[0]!.measure_value, '42');
  assert.doesNotMatch(JSON.stringify(result.rows), new RegExp(personName));
  assert.equal(attempt.privacy.restoreForAnswer(result.rows[0]!.personnel_ref), personName);
  assert.ok(attempt.payloads.every(payload => !payload.includes(personName)));
});

test('ambiguous, unresolved, and unauthorized identity plans fail closed without database execution', async () => {
  for (const [resolution, authorized, expected] of [
    [{ status: 'ambiguous' }, true, 'SQL_SEMANTIC_IDENTITY_REFERENCE_INVALID'],
    [{ status: 'missing' }, true, 'SQL_SEMANTIC_IDENTITY_REFERENCE_INVALID'],
    [{ status: 'exact', person: { id: personId, name: personName } }, false, 'SQL_SEMANTIC_IDENTITY_UNAUTHORIZED'],
  ] as const) {
    let executions = 0;
    const attempt = run({
      plan: reference => planWithIdentity(reference, false),
      authorize: authorized,
      service: service(() => { executions++; return {}; }, resolution, authorized),
    });
    await assert.rejects(attempt.promise, new RegExp(expected));
    assert.equal(executions, 0);
    assert.ok(attempt.payloads.every(payload => !payload.includes(personName) && !payload.includes(personId)));
  }
});

test('multiple detected identities fail closed instead of choosing one or broadening the query', async () => {
  let executions = 0;
  const attempt = run({
    question: 'Compare omar yılmaz and ahmet yıLmaz overtime.',
    plan: reference => planWithIdentity(reference, false),
    service: service(() => { executions++; return {}; }),
  });
  await assert.rejects(attempt.promise, /SQL_SEMANTIC_IDENTITY_AMBIGUOUS/);
  assert.equal(executions, 0);
  assert.equal(attempt.payloads.length, 0);
});

test('identity references are request scoped and cannot be replayed in another request', () => {
  const first = createPrivacyGateway();
  const second = createPrivacyGateway();
  const firstRef = first.protectIdentity(personName);
  const secondRef = second.protectIdentity(personName);
  assert.notEqual(firstRef, secondRef);
});

test('local display-name enrichment binds and deduplicates identity keys', async () => {
  let values: unknown[] = [];
  const names = await resolveLocalPersonnelNames({
    $queryRaw: async () => [],
    $queryRawUnsafe: async (_sql: string, ...bound: unknown[]) => {
      values = bound;
      return [{ id: personId, name: personName }];
    },
  }, [personId, personId]);
  assert.deepEqual(values, [[personId]]);
  assert.equal(names.get(personId), personName);
});

test('the SQL service rejects forged and replayed identity authorization objects', async () => {
  const service = new AtomicSqlAnalyticsService() as any;
  Object.assign(service, { ready: true, prisma: {}, catalog: ATOMIC_SQL_SCHEMA, relationships: getApprovedSqlRelationships() });
  const principal = { userId: 'user-test', tenantId: 'tenant-test', authMethod: 'jwt' as const };
  const forged = { column: 'public.fm_monthly_records.personnel_id', outputAlias: 'personnel_ref', include: true,
    ids: [], requestId: 'request-a', tenantId: principal.tenantId, userId: principal.userId, source: 'public.fm_monthly_records' };
  await assert.rejects(service.execute('SELECT count(*) AS n FROM public.daily_reports d LIMIT 1', [], undefined, undefined,
    forged, { principal, requestId: 'request-a' }), /SQL_SEMANTIC_IDENTITY_AUTHORIZATION_INVALID/);
});

test('a genuine identity grant is bound to the requesting user, tenant, source, and request', async () => {
  const previousTenant = process.env.ICN_PERSONNEL_FM_TENANT_ID;
  process.env.ICN_PERSONNEL_FM_TENANT_ID = 'tenant-test';
  try {
    const service = new AtomicSqlAnalyticsService() as any;
    Object.assign(service, { ready: true, prisma: {}, catalog: ATOMIC_SQL_SCHEMA, relationships: getApprovedSqlRelationships() });
    service.resolvePersonnelIdentity = async () => ({ status: 'exact', person: { id: personId, name: personName } });
    const principal = { userId: 'user-test', tenantId: 'tenant-test', authMethod: 'jwt' as const };
    const identity = await service.authorizePersonnelIdentity({ principal, requestId: 'request-a',
      source: 'public.fm_monthly_records', column: 'public.fm_monthly_records.personnel_id', include: false, name: personName });
    assert.ok(identity);
    for (const authorization of [
      { principal, requestId: 'request-b' },
      { principal: { ...principal, userId: 'other-user' }, requestId: 'request-a' },
      { principal: { ...principal, tenantId: 'other-tenant' }, requestId: 'request-a' },
    ]) await assert.rejects(service.execute('SELECT count(*) AS n FROM public.daily_reports d LIMIT 1', [], undefined, undefined,
      identity, authorization), /SQL_SEMANTIC_IDENTITY_AUTHORIZATION_INVALID/);
  } finally {
    if (previousTenant === undefined) delete process.env.ICN_PERSONNEL_FM_TENANT_ID;
    else process.env.ICN_PERSONNEL_FM_TENANT_ID = previousTenant;
  }
});

test('existing identity policy does not impose an administrator-only restriction', async () => {
  const previousTenant = process.env.ICN_PERSONNEL_FM_TENANT_ID;
  process.env.ICN_PERSONNEL_FM_TENANT_ID = 'tenant-test';
  try {
    const service = new AtomicSqlAnalyticsService() as any;
    Object.assign(service, { ready: true, prisma: {},
      catalog: ATOMIC_SQL_SCHEMA, relationships: getApprovedSqlRelationships() });
    for (const role of [undefined, 'MEMBER', 'TENANT_ADMIN', 'SUPER_ADMIN', 'READ_ONLY']) {
      const principal = { userId: 'user-test', tenantId: 'tenant-test', authMethod: 'jwt' as const, role } as any;
      assert.equal(service.canUsePersonnelIdentity(principal), true);
      assert.ok(await service.authorizePersonnelIdentity({ principal, requestId: `request-${role ?? 'none'}`,
        source: 'public.fm_monthly_records', column: 'public.fm_monthly_records.personnel_id', include: true }));
    }
  } finally {
    if (previousTenant === undefined) delete process.env.ICN_PERSONNEL_FM_TENANT_ID;
    else process.env.ICN_PERSONNEL_FM_TENANT_ID = previousTenant;
  }
});

test('identity authorization never queries membership data through either Prisma client', async () => {
  const previousTenant = process.env.ICN_PERSONNEL_FM_TENANT_ID;
  process.env.ICN_PERSONNEL_FM_TENANT_ID = 'tenant-test';
  let analyticsMembershipLookups = 0;
  const service = new AtomicSqlAnalyticsService() as any;
  Object.assign(service, { ready: true, prisma: { membership: { findUnique: async () => {
    analyticsMembershipLookups++;
    throw Object.assign(new Error('membership table should not be queried'), { code: 'P2021' });
  } } }, catalog: ATOMIC_SQL_SCHEMA, relationships: getApprovedSqlRelationships() });
  try {
    const grant = await service.authorizePersonnelIdentity({ principal: { userId: 'user-test', tenantId: 'tenant-test', authMethod: 'jwt' },
      requestId: 'request-a', source: 'public.fm_monthly_records', column: 'public.fm_monthly_records.personnel_id', include: true });
    assert.ok(grant);
    assert.equal(analyticsMembershipLookups, 0);
  } finally {
    if (previousTenant === undefined) delete process.env.ICN_PERSONNEL_FM_TENANT_ID;
    else process.env.ICN_PERSONNEL_FM_TENANT_ID = previousTenant;
  }
});

test('an authorized compiled ranking with the wrong direction still requires independent approval', async () => {
  let reviews = 0;
  let executions = 0;
  await assert.rejects(runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: service(() => { executions++; }),
    question: 'Show the highest overtime total for 2026.',
    originalRequest: 'Who worked the most overtime in 2026?',
    history: [], runtime, requestId: 'generic-identity-test', signal: new AbortController().signal,
    privacy: createPrivacyGateway(),
    model: { withStructuredOutput: () => ({ invoke: async (messages: unknown[]) => {
      if (!JSON.stringify(messages).includes('compiledOperation')) return { parsed: {
        planJson: JSON.stringify({ ...planWithIdentity(undefined, true), top: 1, direction: 'asc' }),
      } };
      reviews++;
      const payload = JSON.stringify(messages);
      assert.match(payload, /most overtime/);
      assert.match(payload, /ASC/);
      assert.match(payload, /local after execution/);
      return { parsed: { decision: 'reject', resultScope: 'unknown', issueCodes: ['wrong_direction'], repairGuidance: null } };
    } }) },
  }), /SQL_SEMANTIC_IDENTITY_PLAN_REQUIRED/);
  assert.equal(reviews, 1);
  assert.equal(executions, 0);
});

test('semantic repair recompiles, reauthorizes and reviews a corrected ranking once', async () => {
  let plans = 0, reviews = 0, executions = 0;
  const result = await runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: service(identity => {
      assert.ok(identity);
      executions++;
      return { rows: [], columns: [], rowCount: 0 };
    }),
    question: 'Who worked the most overtime in 2026?', history: [], runtime,
    requestId: 'generic-identity-test', signal: new AbortController().signal, privacy: createPrivacyGateway(),
    model: { withStructuredOutput: () => ({ invoke: async (messages: unknown[]) => {
      const payload = JSON.stringify(messages);
      assert.doesNotMatch(payload, new RegExp(personId));
      assert.match(payload, /most overtime/);
      if (!payload.includes('compiledOperation')) {
        plans++;
        if (plans === 2) assert.match(payload, /wrong_direction/);
        return { parsed: { planJson: JSON.stringify({ ...planWithIdentity(undefined, true),
          top: 1, direction: plans === 1 ? 'asc' : 'desc' }) } };
      }
      reviews++;
      assert.match(payload, reviews === 1 ? /ASC/ : /DESC/);
      return { parsed: { decision: reviews === 1 ? 'reject' : 'accept', resultScope: 'requested_top_n',
        issueCodes: reviews === 1 ? ['wrong_direction'] : [], repairGuidance: null } };
    } }) },
  });
  assert.deepEqual([plans, reviews, executions, result.rowCount], [2, 2, 1, 0]);
});

test('compiler repair preserves scope and stops on duplicates, scope drift or protected columns', async () => {
  const base = planWithIdentity(undefined, true);
  const question = 'List personnel totals for 2026';
  for (const scenario of ['valid', 'repeat', 'drift', 'protected', 'unsupported', 'schema']) {
    let plans = 0, executions = 0;
    const attempt = run({ question, service: service(() => {
      executions++;
      return { rows: [], columns: [], rowCount: 0 };
    }), plan: () => {
      plans++;
      if (scenario === 'protected') return { ...base, dimensions: [base.identity.column] };
      if (scenario === 'unsupported') return { ...base, top: 1, periodComparison: {
        firstLabel: 'A', secondLabel: 'B', firstFilters: base.filters, secondFilters: base.filters,
      } };
      if (scenario === 'schema' && plans === 1) return { ...base, top: 'invalid' };
      if (plans === 1 || scenario === 'repeat') return { ...base, direction: 'desc' };
      return scenario === 'drift' ? { ...base, filters: [] } : base;
    } });
    const success = scenario === 'valid' || scenario === 'schema';
    if (success) await attempt.promise;
    else await assert.rejects(attempt.promise, /SQL_SEMANTIC_(IDENTITY_PLAN_REQUIRED|PLAN_INVALID)/);
    assert.equal(plans, ['protected', 'unsupported'].includes(scenario) ? 1 : 2, scenario);
    assert.equal(executions, success ? 1 : 0, scenario);
    if (scenario === 'valid') assert.match(attempt.payloads[1]!, /compiler/);
  }
});

test('repair can remove a redundant row threshold but cannot change its bound or the period', async () => {
  const { source, measure, filters, identity } = planWithIdentity(undefined, true);
  for (const change of ['none', 'threshold', 'period']) {
    let plans = 0, executions = 0;
    const attempt = run({
      question: 'How many people worked more than 50 overtime hours in 2026?',
      service: service(() => {
        executions++;
        return { columns: [{ name: 'personnel_count', type: 'integer' }], rows: [{ personnel_count: 0 }], rowCount: 1 };
      }),
      plan: () => {
        plans++;
        return { source, dimensions: [], measure, top: null, cohort: { key: identity.column },
          having: { operator: '>', value: plans === 2 && change === 'threshold' ? '60' : '50' },
          filters: plans === 1 ? [...filters, { column: measure.column, operator: '>', value: '50' }]
            : change === 'period' ? [] : filters };
      },
    });
    if (change === 'none') assert.equal((await attempt.promise).rows[0]?.personnel_count, 0);
    else await assert.rejects(attempt.promise, /SQL_SEMANTIC_PLAN_INVALID/);
    assert.equal(plans, 2);
    assert.equal(executions, change === 'none' ? 1 : 0);
  }
});

test('mixed security rejection, cancellation and exhausted model budget never run a repair call', async () => {
  for (const scenario of ['security', 'cancel', 'budget']) {
    let plans = 0, reviews = 0, executions = 0, calls = 0;
    const controller = new AbortController();
    await assert.rejects(runAtomicSqlQuestion({
      principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
      service: service(() => { executions++; }),
      question: 'Who worked the most overtime in 2026?', history: [], runtime,
      requestId: 'generic-identity-test', signal: controller.signal, privacy: createPrivacyGateway(),
      consumeLlmCall: () => { if (++calls > 2 && scenario === 'budget') throw new Error('MODEL_BUDGET_EXHAUSTED'); },
      model: { withStructuredOutput: () => ({ invoke: async (messages: unknown[]) => {
        if (!JSON.stringify(messages).includes('compiledOperation')) {
          plans++;
          return { parsed: { planJson: JSON.stringify({ ...planWithIdentity(undefined, true), top: 1, direction: 'asc' }) } };
        }
        reviews++;
        if (scenario === 'cancel') controller.abort();
        return { parsed: { decision: 'reject', resultScope: 'unknown',
          issueCodes: scenario === 'security' ? ['wrong_direction', 'unauthorized_identity'] : ['wrong_direction'],
          repairGuidance: null } };
      } }) },
    }), scenario === 'security' ? /SQL_SEMANTIC_IDENTITY_PLAN_REQUIRED/ :
      scenario === 'budget' ? /MODEL_BUDGET_EXHAUSTED/ : /abort|cancel/i);
    assert.deepEqual([plans, reviews, executions], [1, 1, 0]);
  }
});
