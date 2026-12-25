import assert from 'node:assert/strict';
import test from 'node:test';
import { PGlite } from '@electric-sql/pglite';
import { HumanMessage } from '@langchain/core/messages';
import { createPrivacyGateway } from '../src/privacy/privacy-gateway.js';
import { EMPTY_PRIVACY_POLICY_CONFIG } from '../src/privacy/privacy-policies.js';
import { AtomicSqlAnalyticsService } from '../src/agent/semantic/atomic-sql-analytics.service.js';
import { ATOMIC_SQL_SCHEMA } from '../src/agent/semantic/atomic-sql-business-context.js';
import { getApprovedSqlRelationships, validateAtomicSql } from '../src/agent/semantic/sql-query-validator.js';
import { compileSemanticQueryPlan, semanticQueryPlanSchema } from '../src/agent/semantic/semantic-query-plan.js';
import { createLangGraphOrchestrator, rehydratePersonnelEvidence } from '../src/agent/graph/langgraph-orchestrator.js';
import { ConversationContextService } from '../src/agent/conversation/conversation-context.service.js';
import type { CachedToolEvidence } from '../src/agent/tools/tool-registry.js';

const principal = { tenantId: 'test-personnel-tenant', userId: 'user-a', authMethod: 'jwt' as const };
const firstId = '11111111-1111-4111-8111-111111111111';
const secondId = '22222222-2222-4222-8222-222222222222';
const thirdId = '33333333-3333-4333-8333-333333333333';
const name = 'Qxaveli Brondax';
const source = 'public.fm_monthly_records';
const modelRuntime = { provider: 'openai', model: 'offline-test', apiKey: 'not-a-real-key' } as const;
const directory = [{ id: firstId, name }, { id: secondId, name }, { id: thirdId, name: 'محمد العلي' }];

test('known names are protected before router/model calls, including names missed by heuristic detection', async () => {
  const privacy = createPrivacyGateway();
  const people = [name, 'Nuray Türel', 'Zerif Kural', 'محمد العلي', "Fintan O'Connor"];
  privacy.registerPersonnelNames(people);
  // Check original spelling, Turkish folding, Arabic, possessives, and whitespace.
  const text = "QXAVELI BRONDAX, nuray türel'in, Zerif  Kural ve محمد العلي, Fintan O’Connor";
  const protectedText = privacy.protectIdentityText(text);
  assert.equal((protectedText.match(/⟦VALUE:STRING:/g) ?? []).length, 5);
  assert.equal(privacy.restoreForTool(protectedText), text);
  for (const person of people) {
    let prompt = '';
    await privacy.invoke({ invoke: async input => { prompt = JSON.stringify(input); return 'ok'; } },
      [new HumanMessage('Lookup ' + person)], undefined, 'router', modelRuntime as any);
    assert.ok(!prompt.toLowerCase().includes(person.toLowerCase()));
  }
  privacy.reset();
  assert.equal(privacy.getPersonnelReference(protectedText.match(/⟦VALUE:STRING:[^⟧]+⟧/)![0]), undefined);
});

function cached(privacy: ReturnType<typeof createPrivacyGateway>, reference: string): CachedToolEvidence {
  const data = { rows: [{ personnel_ref: reference, measure_value: '99' }] };
  return {
    toolId: 'sql_analytics', version: 1, classification: 'AGGREGATE',
    scope: { tenantId: principal.tenantId, userId: principal.userId },
    execution: { status: 'completed', evidence: { execution: 'completed', authorization: 'authorized',
      completeness: 'complete', intentSatisfied: true, answerVerified: 'unverified', reason: 'intentional_top_n' } },
    input: { task: 'Find the employee with the highest overtime' }, data, capturedAt: new Date().toISOString(),
    localPersonnelReferences: privacy.exportPersonnelReferences(data),
  };
}

test('cached authorized references are reissued by ID, not display name, and never honor cross-scope or stale cache', () => {
  const prior = createPrivacyGateway();
  const a = prior.protectIdentity(name, firstId);
  const b = prior.protectIdentity(name, secondId);
  assert.notEqual(a, b);
  const evidence = cached(prior, a);
  const copy = JSON.parse(JSON.stringify(evidence)) as CachedToolEvidence;
  prior.reset();
  const fresh = createPrivacyGateway();
  const [hydrated] = rehydratePersonnelEvidence([copy], principal, fresh, directory);
  assert.ok(hydrated);
  const ref = (hydrated.data as any).rows[0].personnel_ref;
  assert.notEqual(ref, a);
  assert.equal(fresh.getPersonnelReference(ref)?.id, firstId);
  assert.equal(fresh.getPersonnelReference(a), undefined);
  assert.equal(fresh.restoreForTool(ref, undefined, true), ref);
  assert.equal(fresh.restoreForAnswer(ref), name);
  assert.equal(fresh.getPersonnelReference(b), undefined);
  assert.ok(!JSON.stringify(hydrated.data).includes(firstId));
  assert.ok(!JSON.stringify(hydrated.data).includes(name));
  for (const other of [{ ...principal, userId: 'other' }, { ...principal, tenantId: 'other' }]) {
    assert.deepEqual(rehydratePersonnelEvidence([copy], other, createPrivacyGateway(), directory), []);
  }
  assert.deepEqual(rehydratePersonnelEvidence([{ ...copy, capturedAt: '2000-01-01T00:00:00Z' }], principal, createPrivacyGateway(), directory), []);
  assert.deepEqual(rehydratePersonnelEvidence([copy], principal, createPrivacyGateway(), directory.slice(1)), []);
  assert.deepEqual(rehydratePersonnelEvidence([{ ...copy, localPersonnelReferences: undefined }], principal, createPrivacyGateway(), directory), []);
  assert.deepEqual(rehydratePersonnelEvidence([copy], principal, createPrivacyGateway({ ...EMPTY_PRIVACY_POLICY_CONFIG, maskingEnabled: false }), directory), []);
});

test('personnel sidecar is encrypted and bound to conversation, owner, and tenant', async () => {
  const privacy = createPrivacyGateway();
  const evidence = cached(privacy, privacy.protectIdentity(name, firstId));
  const oldKey = process.env.LLM_CREDENTIALS_ENCRYPTION_KEY;
  process.env.LLM_CREDENTIALS_ENCRYPTION_KEY = 'a'.repeat(64);
  let row: any;
  const service = new ConversationContextService({ conversationContext: {
    findFirst: async () => row ?? null,
    upsert: async ({ create, update }: any) => { row = { ...(row ?? create), ...update }; return row; },
  } } as any);
  try {
    await service.setToolEvidence('conversation-a', principal, [evidence]);
    assert.equal(row.toolEvidence.version, 2);
    assert.ok(!JSON.stringify(row.toolEvidence).includes(firstId));
    assert.ok(!JSON.stringify(row.toolEvidence).includes(name));
    assert.deepEqual((await service.load('conversation-a', principal))?.toolEvidence, [evidence]);
    assert.deepEqual((await service.load('conversation-b', principal))?.toolEvidence, []);
    assert.deepEqual((await service.load('conversation-a', { ...principal, userId: 'other' }))?.toolEvidence, []);
    assert.deepEqual((await service.load('conversation-a', { ...principal, tenantId: 'other' }))?.toolEvidence, []);
  } finally {
    if (oldKey === undefined) delete process.env.LLM_CREDENTIALS_ENCRYPTION_KEY;
    else process.env.LLM_CREDENTIALS_ENCRYPTION_KEY = oldKey;
  }
});

test('known names obey current block/redact policies before invoking a model', async () => {
  for (const action of ['BLOCK', 'REDACT'] as const) {
    const privacy = createPrivacyGateway({ ...EMPTY_PRIVACY_POLICY_CONFIG, rules: [{
      id: 'identity-policy', name: 'Test personal field policy', enabled: true,
      source: 'prompt', classification: 'PERSONAL', action,
    }] });
    privacy.registerPersonnelNames([name]);
    let invocations = 0;
    const request = privacy.invoke({ invoke: async input => {
      invocations++;
      assert.ok(!JSON.stringify(input).includes(name));
      return 'ok';
    } }, [new HumanMessage('Lookup ' + name)], undefined, 'router', modelRuntime as any);
    if (action === 'BLOCK') {
      await assert.rejects(request, /PRIVACY_REQUEST_BLOCKED/);
      assert.equal(invocations, 0);
    } else {
      await request;
      assert.equal(invocations, 1);
      assert.equal(privacy.protectIdentity(name), '[REDACTED]');
    }
  }
});

function planFor(kind: 'rank' | 'top1' | 'department' | 'period', reference: string | null = null) {
  if (kind === 'department') return {
    source: 'public.personnel', dimensions: ['public.personnel.department'], measure: { operation: 'lookup', column: null },
    filters: [], top: null, identity: { column: 'public.personnel.id', reference, include: false },
  };
  const period = (month: string) => [
    { column: source + '.year', operator: '=', value: '2026' },
    { column: source + '.month', operator: '=', value: month },
  ];
  return {
    source, dimensions: [], measure: { operation: 'sum', column: source + '.total_fm_hours' },
    filters: kind === 'rank' || kind === 'top1' ? period('11') : [], top: kind === 'rank' ? 10 : kind === 'top1' ? 1 : null,
    ...(kind === 'period' ? { periodComparison: { firstLabel: 'October', firstFilters: period('10'),
      secondLabel: 'November', secondFilters: period('11') } } : {}),
    identity: { column: source + '.personnel_id', reference, include: kind === 'rank' || kind === 'top1' },
  };
}

test('validated lookup and two-period identity comparison execute against PostgreSQL with same-name people and missing periods', async () => {
  const db = new PGlite();
  try {
    await db.exec(`
      CREATE TABLE public.personnel(id uuid PRIMARY KEY, department text, first_name text, last_name text);
      CREATE TABLE public.fm_monthly_records(personnel_id uuid, year integer, month integer, total_fm_hours numeric, department_name text);
      INSERT INTO personnel VALUES ('${firstId}','PLANLAMA','Qxaveli','Brondax'), ('${secondId}','KALITE','Qxaveli','Brondax'),
        ('${thirdId}','OLD','محمد','العلي');
      INSERT INTO fm_monthly_records VALUES ('${firstId}',2026,10,20,'PLANLAMA'), ('${firstId}',2026,11,99,'PLANLAMA'),
        ('${secondId}',2026,11,88,'KALITE'), ('${thirdId}',2025,11,1000,'OLD');
    `);
    const relationships = getApprovedSqlRelationships();
    const reference = 'opaque-reference';
    const context = { authorized: true, references: new Map([[reference, { id: firstId }]]) };
    const compile = (kind: 'department' | 'period', id = firstId) => compileSemanticQueryPlan(
      semanticQueryPlanSchema.parse(planFor(kind, reference)), ATOMIC_SQL_SCHEMA, relationships, 100,
      { ...context, references: new Map([[reference, { id }]]) });
    for (const kind of ['department', 'period'] as const) {
      const candidate = compile(kind);
      const grant = { column: kind === 'department' ? 'public.personnel.id' : source + '.personnel_id',
        outputAlias: 'personnel_ref', include: false, ids: [firstId], requestId: 'r', source: kind === 'department' ? 'public.personnel' : source,
        tenantId: principal.tenantId, userId: principal.userId };
      const validated = await validateAtomicSql(candidate.sql, candidate.parameters, ATOMIC_SQL_SCHEMA, relationships, grant);
      const { rows } = await db.query<Record<string, unknown>>(validated.sql, validated.parameters);
      if (kind === 'department') assert.deepEqual(rows, [{ dimension_1_department: 'PLANLAMA' }]);
      else {
        assert.equal(Number(rows[0]?.first_period_value), 20);
        assert.equal(Number(rows[0]?.second_period_value), 99);
        assert.equal(Number(rows[0]?.difference), 79);
        assert.equal(Number(rows[0]?.percentage_change), 395);
      }
      await assert.rejects(validateAtomicSql(candidate.sql, candidate.parameters, ATOMIC_SQL_SCHEMA, relationships), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
      await assert.rejects(validateAtomicSql(candidate.sql, candidate.parameters, ATOMIC_SQL_SCHEMA, relationships, { ...grant, ids: [secondId] }), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
    }
    const groupedPlan = semanticQueryPlanSchema.parse({
      ...planFor('period', reference), identity: undefined, dimensions: [source + '.department_name'],
    });
    const grouped = compileSemanticQueryPlan(groupedPlan, ATOMIC_SQL_SCHEMA, relationships, 100);
    const validatedGrouped = await validateAtomicSql(grouped.sql, grouped.parameters, ATOMIC_SQL_SCHEMA, relationships);
    const groupedRows = (await db.query<Record<string, unknown>>(validatedGrouped.sql, validatedGrouped.parameters)).rows;
    assert.deepEqual(groupedRows.map(row => row.dimension_1_department_name), ['KALITE', 'PLANLAMA']);
    const missing = compile('period', secondId);
    const rows = (await db.query<Record<string, unknown>>(missing.sql, missing.parameters)).rows;
    assert.equal(rows[0]?.first_period_value, null);
    assert.equal(Number(rows[0]?.second_period_value), 88);
    assert.equal(rows[0]?.difference, null);
    assert.equal(rows[0]?.percentage_change, null);
    const invalid = semanticQueryPlanSchema.parse({ ...planFor('department', reference), dimensions: ['public.personnel.id'] });
    assert.throws(() => compileSemanticQueryPlan(invalid, ATOMIC_SQL_SCHEMA, relationships, 100, context), /SQL_SEMANTIC_PLAN_INVALID/);
    // Same-name identity grants use a server-held UUID and recheck the live directory.
    const adapter = {
      $transaction: async (run: (tx: any) => Promise<unknown>) => db.transaction(async tx => run({
        $executeRawUnsafe: (sql: string) => tx.exec(sql),
        $queryRawUnsafe: async (sql: string, ...params: unknown[]) => (await tx.query(sql, params)).rows,
        $queryRaw: async (strings: TemplateStringsArray, ...params: unknown[]) => (await tx.query(strings.reduce((sql, fragment, i) => sql + (i ? '$' + i : '') + fragment, ''), params)).rows,
      })),
    };
    const service = new AtomicSqlAnalyticsService() as any;
    Object.assign(service, { ready: true, prisma: adapter, catalog: ATOMIC_SQL_SCHEMA, relationships });
    const savedTenant = process.env.ICN_PERSONNEL_FM_TENANT_ID;
    process.env.ICN_PERSONNEL_FM_TENANT_ID = principal.tenantId;
    try {
      const grant = await service.authorizePersonnelIdentity({ principal, requestId: 'r', source: 'public.personnel',
        column: 'public.personnel.id', include: false, personnelId: firstId, name });
      assert.deepEqual(grant?.ids, [firstId]);
      assert.equal(await service.authorizePersonnelIdentity({ principal, requestId: 'r', source: 'public.personnel',
        column: 'public.personnel.id', include: false, name }), undefined);
      assert.equal(await service.authorizePersonnelIdentity({ principal, requestId: 'r', source: 'public.personnel',
        column: 'public.personnel.id', include: false, personnelId: thirdId, name }), undefined);
      const batchGrant = await service.authorizePersonnelIdentity({ principal, requestId: 'batch-test', source: 'public.personnel',
        column: 'public.personnel.id', include: true, personnelSet: [{id: firstId, name}, {id: secondId, name}] });
      assert.ok(batchGrant);
      const batchPlan = semanticQueryPlanSchema.parse({ ...planFor('department'),
        identity: { column: 'public.personnel.id', reference: null, references: ['first','second'], include: true } });
      const batchCandidate = compileSemanticQueryPlan(batchPlan, ATOMIC_SQL_SCHEMA, relationships, 100,
        { authorized: true, references: new Map([['first',{id:firstId}], ['second',{id:secondId}]]) });
      await validateAtomicSql(batchCandidate.sql, batchCandidate.parameters, ATOMIC_SQL_SCHEMA, relationships, batchGrant);
      await assert.rejects(validateAtomicSql(batchCandidate.sql, [firstId, thirdId], ATOMIC_SQL_SCHEMA, relationships, batchGrant), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
      await assert.rejects(validateAtomicSql(batchCandidate.sql.replace(/WHERE .* LIMIT/, 'LIMIT'), [], ATOMIC_SQL_SCHEMA, relationships, batchGrant), /SQL_PERSONAL_FILTER_NOT_ALLOWED/);
      await assert.rejects(validateAtomicSql(batchCandidate.sql, batchCandidate.parameters, ATOMIC_SQL_SCHEMA, relationships), /SQL_/);
      // Verify the requested ten-member case against the database, not just a
      // mocked row count. The other people have no overtime rows in this fixture.
      const extra = Array.from({ length: 8 }, (_, i) => ({
        id: `44444444-4444-4444-8444-${String(i + 1).padStart(12, '0')}`, name: `Test Person${i + 1}`,
      }));
      for (const [i, person] of extra.entries())
        await db.query('INSERT INTO personnel VALUES ($1,$2,$3,$4)', [person.id, 'DEPT-' + i, 'Test', 'Person' + (i + 1)]);
      const tenPeople = [{id:firstId,name}, {id:secondId,name}, ...extra];
      const tenGrant = await service.authorizePersonnelIdentity({ principal, requestId: 'ten-test', source: 'public.personnel',
        column: 'public.personnel.id', include: true, personnelSet: tenPeople });
      assert.ok(tenGrant);
      const tenReferences = new Map(tenPeople.map((person, i) => ['ref-' + i, { id: person.id }]));
      const tenPlan = semanticQueryPlanSchema.parse({ ...batchPlan, identity: { ...batchPlan.identity, references: [...tenReferences.keys()] } });
      const tenCandidate = compileSemanticQueryPlan(tenPlan, ATOMIC_SQL_SCHEMA, relationships, 100, { authorized: true, references: tenReferences });
      const tenResult = await service.execute(tenCandidate.sql, tenCandidate.parameters, undefined, undefined, tenGrant,
        { principal, requestId: 'ten-test', protectIdentity: (_name: string, id: string) => 'opaque-' + tenPeople.findIndex(p => p.id === id) });
      assert.equal(tenResult.rowCount, 10);
      assert.equal(new Set(tenResult.rows.map((row: any) => row.personnel_ref)).size, 10);
      assert.ok(tenResult.rows.every((row: any) => row.dimension_1_department !== 'OLD'));
      // Reverse physical insertion order to check that bounded lookups retain the selected row order.
      const group = Array.from({ length: 40 }, (_, i) => ({
        id: '55555555-5555-4555-8555-' + String(i + 1).padStart(12, '0'),
        name: 'Fixture' + i + ' Subject', department: 'UNIT-' + i,
      }));
      for (const person of [...group].reverse())
        await db.query('INSERT INTO personnel VALUES ($1,$2,$3,$4)', [person.id, person.department, person.name.split(' ')[0], 'Subject']);
      const gateway = createPrivacyGateway();
      const priorRows = group.map(person => ({ personnel_ref: gateway.protectIdentity(person.name, person.id) }));
      const rankingEvidence = { ...cached(gateway, priorRows[0]!.personnel_ref), data: { rows: priorRows, rowCount: 40 },
        localPersonnelReferences: gateway.exportPersonnelReferences(priorRows) };
      // Exercise the actual graph, SQL planner/compiler, AST validator, database,
      // renderer and cache hand-off across independently created graphs.
      const outbound: string[] = [];
      const history: Array<{role: 'user' | 'assistant'; content: string}> = [];
      let toolEvidence: CachedToolEvidence[] = [];
      const runtime = { router: modelRuntime, planner: modelRuntime, answer: modelRuntime } as any;
      const oldFlag = process.env.ICN_SEMANTIC_PLAN_ENABLED;
      process.env.ICN_SEMANTIC_PLAN_ENABLED = 'true';
      try {
        let batches = 0;
        const lookupModel = { withStructuredOutput: (schema: any) => ({ invoke: async (messages: unknown[]) => {
          const payload = JSON.stringify(messages);
          assert.ok(group.every(person => !payload.includes(person.id) && !payload.includes(person.name)));
          if (schema.shape.planJson) {
            batches++;
            return { parsed: { planJson: JSON.stringify({ ...planFor('department'),
              identity: { column: 'public.personnel.id', reference: null, references: 'selected', include: true } }) } };
          }
          if (schema.shape.resultScope) return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
          if (!batches) return { parsed: { route: 'workspace', operation: 'registered_tool', toolId: 'sql_analytics',
            contextRelevant: true, resolvedRequest: 'Retrieve current departments for selected subjects',
            entitySelection: { evidenceId: 'P1', rows: 'all', mode: 'attributes' },
            scopeResolution: { relation: 'change', constraints: [], removedDimensions: [] } } };
          assert.ok(payload.includes('col2'));
          return { parsed: { operation: 'respond', contextRelevant: true, resolvedRequest: 'Show the departments',
            allRows: { fields: ['col1', 'col2'] },
            evidenceAssessment: { status: 'sufficient', evidenceIds: ['T1','T2'], gaps: [] } } };
        } }) } as any;
        const largeGraph = createLangGraphOrchestrator({ principal, runtime,
          models: { router: lookupModel, planner: lookupModel, answer: lookupModel },
          typegraph: {} as any, atomicSqlAnalytics: service, onToolAudit: async () => undefined,
          capabilities: { sqlAnalytics: true, rag: false, mcp: false, customTools: false } });
        const large = await largeGraph.invoke({ message: 'Show all their current departments', history: [],
          toolEvidence: [rankingEvidence], signal: new AbortController().signal });
        assert.equal(batches, 2);
        assert.deepEqual(large.toolEvidence.flatMap(entry => (entry.data as {rows: {dimension_1_department:string}[]}).rows
          .map(row => row.dimension_1_department)), group.map(p => p.department));
        assert.ok(group.every(p => large.answer.split('\n').some(line => line.includes(p.name) && line.includes(p.department))));
        for (const [kind, question, fields] of [
          ['rank', 'Kasım 2026 en fazla mesai yapan 10 personel kim?', ['personnel_ref', 'measure_value']],
          ['batch', 'Bunlar hangi departmanda çalışıyorlar?', ['personnel_ref', 'dimension_1_department']],
          ['top1', 'Kasım 2026 en fazla mesai yapan personelin adı ve toplam fazla mesai saati nedir?', ['personnel_ref', 'measure_value']],
          ['department', 'Bu personelin departmanı nedir?', ['dimension_1_department']],
          ['period', 'Bu personelin Ekim ve Kasım 2026 fazla mesai saatlerini karşılaştır.',
            ['first_period_value', 'second_period_value', 'difference', 'percentage_change']],
          ['department_rejected', 'Bu personelin departmanını tekrar doğrula.', ['dimension_1_department']],
        ] as const) {
          const ranking = kind === 'rank' || kind === 'top1';
          const department = kind === 'department' || kind === 'department_rejected';
          let initialPlans = 0, reviews = 0, compilations = 0;
          const model = {
            withStructuredOutput: (schema: any) => ({ invoke: async (messages: any[]) => {
              outbound.push(JSON.stringify(messages));
              const content = String(messages.find(message => message._getType?.() === 'human')?.content ?? messages.at(-1).content);
              const marker = /⟪ICN_MASKED_VALUE_\d+⟫/;
              if (schema.shape?.planJson) {
                compilations++;
                if (kind === 'batch') {
                  const refs = [...new Set(content.match(/⟪ICN_MASKED_VALUE_\d+⟫/g) ?? [])];
                  assert.equal(refs.length, 2);
                  return { parsed: { planJson: JSON.stringify({
                    ...planFor('department'), identity: { column: 'public.personnel.id', reference: null, references: refs, include: true },
                  }) } };
                }
                const reference = ranking ? null : content.match(marker)?.[0];
                if (!ranking) assert.ok(reference, 'SQL planner must receive a live opaque identity reference');
                return { parsed: { planJson: JSON.stringify(planFor(department ? 'department' : kind as 'rank' | 'top1' | 'period', reference ?? null)) } };
              }
              if (schema.shape?.resultScope) {
                reviews++;
                if (!ranking) {
                  const review = JSON.parse(String(messages[2].content));
                  assert.equal(review.identityBindings.length, kind === 'batch' ? 2 : 1);
                  for (const binding of review.identityBindings) {
                    assert.equal(binding.status, 'authorized_request_binding');
                    assert.equal(binding.reference, review.parameters[Number(binding.parameter.slice(1)) - 1]);
                    assert.ok(String(messages[1].content).includes(binding.reference), 'bound reference must match the request token');
                  }
                }
                const reject = department && (reviews === 1 || kind === 'department_rejected');
                return { parsed: { decision: reject ? 'reject' : 'accept',
                  resultScope: ranking ? 'requested_top_n' : 'all_matching',
                  issueCodes: reject ? ['unresolved_opaque_reference'] : [],
                  repairGuidance: reject ? 'Resolve the opaque reference.' : null } };
              }
              if (schema.shape?.answer && kind === 'department_rejected') return { parsed: {
                answer: 'Departman doğrulanamadı.', sourceIds: [], answerStatus: 'unavailable',
              } };
              if (!schema.shape?.operation) throw new Error('unexpected_model_call');
              if (content.includes('"evidenceId":"T1"')) return { parsed: {
                route: 'workspace', operation: 'respond', contextRelevant: kind !== 'rank', resolvedRequest: question,
                evidenceAssessment: { status: 'sufficient', evidenceIds: ['T1'], gaps: [] },
                allRows: { fields: [...fields] },
              } };
              initialPlans++;
              if (kind === 'top1' && initialPlans === 1) return { parsed: {
                route: 'workspace', operation: 'respond', contextRelevant: true, resolvedRequest: question,
                scopeResolution: { relation: 'change', constraints: [], removedDimensions: [] },
                evidenceAssessment: { status: 'sufficient', evidenceIds: ['P1'], gaps: [] },
                localMeasure: { evidenceId: 'P1', kind: 'top', field: 'measure_value', fields: [...fields], limit: 1 },
              } };
              let task = question;
              let ref: string | undefined;
              if (!ranking) {
                const rawPrior = content.split('Compatible prior evidence: ')[1]?.split('\nPending clarification:')[0];
                assert.ok(rawPrior, 'router must receive previous scoped evidence');
                const prior = JSON.parse(rawPrior)[0];
                const data = JSON.parse(prior.data);
                if (kind === 'batch') {
                  const refs = data.rows.map((row: any) => String(row.personnel_ref).match(marker)?.[0]);
                  assert.equal(new Set(refs).size, 2);
                  return { parsed: { route: 'workspace', operation: 'registered_tool', toolId: 'sql_analytics',
                    contextRelevant: true, resolvedRequest: 'Current department of ' + refs.join(', '),
                    scopeResolution: { relation: 'change', constraints: [], removedDimensions: [] } } };
                }
                const value = kind === 'department' ? data.rows[0].personnel_ref : prior.personnelReferences[0];
                ref = String(value).match(marker)?.[0];
                assert.ok(ref, 'router must be able to select the previous identity token');
                task = department ? `Find current department of ${ref}` : `Compare October and November 2026 overtime for ${ref}`;
              }
              return { parsed: { route: 'workspace', operation: 'registered_tool', toolId: 'sql_analytics',
                contextRelevant: kind !== 'rank', resolvedRequest: kind === 'period' ? question : task,
                ...(kind === 'top1' ? { entitySelection: 'none' } : kind === 'period'
                  ? { entitySelection: { evidenceId: 'P1', rows: 'single', mode: 'individual' } } : {}),
                scopeResolution: { relation: kind === 'rank' ? 'new' : 'change', constraints: [],
                  removedDimensions: [] } } };
            } }),
          } as any;
          const graph = createLangGraphOrchestrator({ principal, runtime, models: { router: model, planner: model, answer: model },
            typegraph: {} as any, atomicSqlAnalytics: service, onToolAudit: async () => undefined,
            capabilities: { sqlAnalytics: true, rag: false, mcp: false, customTools: false } });
          const result = await graph.invoke({ message: question, history, toolEvidence, signal: new AbortController().signal });
          if (kind === 'department_rejected') {
            assert.notEqual(result.outcome, 'success');
            assert.deepEqual(result.toolsCalled, []);
            assert.equal(reviews, 2);
            assert.equal(compilations, 1, 'rejected identity SQL must not fall back to raw SQL');
            assert.doesNotMatch(result.answer, /PLANLAMA|KALITE/);
            continue;
          }
          assert.equal(result.outcome, 'success', kind + ': ' + result.answer);
          assert.deepEqual(result.toolsCalled, ['sql_analytics']);
          if (kind === 'top1') {
            assert.equal(initialPlans, 2, 'invalid local calculation must trigger planner repair');
            assert.equal((result.toolEvidence[0]?.data as any).rows.length, 1);
          }
          if (kind === 'department') assert.equal(reviews, 2, 'one bounded semantic re-review');
          if (kind === 'batch') {
            assert.match(result.answer, /PLANLAMA/);
            assert.match(result.answer, /KALITE/);
            assert.doesNotMatch(result.answer, /OLD/);
            assert.deepEqual(new Set(result.toolEvidence[0]?.localPersonnelReferences?.map(ref => ref.id)), new Set([firstId, secondId]));
            // Fork from the same ranking for the independent Top-1 follow-up.
            continue;
          }
          assert.equal(result.toolEvidence[0]?.localPersonnelReferences?.[0]?.id, firstId);
          if (ranking) assert.match(result.answer, /Qxaveli Brondax.*99/);
          if (kind === 'department') assert.match(result.answer, /PLANLAMA/);
          if (kind === 'period') assert.match(result.answer, /20.*99.*79.*395/);
          history.push({ role: 'user', content: question }, { role: 'assistant', content: result.answer });
          toolEvidence = JSON.parse(JSON.stringify(result.toolEvidence));
        }
      } finally {
        if (oldFlag === undefined) delete process.env.ICN_SEMANTIC_PLAN_ENABLED;
        else process.env.ICN_SEMANTIC_PLAN_ENABLED = oldFlag;
      }
      assert.ok(outbound.length >= 12);
      assert.ok(outbound.every(value => !value.includes(name) && !value.includes(firstId) && !value.includes(secondId)));

    } finally {
      if (savedTenant === undefined) delete process.env.ICN_PERSONNEL_FM_TENANT_ID;
      else process.env.ICN_PERSONNEL_FM_TENANT_ID = savedTenant;
    }
  } finally { await db.close(); }
});

test('repeated references collapse by authorized ID and missing row bindings invalidate the cache', () => {
  const old = createPrivacyGateway();
  const a = old.protectIdentity(name, firstId);
  const b = createPrivacyGateway().protectIdentity(name, firstId);
  const c = old.protectIdentity(name, secondId);
  const evidence = { ...cached(old, a), localPersonnelReferences: [
    { reference: a, id: firstId }, { reference: b, id: firstId }, { reference: c, id: secondId },
  ], data: { rows: [a, b, c].map(personnel_ref => ({ personnel_ref })) } };
  const fresh = createPrivacyGateway();
  const [result] = rehydratePersonnelEvidence([evidence], principal, fresh, directory);
  assert.equal(result?.localPersonnelReferences?.length, 2);
  const tokens = (result!.data as {rows: {personnel_ref: string}[]}).rows.map(row => row.personnel_ref);
  assert.equal(tokens[0], tokens[1]);
  assert.notEqual(tokens[0], tokens[2]);
  assert.deepEqual(tokens.map(token => fresh.getPersonnelReference(token)?.id), [firstId, firstId, secondId]);
  assert.deepEqual(rehydratePersonnelEvidence([{ ...evidence, localPersonnelReferences: evidence.localPersonnelReferences.slice(1) }],
    principal, fresh, directory), []);
});

test('explicit normalized subject replaces a previous selection and duplicate or invalid subjects require clarification', async () => {
  const old = createPrivacyGateway();
  const prior = cached(old, old.protectIdentity(name, firstId));
  const unique = 'Nuray Türel';
  const people = [...directory.slice(0, 2), { id: thirdId, name: unique }];
  const runtime = { router: modelRuntime, planner: modelRuntime, answer: modelRuntime } as any;
  for (const [message, expected] of [['nuray turel hangi departmanda?', 'exact'], [name + ' hangi departmanda?', 'ambiguous'], ['John Smith', 'missing'],
    ['⟦VALUE:STRING:' + firstId + '⟧', 'invalid']] as const) {
    let authorized = 0;
    const model = { withStructuredOutput: (schema: any) => ({ invoke: async (messages: any[]) => {
      const payload = JSON.stringify(messages);
      for (const value of [unique, 'nuray turel', 'John Smith', name, firstId, secondId, thirdId]) assert.ok(!payload.includes(value));
      if (expected !== 'exact') {
        assert.ok(payload.includes(expected));
        return { parsed: { operation: 'clarify', reply: 'Hangi çalışanı kastediyorsunuz?', missingFields: ['person'] } };
      }
      if (schema.shape.planJson) {
        const ref = String(messages[1].content).match(/⟪ICN_MASKED_VALUE_\d+⟫/)?.[0];
        assert.ok(ref);
        return { parsed: { planJson: JSON.stringify(planFor('department', ref)) } };
      }
      if (schema.shape.resultScope) return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
      if (schema.shape.answer) {
        const cell = payload.match(/ICNCELL_[A-Za-z0-9_]+?_END/)?.[0];
        assert.ok(cell);
        return { parsed: { answer: cell, sourceIds: [], answerStatus: 'answered' } };
      }
      if (payload.includes('T1') && authorized) return { parsed: { operation: 'respond', contextRelevant: true,
        resolvedRequest: 'Current department', allRows: { fields: ['department'] },
        evidenceAssessment: { status: 'sufficient', gaps: [], evidenceIds: ['T1'] } } };
      return { parsed: { operation: 'registered_tool', toolId: 'sql_analytics', contextRelevant: false, entitySelection: 'none',
        resolvedRequest: 'Current department of the named subject', scopeResolution: { relation: 'new', constraints: [], removedDimensions: [] } } };
    } }) } as any;
    const service = { isReady: true, canUsePersonnelIdentity: () => true, readPersonnelDirectory: async () => people,
      getSchemaCatalog: () => ATOMIC_SQL_SCHEMA, getRelationships: getApprovedSqlRelationships,
      authorizePersonnelIdentity: async (input: {personnelId: string; requestId: string}) => {
        authorized++;
        assert.equal(input.personnelId, thirdId);
        return { ...input, ...principal, ids: [thirdId], outputAlias: 'personnel_ref' };
      },
      execute: async () => ({ columns: [{ name: 'department', type: 'string' }], rows: [{ department: 'OFFICE' }], rowCount: 1 }),
    } as any;
    const graph = createLangGraphOrchestrator({ principal, runtime, models: { router: model, planner: model, answer: model },
      typegraph: {} as any, atomicSqlAnalytics: service, onToolAudit: async () => undefined,
      capabilities: { sqlAnalytics: true, rag: false, mcp: false, customTools: false } });
    const result = await graph.invoke({ message, history: [], toolEvidence: [prior], signal: new AbortController().signal });
    assert.equal(authorized, expected === 'exact' ? 1 : 0);
    if (expected !== 'exact') assert.equal(result.outcome, 'clarification');
    else assert.equal(result.answer, 'OFFICE');
  }
});

test('capped comparison returns protected partial rows without replanning or sending records to a model', async () => {
  const old = process.env.ICN_SEMANTIC_PLAN_ENABLED;
  process.env.ICN_SEMANTIC_PLAN_ENABLED = 'true';
  try {
    let calls = 0, executions = 0;
    const message = 'Show every recorded amount, individual limit and excess';
    const model = { withStructuredOutput: (schema: any) => ({ invoke: async (messages: unknown[]) => {
      calls++;
      assert.ok(!JSON.stringify(messages).includes('8172.45'));
      if (schema.shape.planJson) return { parsed: { planJson: JSON.stringify({
        source, dimensions: [], filters: [], top: null,
        fieldComparison: { stage: 'record', left: source+'.total_fm_hours', right: source+'.fm_limit_hours',
          operator: null, output: 'records' }, measure: { operation: 'lookup_record', column: source+'.excess_fm_hours' },
      }) } };
      if (schema.shape.resultScope) return { parsed: { decision:'accept', resultScope:'all_matching', issueCodes:[], repairGuidance:null } };
      assert.equal(calls, 1, 'unexpected replanning or answer model call');
      return { parsed: { route:'workspace', operation:'registered_tool', toolId:'sql_analytics',
        contextRelevant:false, resolvedRequest:message, scopeResolution:{relation:'new',constraints:[],removedDimensions:[]} } };
    } }) } as any;
    const graph = createLangGraphOrchestrator({ principal, runtime: {router:modelRuntime,planner:modelRuntime,answer:modelRuntime} as any,
      models: {router:model,planner:model,answer:model}, typegraph:{} as any, onToolAudit:async()=>undefined,
      capabilities:{sqlAnalytics:true,rag:false,mcp:false,customTools:false}, atomicSqlAnalytics:{
        isReady:true, getSchemaCatalog:()=>ATOMIC_SQL_SCHEMA, getRelationships:getApprovedSqlRelationships,
        execute: async () => {
          executions++;
          return {rowCount:100,limitReached:true,provenance:{appliedLimit:100,limitReached:true},
            columns:['left_value','right_value','recorded_value'].map(name=>({name,type:'number',classification:'AGGREGATE'})),
            rows:Array.from({length:100},(_,i)=>({left_value:'8172.45',right_value:i?10:null,recorded_value:i?'8162.45':null}))};
        },
      } as any });
    const result = await graph.invoke({message,history:[],signal:new AbortController().signal});
    assert.equal(executions,1);
    assert.equal(calls,3);
    assert.equal(result.terminationReason,'evidence_incomplete');
    assert.equal(result.verificationStatus,'unverified');
    assert.match(result.answer,/100 rows/);
    assert.equal(result.answer.split('8,172.45').length-1,100);
    assert.doesNotMatch(result.answer,/⟦|ICNCELL|ICN_MASKED/);
  } finally {
    if (old === undefined) delete process.env.ICN_SEMANTIC_PLAN_ENABLED;
    else process.env.ICN_SEMANTIC_PLAN_ENABLED = old;
  }
});
