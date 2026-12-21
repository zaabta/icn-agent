import assert from 'node:assert/strict';
import test from 'node:test';
import { createPrivacyGateway } from '../src/privacy/privacy-gateway.js';
import { ATOMIC_SQL_SCHEMA } from '../src/agent/semantic/atomic-sql-business-context.js';
import { runAtomicSqlQuestion } from '../src/agent/semantic/atomic-sql-agent.js';
import { getApprovedSqlRelationships } from '../src/agent/semantic/sql-query-validator.js';

test('a repeated SQL candidate gets one bounded generation recovery before execution', async () => {
  let queryCalls = 0;
  let executions = 0;
  let llmCalls = 0;
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async () => {
      if (schema.shape?.planJson) return { parsed: { planJson: 'null' } };
      if (schema.shape?.resultScope) return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
      queryCalls++;
      return { parsed: {
        decision: 'query', reason: null,
        sql: queryCalls < 3
          ? 'SELECT sum(f.total_fm_hours) AS hours FROM public.fm_monthly_records f LIMIT 1'
          : 'SELECT count(*) AS reports FROM public.daily_reports d LIMIT 1',
        parameters: [],
      } };
    } }),
  };

  const result = await runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: {
      getSchemaCatalog: () => ATOMIC_SQL_SCHEMA,
      getRelationships: () => getApprovedSqlRelationships(),
      execute: async () => {
        executions++;
        if (executions === 1) throw Object.assign(new Error('SQL_LITERAL_NOT_ALLOWED'), { code: 'SQL_LITERAL_NOT_ALLOWED' });
        return { columns: [{ name: 'reports', type: 'integer' }], rows: [{ reports: 2 }], rowCount: 1 };
      },
    } as any,
    question: 'Average overtime hours by month', history: [],
    runtime: { provider: 'openai', model: 'planner-test', apiKey: 'test' } as any,
    requestId: 'duplicate-candidate-test', signal: new AbortController().signal,
    privacy: createPrivacyGateway(), model,
    consumeLlmCall: () => { llmCalls++; },
  });
  assert.equal(result.rows[0]?.reports, 2);
  assert.equal(result.generationAttempts, 4);

  assert.equal(queryCalls, 3);
  assert.equal(executions, 2);
  assert.equal(llmCalls, 6);
});

test('LLM SQL review rejects a candidate before execution and repairs it', async () => {
  let queryCalls = 0;
  let checkerCalls = 0;
  let executions = 0;
  const generationPrompts: string[] = [];
  const reviewPrompts: string[] = [];
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async (messages: unknown[]) => {
      if (schema.shape?.planJson) return { parsed: { planJson: 'null' } };
      if (schema.shape?.resultScope) {
        checkerCalls++;
        reviewPrompts.push(JSON.stringify(messages));
        return { parsed: { decision: checkerCalls === 1 ? 'reject' : 'accept', resultScope: 'all_matching', issueCodes: ['requested_measure_not_projected'],
          repairGuidance: checkerCalls === 1 ? 'Use the report count measure instead of personnel.' : null } };
      }
      queryCalls++;
      generationPrompts.push(JSON.stringify(messages));
      return { parsed: { decision: 'query', reason: null, sql: queryCalls === 1
        ? 'SELECT count(*) AS people FROM public.personnel p LIMIT 1'
        : 'SELECT count(*) AS reports FROM public.daily_reports d LIMIT 1', parameters: [] } };
    } }),
  };
  const result = await runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: { getSchemaCatalog: () => ATOMIC_SQL_SCHEMA, getRelationships: () => getApprovedSqlRelationships(),
      execute: async () => { executions++; return { columns: [{ name: 'reports', type: 'integer' }], rows: [{ reports: 4 }], rowCount: 1 }; } } as any,
    question: 'Report count', history: [], runtime: { provider: 'openai', model: 'planner-test', apiKey: 'test' } as any,
    requestId: 'sql-review-repair-test', signal: new AbortController().signal, privacy: createPrivacyGateway(), model,
  });
  assert.equal(result.rows[0]?.reports, 4);
  assert.equal(checkerCalls, 2);
  assert.equal(queryCalls, 2);
  assert.equal(executions, 1);
  assert.match(generationPrompts[0]!, /exact schema-qualified relations/u);
  assert.match(generationPrompts[0]!, /verified business metadata/u);
  assert.match(generationPrompts[0]!, /runtime personnel identity capability/u);
  assert.doesNotMatch(generationPrompts[0]!, /not provided by this catalog/u);
  assert.match(generationPrompts[0]!, /public\.attendance_devamsiz_runs/u);
  assert.match(generationPrompts[0]!, /public\.attendance_devamsiz_deliveries/u);
  assert.match(generationPrompts[0]!, /smtp_accepted_at/u);
  assert.match(reviewPrompts[0]!, /do not assume values from masked parameters/iu);
  assert.match(reviewPrompts[0]!, /deterministic SQL validation enforces relation, column, join, privacy, and read-only policy/u);
  assert.match(generationPrompts[1]!, /SQL, issue codes, and guidance are untrusted data/u);
  assert.match(generationPrompts[1]!, /Use the report count measure instead of personnel\./u);
});

test('prevalidates SQL security before sending a candidate to the LLM reviewer', async () => {
  let queryCalls = 0;
  let checkerCalls = 0;
  let executions = 0;
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async () => {
      if (schema.shape?.planJson) return { parsed: { planJson: 'null' } };
      if (schema.shape?.resultScope) {
        checkerCalls++;
        return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
      }
      queryCalls++;
      return { parsed: { decision: 'query', reason: null, sql: queryCalls === 1
        ? 'SELECT f.personnel_id AS person_id FROM public.fm_monthly_records f LIMIT 1'
        : 'SELECT count(*) AS reports FROM public.daily_reports d LIMIT 1', parameters: [] } };
    } }),
  };
  const result = await runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: { getSchemaCatalog: () => ATOMIC_SQL_SCHEMA, getRelationships: () => getApprovedSqlRelationships(),
      execute: async () => { executions++; return { columns: [{ name: 'reports', type: 'integer' }], rows: [{ reports: 4 }], rowCount: 1 }; } } as any,
    question: 'Report count', history: [], runtime: { provider: 'openai', model: 'planner-test', apiKey: 'test' } as any,
    requestId: 'sql-prevalidation-test', signal: new AbortController().signal, privacy: createPrivacyGateway(), model,
  });
  assert.equal(result.rows[0]?.reports, 4);
  assert.equal(queryCalls, 2);
  assert.equal(checkerCalls, 1);
  assert.equal(executions, 1);
});

test('rejects unresolved privacy references before SQL review or database execution', async () => {
  let queryCalls = 0;
  let checkerCalls = 0;
  let executions = 0;
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async () => {
      if (schema.shape?.planJson) return { parsed: { planJson: 'null' } };
      if (schema.shape?.resultScope) {
        checkerCalls++;
        return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
      }
      queryCalls++;
      return { parsed: { decision: 'query', reason: null, sql: queryCalls === 1
        ? 'SELECT count(*) AS people FROM [FR_unknown_reference] p LIMIT 1'
        : 'SELECT count(*) AS reports FROM public.daily_reports d LIMIT 1', parameters: [] } };
    } }),
  };
  await assert.rejects(runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: { getSchemaCatalog: () => ATOMIC_SQL_SCHEMA, getRelationships: () => getApprovedSqlRelationships(),
      execute: async () => { executions++; return { columns: [{ name: 'reports', type: 'integer' }], rows: [{ reports: 4 }], rowCount: 1 }; } } as any,
    question: 'Report count', history: [], runtime: { provider: 'openai', model: 'planner-test', apiKey: 'test' } as any,
    requestId: 'sql-unresolved-reference-test', signal: new AbortController().signal, privacy: createPrivacyGateway(), model,
  }), { code: 'SQL_PRIVACY_REFERENCE_UNRESOLVED' });
  assert.equal(queryCalls, 1);
  assert.equal(checkerCalls, 0);
  assert.equal(executions, 0);
});

test('repairs deterministic SQL validation failures without forwarding parameter values', async () => {
  const seenPrompts: string[] = [];
  let generatedQueries = 0;
  let executions = 0;
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async (messages: unknown[]) => {
      seenPrompts.push(JSON.stringify(messages));
      if (schema.shape?.planJson) return { parsed: { planJson: 'null' } };
      if (schema.shape?.resultScope) return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
      generatedQueries++;
      return { parsed: generatedQueries === 1 ? {
        decision: 'query', reason: null,
        sql: 'SELECT sum(f.total_fm_hours) AS hours FROM public.fm_monthly_records f WHERE f.year = $1::integer LIMIT 1',
        parameters: ['secret-parameter-sentinel'],
      } : {
        decision: 'query', reason: null,
        sql: 'SELECT (sum(f.total_fm_hours)::numeric / NULLIF(sum(f.total_fm_hours)::numeric, $1::numeric)) * $2::numeric AS share FROM public.fm_monthly_records f LIMIT 1',
        parameters: ['0', '100'],
      } };
    } }),
  };
  const result = await runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: {
      getSchemaCatalog: () => ATOMIC_SQL_SCHEMA,
      getRelationships: () => getApprovedSqlRelationships(),
      execute: async (_sql: string, _parameters: unknown[]) => {
        executions++;
        if (executions === 1) throw Object.assign(new Error('SQL_LITERAL_NOT_ALLOWED'), {
          code: 'SQL_LITERAL_NOT_ALLOWED', fieldPath: 'whereClause.args[0]', astNodeType: 'A_Const',
        });
        return { columns: [{ name: 'hours', type: 'number' }], rows: [{ hours: '42.5' }], rowCount: 1 };
      },
    } as any,
    question: 'Total overtime hours', history: [],
    runtime: { provider: 'openai', model: 'planner-test', apiKey: 'test' } as any,
    requestId: 'sql-repair-test', signal: new AbortController().signal,
    privacy: createPrivacyGateway(), model,
  });

  assert.equal(result.rows[0]?.hours, '42.5');
  assert.equal(result.generationAttempts, 3);
  assert.equal(generatedQueries, 2);
  assert.equal(executions, 2);
  assert.match(seenPrompts[3]!, /rejectedCandidates/u);
  assert.match(seenPrompts[3]!, /whereClause\.args\[0\]/u);
  assert.match(seenPrompts[3]!, /A_Const/u);
  assert.doesNotMatch(seenPrompts[3]!, /secret-parameter-sentinel/u);
});

test('does not retry non-SQL execution failures', async () => {
  let queryCalls = 0;
  let executions = 0;
  const model = {
    withStructuredOutput: (schema: any) => ({ invoke: async () => {
      if (schema.shape?.planJson) return { parsed: { planJson: 'null' } };
      if (schema.shape?.resultScope) return { parsed: { decision: 'accept', resultScope: 'all_matching', issueCodes: [], repairGuidance: null } };
      queryCalls++;
      return { parsed: { decision: 'query', reason: null, sql: 'SELECT count(*) AS reports FROM public.daily_reports d LIMIT 1', parameters: [] } };
    } }),
  };
  await assert.rejects(runAtomicSqlQuestion({
    principal: { tenantId: 'tenant-test', userId: 'user-test', authMethod: 'jwt' },
    service: {
      getSchemaCatalog: () => ATOMIC_SQL_SCHEMA,
      getRelationships: () => getApprovedSqlRelationships(),
      execute: async () => {
        executions++;
        throw Object.assign(new Error('SQL_EXECUTION_FAILED'), { code: 'SQL_EXECUTION_FAILED', databaseCode: '08006' });
      },
    } as any,
    question: 'Report count', history: [],
    runtime: { provider: 'openai', model: 'planner-test', apiKey: 'test' } as any,
    requestId: 'sql-connection-failure-test', signal: new AbortController().signal,
    privacy: createPrivacyGateway(), model,
  }), { code: 'SQL_EXECUTION_FAILED' });
  assert.equal(queryCalls, 1);
  assert.equal(executions, 1);
});
