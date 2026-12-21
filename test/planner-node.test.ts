import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createPlannerNode } from '../src/agent/graph/planner-node.js';
import { createPrivacyGateway } from '../src/privacy/privacy-gateway.js';

test('planner retries an intent resume that omits the complete resolved request', async () => {
  let calls = 0;
  const routerModel = {
    withStructuredOutput: () => ({ invoke: async () => ({ parsed: ++calls === 1
      ? { operation: 'retrieve', pendingDisposition: 'resume' }
      : { operation: 'retrieve', pendingDisposition: 'resume', resolvedRequest: 'Find the highest overtime department in November 2026.',
          scopeResolution: { relation: 'new', constraints: [], removedDimensions: [] } } }) }),
  } as any;
  const plan = createPlannerNode({ privacy: createPrivacyGateway(), routerModel });
  const result = await plan({
    message: 'November 2026', history: [], memories: [], principal: { userId: 'user-a', tenantId: 'tenant-a', authMethod: 'jwt' },
    signal: new AbortController().signal, requestId: 'intent-schema-recovery',
    runtime: { router: { provider: 'openai', model: 'router-test', apiKey: 'test' }, planner: { provider: 'openai', model: 'planner-test', apiKey: 'test' } } as any,
    planningAttempts: 0, catalog: [], pendingToolCall: { kind: 'intent', toolId: 'intent_clarification', args: {},
      missingFields: ['period'], intent: 'Find the highest overtime department.', attempts: 1 }, llmCalls: 0,
  });
  assert.equal(calls, 2);
  assert.equal(result.plan.resolvedRequest, 'Find the highest overtime department in November 2026.');
  assert.equal(result.llmCalls, 2);
});

test('planner requires a reply and missing choice before selecting clarification', async () => {
  let calls = 0;
  const prompts: string[] = [];
  const routerModel = {
    withStructuredOutput: () => ({ invoke: async (messages: unknown) => {
      prompts.push(JSON.stringify(messages));
      return { parsed: ++calls === 1
        ? { operation: 'clarify' }
        : { operation: 'clarify', reply: 'Hangi dönemi karşılaştırmamı istersiniz?', missingFields: ['period'] } };
    } }),
  } as any;
  const plan = createPlannerNode({ privacy: createPrivacyGateway(), routerModel });
  const result = await plan({
    message: 'Karşılaştırma yap', history: [], memories: [], principal: { userId: 'user-a', tenantId: 'tenant-a', authMethod: 'jwt' },
    signal: new AbortController().signal, requestId: 'clarification-schema-recovery',
    runtime: { router: { provider: 'openai', model: 'router-test', apiKey: 'test' }, planner: { provider: 'openai', model: 'planner-test', apiKey: 'test' } } as any,
    planningAttempts: 0, catalog: [], pendingToolCall: null, llmCalls: 0,
  });
  assert.equal(calls, 2);
  assert.equal(result.plan.reply, 'Hangi dönemi karşılaştırmamı istersiniz?');
  assert.match(prompts[0]!, /Optional filters and presentation choices do not require clarification/u);
  assert.match(prompts[0]!, /Do not treat execution failure or unavailable evidence as user ambiguity/u);
});

test('planner retries an incomplete no-tool decision and selects authorized recovery', async () => {
  let calls = 0;
  const routerModel = {
    withStructuredOutput: () => ({ invoke: async () => ({ parsed: ++calls === 1
      ? { operation: 'respond', route: 'workspace', evidenceAssessment: { status: 'insufficient', evidenceIds: [], gaps: ['overtime total'] } }
      : { operation: 'registered_tool', route: 'workspace', toolId: 'sql_analytics',
          resolvedRequest: 'Calculate total overtime for November 2026.',
          scopeResolution: { relation: 'new', constraints: [{ dimension: 'period', value: 'November 2026' }], removedDimensions: [] } } }) }),
  } as any;
  const plan = createPlannerNode({ privacy: createPrivacyGateway(), routerModel, model: routerModel });
  const result = await plan({
    message: 'Calculate total overtime for November 2026.', history: [], memories: [],
    principal: { userId: 'user-a', tenantId: 'tenant-a', authMethod: 'jwt' },
    signal: new AbortController().signal, requestId: 'evidence-recovery',
    runtime: { router: { provider: 'openai', model: 'router-test', apiKey: 'test' }, planner: { provider: 'openai', model: 'planner-test', apiKey: 'test' } } as any,
    planningAttempts: 1, catalog: [{ id: 'sql_analytics', name: 'SQL Analytics', description: 'Authorized SQL analytics', inputSchema: {}, version: '1' } as any],
    pendingToolCall: null, llmCalls: 0,
  });
  assert.equal(calls, 2);
  assert.equal(result.plan.operation, 'registered_tool');
  assert.equal(result.plan.toolId, 'sql_analytics');
  assert.equal(result.plan.resolvedRequest, 'Calculate total overtime for November 2026.');
  assert.equal(result.llmCalls, 2);
});
