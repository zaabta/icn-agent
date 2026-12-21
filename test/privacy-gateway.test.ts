import assert from 'node:assert/strict';
import { test } from 'node:test';
import { HumanMessage } from '@langchain/core/messages';
import { createVault } from 'flare-redact';
import { createPrivacyGateway } from '../src/privacy/privacy-gateway.js';
import { createLangGraphModel } from '../src/agent/graph/model-factory.js';
import { config } from '../src/config.js';

const external = { provider: 'openai' } as any;

test('approved SQL schema metadata is preserved only when explicitly trusted for that invocation', async () => {
  const relation = 'public.attendance_devamsiz_deliveries';
  const flareVault = createVault({ preset: 'llm', enable: ['high_entropy'], redactKeys: true, allow: [], terms: [] });
  assert.notEqual(flareVault.redact(relation), relation);

  const privacy = createPrivacyGateway();
  let outbound = '';
  await privacy.invoke({ invoke: async (messages: unknown) => { outbound = JSON.stringify(messages); return 'ok'; } },
    [new HumanMessage(`Approved schema: ${relation}; employee email: ali@example.test`)], undefined, 'planner', external,
    { schema: relation, capabilities: 'approved-schema', metricUnits: 'units', businessContext: 'verified metadata' });
  assert.match(outbound, new RegExp(relation.replaceAll('.', '\\.')));
  assert.doesNotMatch(outbound, /ali@example\.test/u);
});

test('external requests are masked and answer references restore locally', async () => {
  const privacy = createPrivacyGateway();
  privacy.setDestination(external);
  const evidence = privacy.protectEvidence(
    { employee: 'Ahmet Yılmaz', employeeId: '102938' },
    {
      type: 'object',
      properties: {
        employee: { type: 'string', 'x-sitepilot-security': 'personal' },
        employeeId: { type: 'string', 'x-sitepilot-security': 'personal' },
      },
    },
  );
  let outbound = '';
  const response = await privacy.invoke(
    {
      invoke: async (messages: unknown) => {
        outbound = JSON.stringify(messages);
        const token = evidence.match(/⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]+⟧/)?.[0];
        return `Employee ${token}`;
      },
    },
    [new HumanMessage(`Question: who? Evidence: ${evidence}; email ali@example.test`)],
    undefined,
    'answer',
    external,
  );
  assert.doesNotMatch(outbound, /Ahmet Yılmaz|102938|ali@example\.test/);
  assert.match(outbound, /⟦VALUE:STRING:/);
  assert.equal(privacy.restoreForAnswer(response), 'Employee Ahmet Yılmaz');
  const metrics = privacy.snapshotMetrics();
  assert.equal(metrics.providerTrust, 'EXTERNAL');
  assert.ok(metrics.maskedValueCount > 0);
  assert.ok(metrics.restoredValueCount > 0);
  assert.doesNotMatch(JSON.stringify(metrics), /Ahmet Yılmaz|102938|ali@example\.test/);
});

test('the shared gateway masks lowercase Turkish identity spellings with correct source offsets', () => {
  for (const name of ['omar yılmaz', 'ömer yilmaz']) {
    const privacy = createPrivacyGateway();
    const protectedText = privacy.protectIdentityText(`🧭 ${name}: 2026 overtime`);
    assert.doesNotMatch(protectedText, new RegExp(name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'iu'));
    assert.match(protectedText, /^🧭 ⟦VALUE:STRING:/u);
    assert.match(privacy.restoreForTool(protectedText) as string, new RegExp(name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'iu'));
  }
  const privacy = createPrivacyGateway();
  const twoNames = privacy.protectIdentityText('omar yılmaz and ahmet yıLmaz overtime');
  assert.doesNotMatch(twoNames, /omar yılmaz|ahmet yıLmaz/iu);
  assert.equal((twoNames.match(/⟦VALUE:STRING:/g) ?? []).length, 2);
});

test('privacy controls independently disable reversible masking and answer restoration', () => {
  const schema = {
    type: 'object',
    properties: { employee: { type: 'string', 'x-sitepilot-security': 'personal' } },
  };
  const maskingOff = createPrivacyGateway({ rules: [], sensitiveTerms: [], maskingEnabled: false });
  maskingOff.setDestination(external);
  const redacted = maskingOff.protectEvidence({ employee: 'Synthetic Person' }, schema);
  assert.equal(JSON.parse(redacted).employee, '[REDACTED]');
  assert.doesNotMatch(redacted, /Synthetic Person/);
  assert.equal(maskingOff.mask('Synthetic Person', { classification: 'PERSONAL' }), '[REDACTED]');

  const unmaskingOff = createPrivacyGateway({ rules: [], sensitiveTerms: [], unmaskingEnabled: false });
  unmaskingOff.setDestination(external);
  const protectedValue = JSON.parse(unmaskingOff.protectEvidence({ employee: 'Synthetic Person' }, schema));
  assert.match(protectedValue.employee, /^⟦VALUE:STRING:/);
  assert.deepEqual(unmaskingOff.restoreForAnswer(protectedValue), { employee: '[REDACTED]' });
});

test('credential-like input is never restored into a model answer', async () => {
  const privacy = createPrivacyGateway();
  let outbound = '';
  const response = await privacy.invoke(
    {
      invoke: async (messages: unknown) => {
        outbound = JSON.stringify(messages);
        const token = outbound.match(/\[FR_[^\]]+\]/)?.[0];
        return `Credential ${token}`;
      },
    },
    [new HumanMessage('password=synthetic-only-secret')],
    undefined,
    'answer',
    external,
  );
  assert.doesNotMatch(outbound, /synthetic-only-secret/);
  assert.match(outbound, /⟦VALUE:(?:STRING|NUMBER|DATE):|FR_/);
  assert.equal(privacy.restoreForAnswer(response), 'Credential [REDACTED]');
  assert.doesNotMatch(privacy.restoreForAnswer(response), /synthetic-only-secret/);
});

test('trusted local Ollama uses the approved endpoint trust classification', async () => {
  config.approvedLocalModelEndpoints = ['http://ollama:11434'];
  const privacy = createPrivacyGateway();
  const local = { provider: 'ollama', ollamaUrl: 'http://ollama:11434' } as any;
  privacy.setDestination(local);
  let outbound = '';
  await privacy.invoke(
    {
      invoke: async (messages: unknown) => {
        outbound = JSON.stringify(messages);
        return 'ok';
      },
    },
    [new HumanMessage('Ahmet Yılmaz employee ID 102938')],
    undefined,
    'answer',
    local,
  );
  assert.equal(privacy.snapshotMetrics().providerTrust, 'LOCAL');
});

test('approved Ollama host is trusted and an unapproved remote Ollama host is masked', async () => {
  const approvedEndpoints = config.approvedLocalModelEndpoints;
  try {
    config.approvedLocalModelEndpoints = ['http://ollama:11434'];
    const privacy = createPrivacyGateway();
    let outbound = '';
    const local = { provider: 'ollama', ollamaUrl: 'http://ollama:11434' } as any;
    privacy.setDestination(local);
    await privacy.invoke(
      {
        invoke: async (input: unknown) => {
          outbound = JSON.stringify(input);
          return 'ok';
        },
      },
      [new HumanMessage('Ahmet Yılmaz email ali@example.test')],
      undefined,
      'answer',
      local,
    );
    assert.equal(privacy.snapshotMetrics().providerTrust, 'LOCAL');

    local.ollamaUrl = 'http://unapproved.internal:11434';
    privacy.setDestination(local);
    outbound = '';
    await privacy.invoke(
      {
        invoke: async (input: unknown) => {
          outbound = JSON.stringify(input);
          return 'ok';
        },
      },
      [new HumanMessage('Ahmet Yılmaz email ali@example.test')],
      undefined,
      'answer',
      local,
    );
    assert.equal(privacy.snapshotMetrics().providerTrust, 'EXTERNAL');
  } finally {
    config.approvedLocalModelEndpoints = approvedEndpoints;
  }
});

test('the serialized OpenAI transport payload contains protected synthetic values only', async () => {
  const privacy = createPrivacyGateway();
  const external = {
    provider: 'openai',
    model: 'synthetic-test',
    apiKey: 'synthetic-api-key',
    ollamaThink: false,
  } as any;
  privacy.setDestination(external);
  const employeeEvidence = privacy.protectEvidence(
    { employeeId: '102938' },
    { type: 'object', properties: { employeeId: { type: 'string', 'x-sitepilot-security': 'personal' } } },
  );
  let outbound = '';
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    outbound = String(init?.body ?? '');
    return new Response(
      JSON.stringify({
        id: 'chatcmpl-synthetic',
        object: 'chat.completion',
        created: 1,
        model: 'synthetic-test',
        choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  }) as typeof fetch;
  try {
    await privacy.invoke(
      createLangGraphModel(external),
      [new HumanMessage(`Employee Ahmet Yılmaz, ID ${employeeEvidence}, email ali@example.test`)],
      undefined,
      'answer',
      external,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
  assert.doesNotMatch(outbound, /Ahmet Yılmaz|102938|ali@example\.test/);
  assert.match(outbound, /⟦VALUE:(?:STRING|NUMBER|DATE):/);
});

test('external prompt policies block before invoking a provider', async () => {
  const privacy = createPrivacyGateway({
    rules: [
      {
        id: 'prompt-block',
        name: 'Block external prompts',
        enabled: true,
        action: 'BLOCK',
        source: 'prompt',
      },
    ],
    sensitiveTerms: [],
  });
  let invoked = false;
  await assert.rejects(
    privacy.invoke(
      {
        invoke: async () => {
          invoked = true;
          return 'unexpected';
        },
      },
      [new HumanMessage('synthetic safe prompt')],
      undefined,
      'answer',
      external,
    ),
    /PRIVACY_REQUEST_BLOCKED/,
  );
  assert.equal(invoked, false);
});
