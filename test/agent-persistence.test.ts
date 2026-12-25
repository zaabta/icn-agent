import assert from 'node:assert/strict';
import test from 'node:test';
import { AgentService } from '../src/agent/agent.service.js';
import { config } from '../src/config.js';

test('unverified fallback is saved as failed and excluded from conversation evidence', async () => {
  const updates: any[] = [];
  let savedContext = 0;
  const transaction = {
    message: {
      updateMany: async (args: unknown) => {
        updates.push(args);
      },
    },
    conversation: { update: async () => undefined },
  };
  const service = Object.create(AgentService.prototype) as any;
  service.prisma = {
    ...transaction,
    conversationContext: { upsert: true },
    $transaction: async (callback: (tx: typeof transaction) => Promise<void>) => callback(transaction),
  };
  service.conversationContext = {
    saveTurn: async () => {
      savedContext++;
    },
  };

  await service.saveAssistant(
    'conversation',
    'message',
    'Could not verify',
    undefined,
    { tenantId: 'tenant', userId: 'user' },
    [],
    false,
    'failed',
  );

  assert.equal(updates[0].data.status, 'failed');
  assert.equal(updates[0].data.stage, 'failed');
  assert.equal(savedContext, 0);
});

test('verified evidence references are persisted with the assistant message', async () => {
  let update: any;
  const transaction = {
    message: { updateMany: async (args: any) => { update = args; } },
    conversation: { update: async () => undefined },
  };
  const service = Object.create(AgentService.prototype) as any;
  service.prisma = {
    ...transaction,
    $transaction: async (operations: unknown[]) => operations,
  };
  const evidenceReferences = [{
    claimIndex: 0,
    evidenceIds: ['E1'],
    citationIds: ['C1'],
    sources: [{ citationId: 'C1', documentId: 'doc-a', filename: 'pricing.md', sourceRef: 'Section 2', chunkIndex: 3 }],
  }];

  await service.saveAssistant('conversation', 'message', 'The price is listed in the file.', undefined, undefined, [], false, 'completed', evidenceReferences);

  assert.deepEqual(update.data.evidenceReferences, evidenceReferences);
});

test('SQL analytics evidence is validated before persistence and restored for follow-up context', async () => {
  const originalUrl = config.semanticDatabaseUrl;
  const evidence = {
    toolId: 'sql_analytics', version: 1, input: { task: 'Count reports.' },
    data: { rows: [{ report_count: '12' }] }, classification: 'AGGREGATE', capturedAt: new Date().toISOString(),
  };
  let saved: unknown;
  const service = Object.create(AgentService.prototype) as any;
  service.conversationContext = { setToolEvidence: async (_id: string, _principal: unknown, value: unknown) => { saved = value; } };

  try {
    config.semanticDatabaseUrl = undefined;
    assert.deepEqual(service.parseToolEvidence([evidence]), []);

    config.semanticDatabaseUrl = 'postgresql://readonly@localhost/atomic_ai_test';
    assert.deepEqual(service.parseToolEvidence([evidence]), [], 'unscoped SQL evidence is never authorized');
    const scope = { tenantId: 'tenant', userId: 'user' };
    const authorized = { ...evidence, scope, execution: { status: 'completed', evidence: {
      authorization: 'authorized', execution: 'completed', completeness: 'complete',
      intentSatisfied: false, answerVerified: 'unverified', reason: 'all_matching_rows_returned',
    } } };
    await service.persistToolEvidence('conversation', scope, [authorized]);
    assert.deepEqual(saved, [authorized]);
  } finally {
    config.semanticDatabaseUrl = originalUrl;
  }
});
