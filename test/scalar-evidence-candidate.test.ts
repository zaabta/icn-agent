import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isScalarAggregateCandidate } from '../src/agent/semantic/scalar-evidence-candidate.js';
const principal = { tenantId: 't', userId: 'u' };
const result = { resultScope: 'all_matching', limitReached: false, rowCount: 1, rows: [{ total: '740725.25' }], columns: [{ name: 'total', classification: 'AGGREGATE', type: 'number' }], sqlReview: { decision: 'accept' }, provenance: { shape: { grouped: false, distinct: false, offsetPresent: false, nestedSelectCount: 0 } } };
const entry = { name: 'sql_analytics', scope: principal, execution: { status: 'completed', evidence: { authorization: 'authorized', completeness: 'complete' } }, result };
test('complete reviewed scalar is a structural candidate only', () => {
  assert.equal(isScalarAggregateCandidate(entry, principal), true);
  assert.equal(isScalarAggregateCandidate(entry, { ...principal, userId: 'other' }), false);
  for (const change of [{ limitReached: true }, { rows: [{ total: null }] }, { contextTruncated: true }, { sqlReview: undefined }, { provenance: undefined }, { provenance: { shape: { ...result.provenance.shape, grouped: true } } }]) {
    assert.equal(isScalarAggregateCandidate({ ...entry, result: { ...result, ...change } }, principal), false);
  }
});
