import { processEvidence } from './evidence-processor.js';

export type ScalarMeasure = { evidenceId: string } & ({ kind: 'difference' | 'percentage'; from: string; to: string; rowIndex: number } | { kind: 'sum' | 'avg' | 'min' | 'max' | 'count' | 'distinct_count'; field: string });
type Plan = { operation: string; localMeasure?: ScalarMeasure; evidenceAssessment?: { status: string; evidenceIds: string[] } };
type State = { route: string; principal: { tenantId: string; userId: string }; toolResults: readonly { name: string; result: unknown; scope?: { tenantId: string; userId: string }; execution?: { status: string; evidence: { authorization: string; completeness: string } } }[] };
type Policy = { authorizeLocalDerivation(fields: readonly string[], path: string, values?: readonly unknown[]): boolean | 'local_policy_term_match' | 'local_policy_field_denied' | 'local_policy_output_denied' | 'local_policy_invalid_path'; protectDerivedMeasure(value: number, fields: readonly string[], path: string, values?: readonly unknown[]): string | undefined };
const skip = (reason: string) => ({ status: 'skipped' as const, reason });
// Preserve the existing authorization gates. Diagnostics contain no operands or field names.
export function evaluateLocalMeasure(state: State, plan: Plan, preparedCount: number, privacy: Policy) {
  const local = plan.localMeasure;
  if (state.route !== 'workspace' || plan.operation !== 'respond') return skip('not_workspace_response');
  if (!local) return skip('not_selected');
  if (plan.evidenceAssessment?.status !== 'sufficient' || !plan.evidenceAssessment.evidenceIds.includes(local.evidenceId)) return skip('assessment');
  if (state.toolResults.length !== 1) return skip('raw_selection_count');
  if (preparedCount !== 1) return skip('prepared_selection_count');
  if (local.evidenceId !== 'T1') return skip('selection_id');
  if ('from' in local && (local.rowIndex !== 0 || local.from === local.to)) return skip('pair_selection');
  const entry = state.toolResults[0];
  if (entry.name !== 'sql_analytics') return skip('tool');
  if (entry.scope?.tenantId !== state.principal.tenantId || entry.scope?.userId !== state.principal.userId) return skip('scope');
  if (!entry.execution) return skip('missing_execution');
  if (entry.execution.status !== 'completed' || entry.execution.evidence.authorization !== 'authorized' || entry.execution.evidence.completeness !== 'complete') return skip('execution');
  const raw = entry.result as { resultScope?: string; limitReached?: boolean; contextTruncated?: boolean; rowCount?: number; rows?: Record<string, unknown>[]; columns?: { name: string; type: string; classification: string }[] } | undefined;
  if (raw?.resultScope !== 'all_matching' || raw.limitReached !== false || raw.contextTruncated || !Array.isArray(raw.rows) || raw.rowCount !== raw.rows.length || raw.rows.length < 1 || raw.rows.length > 100 || ('from' in local && raw.rows.length !== 1)) return skip('coverage');
  const names = 'from' in local ? [local.from, local.to] : [local.field];
  const counting = local.kind === 'count' || local.kind === 'distinct_count';
  if (!names.every(name => raw.columns?.some(column => column.name === name && (counting
    ? ['AGGREGATE', 'INTERNAL'].includes(column.classification) && (local.kind === 'distinct_count' ? column.type === 'string' : ['string', 'number', 'integer', 'boolean'].includes(column.type))
    : column.classification === 'AGGREGATE' && ['number', 'integer'].includes(column.type))))) return skip('column_contract');
  const fields = 'from' in local ? names.map(name => `rows[0].${name}`) : raw.rows.map((_, index) => `rows[${index}].${local.field}`);
  const values = 'from' in local ? names.map(name => raw.rows![0]![name]) : raw.rows.map(row => row[local.field]);
  // COUNT uses a non-null projected witness; it never counts hidden entities.
  if (counting && values.some(v => v === undefined || (v !== null && !['string', 'number', 'boolean'].includes(typeof v)) ||
      (typeof v === 'number' && !Number.isFinite(v)) || (typeof v === 'string' && /ICN_|ICNCELL_|⟦VALUE:|\[FR_|\[REDACTED/i.test(v)))) return skip('column_contract');
  if (local.kind === 'count' && values.some(v => v === null)) return skip('column_contract');
  const path = `derived.${local.kind}.${names.join('.')}`;
  const authorization = privacy.authorizeLocalDerivation(fields, path, values);
  if (authorization !== true) return skip(typeof authorization === 'string' ? authorization : 'local_policy_field_denied');
  const computed = processEvidence({ rows: raw.rows, complete: true }, local);
  if (computed.status !== 'ok' || computed.value === undefined) return skip('calculation_unavailable');
  const value = privacy.protectDerivedMeasure(computed.value, fields, path, values);
  if (value === undefined) return skip('local_policy_output_denied');
  return { status: 'ok' as const, kind: local.kind, value };
}
