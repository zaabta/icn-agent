// Structural hint only. Never use this to authorize data or assert intent coverage.
export function isScalarAggregateCandidate(entry: {
  name: string; result: unknown; scope?: { tenantId: string; userId: string };
  execution?: { status: string; evidence: { authorization: string; completeness: string } };
}, principal: { tenantId: string; userId: string }): boolean {
  if (entry.name !== 'sql_analytics' || entry.scope?.tenantId !== principal.tenantId ||
      entry.scope?.userId !== principal.userId || entry.execution?.status !== 'completed' ||
      entry.execution.evidence.authorization !== 'authorized' || entry.execution.evidence.completeness !== 'complete') return false;
  const r = entry.result as { resultScope?: string; limitReached?: boolean; contextTruncated?: boolean;
    rowCount?: number; rows?: Record<string, unknown>[]; columns?: { name: string; classification: string; type: string }[];
    sqlReview?: { decision?: string }; provenance?: { shape?: { grouped?: boolean; distinct?: boolean; offsetPresent?: boolean; nestedSelectCount?: number } } } | null;
  const shape = r?.provenance?.shape;
  if (!r || r.sqlReview?.decision !== 'accept' || r.resultScope !== 'all_matching' || r.limitReached !== false || r.contextTruncated ||
      !shape || shape.grouped !== false || shape.distinct !== false || shape.offsetPresent !== false || shape.nestedSelectCount !== 0 ||
      r.rowCount !== 1 || r.rows?.length !== 1 || r.columns?.length !== 1) return false;
  const c = r.columns[0];
  const value = r.rows[0]?.[c.name];
  return c.classification === 'AGGREGATE' && ['number', 'integer'].includes(c.type) &&
    (typeof value === 'number' || typeof value === 'string') && /^-?\d+(?:\.\d+)?$/.test(String(value));
}
