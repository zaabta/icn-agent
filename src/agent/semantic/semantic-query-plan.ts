import { z } from 'zod';
import { approvedPersonnelIdentityColumn, fold, personnelIdPattern } from './local-personnel-identity.js';
import type { SqlSchema, SqlRelationship } from './sql-query-validator.js';
import { FM_ORGANIZATION_FIELDS } from './atomic-sql-business-context.js';

const field = z.string().min(1).max(200);
const filter = z.object({ column: field, operator: z.enum(['=', '<>', '<', '>', '<=', '>=']), value: z.string().max(250) }).strict();
export const semanticQueryPlanSchema = z.object({
  source: field,
  dimensions: z.array(field).max(8),
  measure: z.object({ operation: z.enum(['count', 'sum', 'avg', 'min', 'max', 'lookup']), column: field.nullable() }).strict(),
  filters: z.array(filter).max(16),
  periodComparison: z.object({
    firstLabel: z.string().trim().min(1).max(100), firstFilters: z.array(filter).min(1).max(8),
    secondLabel: z.string().trim().min(1).max(100), secondFilters: z.array(filter).min(1).max(8),
  }).strict().optional(),
  top: z.number().int().min(1).max(100).nullable(),
  direction: z.enum(['asc', 'desc']).optional(),
  partitionBy: z.array(field).max(7).optional(),
  withTies: z.boolean().optional(),
  identity: z.object({ column: field, reference: z.string().max(200).nullable(), references: z.array(z.string().max(200)).min(2).max(32).optional(), include: z.boolean() }).strict().optional(),
  cohort: z.object({
    key: field,
    organization: z.object({ label: z.string().trim().min(1).max(250), level: z.enum(['department', 'division', 'unspecified']).default('unspecified'),
      scope: z.enum(['monthly', 'master']).default('monthly') }).strict().optional(),
  }).strict().optional(),
  having: z.object({ operator: z.enum(['>', '>=', '<', '<=']), value: z.string().max(250) }).strict().optional(),
}).strict();
export type SemanticQueryPlan = z.infer<typeof semanticQueryPlanSchema>;

// Only representational limitations may fall back to the validated SQL path.
export class UnsupportedSemanticPlanError extends Error {
  constructor() { super('SQL_SEMANTIC_PLAN_UNSUPPORTED'); }
}

// Resolve only the requested organization within the requested period/population.
// The caller executes these ordinary grouped plans through the same validated,
// read-only SQL service. Labels never leave the request-local tool.
export async function resolveCohortOrganization(
  plan: SemanticQueryPlan,
  loadLabels: (column: string, filters: SemanticQueryPlan['filters']) => Promise<{ rows: Record<string, unknown>[]; rowCount: number; limitReached: boolean }>,
): Promise<SemanticQueryPlan> {
  if (!plan.cohort) return plan;
  const fail = (): never => { throw new Error('SQL_SEMANTIC_PLAN_INVALID'); };
  const orgColumns: readonly string[] = [...Object.values(FM_ORGANIZATION_FIELDS).flatMap(fields => Object.values(fields)),
    'public.personnel.department', 'public.personnel.division'];
  // A model must not bypass canonical resolution by supplying an organization filter.
  if (plan.filters.some(f => orgColumns.includes(f.column))) return fail();
  if (plan.filters.length > 15 && plan.cohort.organization) return fail();
  const org = plan.cohort.organization;
  if (!org) return plan;
  if (plan.source !== 'public.fm_monthly_records' || /\[REDACTED\]|⟦VALUE:|\[FR_/i.test(org.label)) return fail();
  const normalize = (s: string) => fold(s).replace(/\s+/g, '');
  const name = normalize(org.label);
  if (!name) return fail();
  const fields = FM_ORGANIZATION_FIELDS[org.scope];
  const columns = org.level === 'unspecified' ? Object.values(fields) : [fields[org.level]];
  const matches = (await Promise.all(columns.map(async column => {
    const result = await loadLabels(column, plan.filters);
    if (result.limitReached !== false || result.rowCount !== result.rows.length) return fail();
    const alias = 'dimension_1_' + column.split('.').at(-1);
    return result.rows.flatMap(row => {
      const label = row[alias];
      return typeof label === 'string' && normalize(label) === name ? [{ column, label }] : [];
    });
  }))).flat();
  if (matches.length !== 1) return fail();
  const match = matches[0]!;
  return { ...plan, cohort: { key: plan.cohort.key }, filters: [...plan.filters, { column: match.column, operator: '=', value: match.label }] };
}

// Compile only the supported aggregate subset. All SQL still passes the existing AST validator.
export function compileSemanticQueryPlan(plan: SemanticQueryPlan, schema: SqlSchema, relationships: readonly SqlRelationship[], maxRows: number,
  identityContext?: { authorized: boolean; references: ReadonlyMap<string, { id: string }> }) {
  const fail = (): never => { throw new Error('SQL_SEMANTIC_PLAN_INVALID'); };
  const ident = (s: string) => { if (!/^[a-z_][a-z0-9_]*$/.test(s)) return fail(); return `"${s}"`; };
  const relation = (s: string) => { if (!Object.hasOwn(schema, s) || s.split('.').length !== 2) return fail(); return s.split('.').map(ident).join('.'); };
  const aliases = new Map<string, string>([[plan.source, 's0']]);
  const joins: string[] = [];
  relation(plan.source);
  const resolve = (key: string) => {
    const parts = key.split('.');
    if (parts.length !== 3) return fail();
    const rel = parts.slice(0, 2).join('.');
    const col = parts[2]!;
    relation(rel);
    const entry = schema[rel]!.columns[col];
    if (!Object.hasOwn(schema[rel]!.columns, col) || !entry?.selectable || entry.classification === 'PERSONAL') return fail();
    if (!aliases.has(rel)) {
      const edges = relationships.filter(r => r.cardinality === 'many-to-one' && r.many === plan.source && r.one === rel && !r.castToTextOrigin);
      if (edges.length !== 1) return fail();
      const keys = edges[0]!.columns.split('=');
      const left = keys.find(k => k.startsWith(plan.source + '.'));
      const right = keys.find(k => k.startsWith(rel + '.'));
      if (!left || !right || keys.length !== 2) return fail();
      const alias = `s${aliases.size}`;
      aliases.set(rel, alias);
      joins.push(`LEFT JOIN ${relation(rel)} AS ${alias} ON s0.${ident(left.split('.').at(-1)!)} = ${alias}.${ident(right.split('.').at(-1)!)}`);
    }
    return { sql: `${aliases.get(rel)}.${ident(col)}`, type: entry.type, rel };
  };
  const dimensions = plan.dimensions.map(resolve);
  const labels = plan.dimensions.map((key, i) => `dimension_${i + 1}_${key.split('.').at(-1)!}`.slice(0, 63));
  const parameters: string[] = [];
  const casts: Record<string, string> = { text: 'text', integer: 'integer', numeric: 'numeric', number: 'numeric', boolean: 'boolean', date: 'date', timestamptz: 'timestamptz' };
  const predicates = plan.filters.map(f => {
    const c = resolve(f.column);
    if (!Object.hasOwn(casts, c.type)) return fail();
    parameters.push(f.value);
    return `${c.sql} ${f.operator} $${parameters.length}::${casts[c.type]}`;
  });
  let identitySql: string | undefined;
  if (plan.identity) {
    const { column, reference, include, references } = plan.identity;
    const boundedLookup = Boolean(references?.length);
    if (boundedLookup && (plan.source !== 'public.personnel' || column !== 'public.personnel.id' ||
        plan.measure.operation !== 'lookup' || !include || reference !== null || plan.filters.length ||
        new Set(references).size !== references!.length)) return fail();
    const parts = column.split('.');
    if (!identityContext?.authorized ||
        !approvedPersonnelIdentityColumn(plan.source, column, include, schema, relationships, boundedLookup) ||
        (!boundedLookup && include === (reference !== null))) return fail();
    identitySql = `${aliases.get(plan.source)}.${ident(parts[2]!)}`;
    if (references?.length) {
      const ids = references.map(ref => identityContext.references.get(ref)?.id);
      if (ids.some(id => !id || !personnelIdPattern.test(id)) || new Set(ids).size !== ids.length) return fail();
      predicates.push('(' + ids.map(id => {
        parameters.push(id!);
        return `${identitySql} = $${parameters.length}::uuid`;
      }).join(' OR ') + ')');
    } else if (reference !== null) {
      const resolved = identityContext.references.get(reference);
      if (!resolved || !personnelIdPattern.test(resolved.id)) throw new Error('SQL_SEMANTIC_IDENTITY_REFERENCE_INVALID');
      parameters.push(resolved.id);
      predicates.push(`${identitySql} = $${parameters.length}::uuid`);
    }
  }
  const partitions = plan.partitionBy ?? [];
  partitions.forEach(resolve);
  if (new Set(partitions).size !== partitions.length || partitions.some(key => !plan.dimensions.includes(key))) return fail();
  if ((partitions.length || plan.withTies || plan.direction !== undefined) && plan.top === null) return fail();
  if (partitions.length && partitions.length >= dimensions.length && !plan.identity?.include) return fail();
  const measure = plan.measure;
  if (measure.operation === 'lookup') {
    if (measure.column !== null || plan.source !== 'public.personnel' ||
        (!plan.identity?.reference && !plan.identity?.references?.length) || (plan.identity.include && !plan.identity.references?.length) || !dimensions.length ||
        dimensions.some(d => d.rel !== plan.source) || new Set(plan.dimensions).size !== dimensions.length ||
        plan.top !== null || plan.periodComparison || plan.cohort || plan.having || partitions.length || plan.direction || plan.withTies)
      return fail();
    return {
      sql: `SELECT ${plan.identity.references?.length ? identitySql + ' AS ' + ident('personnel_ref') + ', ' : ''}${dimensions.map((d, i) => `${d.sql} AS ${ident(labels[i]!)}`).join(', ')} FROM ${relation(plan.source)} AS s0 WHERE ${predicates.join(' AND ')} LIMIT ${maxRows}`,
      parameters,
    };
  }
  const m = measure.column === null ? null : resolve(measure.column);
  if (measure.operation === 'count' ? m !== null : !m || m.rel !== plan.source || !['integer', 'numeric', 'number'].includes(m.type)) throw new UnsupportedSemanticPlanError();
  const aggregate = measure.operation === 'count' ? 'COUNT(*)' : `${measure.operation.toUpperCase()}(${m!.sql})`;
  if (plan.cohort) {
    // Aggregate once per protected personnel key; only the count leaves the CTE.
    if (plan.cohort.organization || plan.identity || dimensions.length || plan.top !== null || plan.periodComparison ||
        partitions.length || plan.direction || plan.withTies || !plan.having || !m ||
        plan.filters.some(f => f.column === measure.column) ||
        !approvedPersonnelIdentityColumn(plan.source, plan.cohort.key, false, schema, relationships) ||
        !/^[-+]?\d+(?:\.\d+)?$/.test(plan.having.value)) return fail();
    const key = 's0.' + ident(plan.cohort.key.split('.').at(-1)!);
    predicates.push(key + ' IS NOT NULL');
    parameters.push(plan.having.value);
    const threshold = parameters.length;
    parameters.push('0');
    // Empty scope or all-NULL measures return no row, not a misleading zero.
    const sql = `WITH cohort_values AS (SELECT ${key} AS cohort_key, ${aggregate} AS cohort_value FROM ${relation(plan.source)} AS s0 ${joins.join(' ')} WHERE ${predicates.join(' AND ')} GROUP BY ${key}) SELECT COUNT(*) FILTER (WHERE cohort_value ${plan.having.operator} $${threshold}::numeric) AS personnel_count FROM cohort_values WHERE cohort_value IS NOT NULL HAVING COUNT(*) > $${parameters.length}::integer LIMIT ${maxRows}`;
    return { sql, parameters };
  }
  if (plan.periodComparison) {
    if (plan.identity?.include || plan.top !== null || plan.having || partitions.length || plan.direction || plan.withTies) throw new UnsupportedSemanticPlanError();
    const comparison = plan.periodComparison;
    const firstByKey = new Map(comparison.firstFilters.map(({ column, operator, value }) => [`${column}:${operator}`, value]));
    const secondByKey = new Map(comparison.secondFilters.map(({ column, operator, value }) => [`${column}:${operator}`, value]));
    const firstSignature = [...firstByKey.keys()].sort();
    const secondSignature = [...secondByKey.keys()].sort();
    const periodColumns = new Set(firstSignature.map((item) => item.slice(0, item.lastIndexOf(':'))));
    if (firstByKey.size !== comparison.firstFilters.length || secondByKey.size !== comparison.secondFilters.length ||
        !firstSignature.length || JSON.stringify(firstSignature) !== JSON.stringify(secondSignature) ||
        firstSignature.every((key) => firstByKey.get(key) === secondByKey.get(key)) ||
        [...periodColumns].some((column) => plan.filters.some((item) => item.column === column))) return fail();
    const periodPredicate = (items: typeof comparison.firstFilters) => items.map((item) => {
      const resolved = resolve(item.column);
      if (resolved.rel !== plan.source || !['integer', 'date', 'timestamptz'].includes(resolved.type) || !Object.hasOwn(casts, resolved.type)) return fail();
      parameters.push(item.value);
      return `${resolved.sql} ${item.operator} $${parameters.length}::${casts[resolved.type]}`;
    }).join(' AND ');
    const firstPredicate = periodPredicate(comparison.firstFilters);
    const secondPredicate = periodPredicate(comparison.secondFilters);
    predicates.push(`((${firstPredicate}) OR (${secondPredicate}))`);
    const groups = dimensions.map((dimension, index) => `${dimension.sql} AS ${ident(labels[index]!)}`);
    const grouped = `SELECT ${[...groups, `${aggregate} FILTER (WHERE ${firstPredicate}) AS first_value`, `${aggregate} FILTER (WHERE ${secondPredicate}) AS second_value`].join(', ')} FROM ${relation(plan.source)} AS s0 ${joins.join(' ')}${predicates.length ? ` WHERE ${predicates.join(' AND ')}` : ''}${dimensions.length ? ` GROUP BY ${dimensions.map((dimension) => dimension.sql).join(', ')}` : ''}`;
    parameters.push(comparison.firstLabel);
    const firstLabelParameter = parameters.length;
    parameters.push(comparison.secondLabel);
    const secondLabelParameter = parameters.length;
    parameters.push('0');
    const zeroParameter = parameters.length;
    parameters.push('100');
    const scaleParameter = parameters.length;
    const output = [
      ...labels.map((label) => `period_values.${ident(label)} AS ${ident(label)}`),
      `$${firstLabelParameter}::text AS first_period_label`, 'period_values.first_value AS first_period_value',
      `$${secondLabelParameter}::text AS second_period_label`, 'period_values.second_value AS second_period_value',
      '(period_values.second_value - period_values.first_value) AS difference',
      `((period_values.second_value - period_values.first_value)::numeric / NULLIF(period_values.first_value, $${zeroParameter}::numeric) * $${scaleParameter}::numeric) AS percentage_change`,
    ];
    const sql = `WITH period_values AS (${grouped}) SELECT ${output.join(', ')} FROM period_values${labels.length ? ` ORDER BY ${labels.map((label) => `period_values.${ident(label)} ASC`).join(', ')}` : ''} LIMIT ${maxRows}`;
    return { sql, parameters };
  }
  if (plan.having) {
    if (measure.operation === 'count' || !/^[-+]?\d+(?:\.\d+)?$/.test(plan.having.value)) return fail();
    parameters.push(plan.having.value);
  }
  if (new Set(plan.dimensions).size !== plan.dimensions.length) throw new UnsupportedSemanticPlanError();
  const projections = dimensions.map((d, i) => `${d.sql} AS ${ident(labels[i]!)}`);
  if (plan.identity?.include) projections.push(`${identitySql} AS ${ident('personnel_ref')}`);
  projections.push(`${aggregate} AS ${measure.operation === 'count' ? 'row_count' : 'measure_value'}`);
  const measureAlias = measure.operation === 'count' ? 'row_count' : 'measure_value';
  const limit = plan.top ?? maxRows;
  if (!Number.isInteger(limit) || limit < 1 || limit > maxRows) return fail();
  if (plan.top !== null && !dimensions.length && !plan.identity?.include) throw new UnsupportedSemanticPlanError();
  const ordering = labels.map(label => `${ident(label)} ASC`);
  const direction = plan.direction === 'asc' ? 'ASC' : 'DESC';
  if (plan.top !== null) ordering.unshift(`${measureAlias} ${direction} NULLS LAST`);
  if (plan.top !== null && (partitions.length || plan.withTies || plan.identity?.include)) {
    const partitionLabels = partitions.map(key => ident(labels[plan.dimensions.indexOf(key)]!));
    const output = [...labels.map(ident), ...(plan.identity?.include ? [ident('personnel_ref')] : []), measureAlias];
    const outputProjections = output.map(column => `${column} AS ${column}`);
    const partition = partitionLabels.length ? `PARTITION BY ${partitionLabels.join(', ')} ` : '';
    const rankOrder = [`${measureAlias} ${direction} NULLS LAST`, ...(!plan.withTies ? [...labels.map(label => `${ident(label)} ASC`), ...(plan.identity?.include ? [`${ident('personnel_ref')} ASC`] : [])] : [])];
    const rankFunction = plan.withTies ? 'RANK' : 'ROW_NUMBER';
    const groups = [...dimensions.map(d => d.sql), ...(plan.identity?.include && identitySql ? [identitySql] : [])];
    const having = plan.having ? ` HAVING ${aggregate} ${plan.having.operator} $${parameters.length}::numeric` : '';
    const topParameter = parameters.length + 1;
    parameters.push(String(plan.top));
    const sql = `WITH grouped_values AS (SELECT ${projections.join(', ')} FROM ${relation(plan.source)} AS s0 ${joins.join(' ')}${predicates.length ? ` WHERE ${predicates.join(' AND ')}` : ''} GROUP BY ${groups.join(', ')}${having}), ranked_values AS (SELECT ${outputProjections.join(', ')}, ${rankFunction}() OVER (${partition}ORDER BY ${rankOrder.join(', ')}) AS semantic_rank FROM grouped_values WHERE ${measureAlias} IS NOT NULL) SELECT ${outputProjections.join(', ')}, semantic_rank AS semantic_rank FROM ranked_values WHERE semantic_rank <= $${topParameter}::integer ORDER BY ${[...partitionLabels.map(label => `${label} ASC`), 'semantic_rank ASC', ...labels.filter(label => !partitions.includes(plan.dimensions[labels.indexOf(label)]!)).map(label => `${ident(label)} ASC`)].join(', ')} LIMIT ${maxRows}`;
    return { sql, parameters };
  }
  const groups = [...dimensions.map(d => d.sql), ...(plan.identity?.include && identitySql ? [identitySql] : [])];
  const having = plan.having ? ` HAVING ${aggregate} ${plan.having.operator} $${parameters.length}::numeric` : '';
  const sql = `SELECT ${projections.join(', ')} FROM ${relation(plan.source)} AS s0 ${joins.join(' ')}${predicates.length ? ` WHERE ${predicates.join(' AND ')}` : ''}${groups.length ? ` GROUP BY ${groups.join(', ')}` : ''}${having}${groups.length ? ` ORDER BY ${ordering.join(', ')}` : ''} LIMIT ${limit}`;
  return { sql, parameters };
}
