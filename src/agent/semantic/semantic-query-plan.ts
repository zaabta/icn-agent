import { z } from 'zod';
import type { SqlSchema, SqlRelationship } from './sql-query-validator.js';

const field = z.string().min(1).max(200);
export const semanticQueryPlanSchema = z.object({
  source: field,
  dimensions: z.array(field).max(8),
  measure: z.object({ operation: z.enum(['count', 'sum', 'avg', 'min', 'max']), column: field.nullable() }).strict(),
  filters: z.array(z.object({ column: field, operator: z.enum(['=', '<>', '<', '>', '<=', '>=']), value: z.string().max(250) }).strict()).max(16),
  top: z.number().int().min(1).max(100).nullable(),
  direction: z.enum(['asc', 'desc']).optional(),
  partitionBy: z.array(field).max(7).optional(),
  withTies: z.boolean().optional(),
}).strict();
export type SemanticQueryPlan = z.infer<typeof semanticQueryPlanSchema>;

// Only representational limitations may fall back to the validated SQL path.
export class UnsupportedSemanticPlanError extends Error {
  constructor() { super('SQL_SEMANTIC_PLAN_UNSUPPORTED'); }
}

// Compile only the supported aggregate subset. All SQL still passes the existing AST validator.
export function compileSemanticQueryPlan(plan: SemanticQueryPlan, schema: SqlSchema, relationships: readonly SqlRelationship[], maxRows: number) {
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
  const partitions = plan.partitionBy ?? [];
  partitions.forEach(resolve);
  if (new Set(partitions).size !== partitions.length || partitions.some(key => !plan.dimensions.includes(key))) return fail();
  if ((partitions.length || plan.withTies || plan.direction !== undefined) && plan.top === null) return fail();
  if (partitions.length && partitions.length >= dimensions.length) return fail();
  const measure = plan.measure;
  const m = measure.column === null ? null : resolve(measure.column);
  const parameters: string[] = [];
  const casts: Record<string, string> = { text: 'text', integer: 'integer', numeric: 'numeric', number: 'numeric', boolean: 'boolean', date: 'date', timestamptz: 'timestamptz' };
  const predicates = plan.filters.map(f => {
    const c = resolve(f.column);
    if (!Object.hasOwn(casts, c.type)) return fail();
    parameters.push(f.value);
    return `${c.sql} ${f.operator} $${parameters.length}::${casts[c.type]}`;
  });
  if (measure.operation === 'count' ? m !== null : !m || m.rel !== plan.source || !['integer', 'numeric', 'number'].includes(m.type)) throw new UnsupportedSemanticPlanError();
  const aggregate = measure.operation === 'count' ? 'COUNT(*)' : `${measure.operation.toUpperCase()}(${m!.sql})`;
  if (new Set(plan.dimensions).size !== plan.dimensions.length) throw new UnsupportedSemanticPlanError();
  const labels = plan.dimensions.map((key, i) => `dimension_${i + 1}_${key.split('.').at(-1)!}`.slice(0, 63));
  const projections = dimensions.map((d, i) => `${d.sql} AS ${ident(labels[i]!)}`);
  projections.push(`${aggregate} AS ${measure.operation === 'count' ? 'row_count' : 'measure_value'}`);
  const measureAlias = measure.operation === 'count' ? 'row_count' : 'measure_value';
  const limit = plan.top ?? maxRows;
  if (!Number.isInteger(limit) || limit < 1 || limit > maxRows) return fail();
  if (plan.top !== null && !dimensions.length) throw new UnsupportedSemanticPlanError();
  const ordering = labels.map(label => `${ident(label)} ASC`);
  const direction = plan.direction === 'asc' ? 'ASC' : 'DESC';
  if (plan.top !== null) ordering.unshift(`${measureAlias} ${direction} NULLS LAST`);
  if (plan.top !== null && (partitions.length || plan.withTies)) {
    const partitionLabels = partitions.map(key => ident(labels[plan.dimensions.indexOf(key)]!));
    const output = [...labels.map(ident), measureAlias];
    const outputProjections = output.map(column => `${column} AS ${column}`);
    const partition = partitionLabels.length ? `PARTITION BY ${partitionLabels.join(', ')} ` : '';
    const rankOrder = [`${measureAlias} ${direction} NULLS LAST`, ...(!plan.withTies ? labels.map(label => `${ident(label)} ASC`) : [])];
    const rankFunction = plan.withTies ? 'RANK' : 'ROW_NUMBER';
    parameters.push(String(plan.top));
    const sql = `WITH grouped_values AS (SELECT ${projections.join(', ')} FROM ${relation(plan.source)} AS s0 ${joins.join(' ')}${predicates.length ? ` WHERE ${predicates.join(' AND ')}` : ''} GROUP BY ${dimensions.map(d => d.sql).join(', ')}), ranked_values AS (SELECT ${outputProjections.join(', ')}, ${rankFunction}() OVER (${partition}ORDER BY ${rankOrder.join(', ')}) AS semantic_rank FROM grouped_values WHERE ${measureAlias} IS NOT NULL) SELECT ${outputProjections.join(', ')}, semantic_rank AS semantic_rank FROM ranked_values WHERE semantic_rank <= $${parameters.length}::integer ORDER BY ${[...partitionLabels.map(label => `${label} ASC`), 'semantic_rank ASC', ...labels.filter(label => !partitions.includes(plan.dimensions[labels.indexOf(label)]!)).map(label => `${ident(label)} ASC`)].join(', ')} LIMIT ${maxRows}`;
    return { sql, parameters };
  }
  const sql = `SELECT ${projections.join(', ')} FROM ${relation(plan.source)} AS s0 ${joins.join(' ')}${predicates.length ? ` WHERE ${predicates.join(' AND ')}` : ''}${dimensions.length ? ` GROUP BY ${dimensions.map(d => d.sql).join(', ')} ORDER BY ${ordering.join(', ')}` : ''} LIMIT ${limit}`;
  return { sql, parameters };
}
