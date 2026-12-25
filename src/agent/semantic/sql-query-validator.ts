import { deriveSqlSemanticContract, type SqlSemanticContract } from './sql-semantic-contract.js';
import { describeExecutionShape, type SqlExecutionShape } from './execution-provenance.js';
import { parse } from 'libpg-query';
import { personnelIdPattern } from './local-personnel-identity.js';
import { ATOMIC_SQL_RELATIONS, ATOMIC_SQL_SCHEMA } from './atomic-sql-business-context.js';

export type SqlRelation = {
  columns: Record<string, { type: string; databaseType?: string; classification: 'INTERNAL' | 'AGGREGATE' | 'PERSONAL'; selectable: boolean }>;
};
export type SqlRelationship =
  | { columns: string; cardinality: 'one-to-one' }
  | { columns: string; cardinality: 'many-to-one'; many: string; one: string; castToTextOrigin?: string };
export type SqlSchema = Record<string, SqlRelation>;
export type SqlParameter = string | null;
export type SqlIdentityAuthorization = Readonly<{
  column: string; outputAlias: string; include: boolean; ids: readonly string[];
  requestId: string; tenantId: string; userId: string; source: string;
}>;
export type TextEqualityBinding = { relation: string; column: string; parameterIndex: number };
export type ValidatedSql = {
  textEqualityBindings: TextEqualityBinding[];
  sql: string;
  parameters: SqlParameter[];
  limit: number;
  hasOrdering: boolean;
  executionShape: SqlExecutionShape;
  semanticContract?: SqlSemanticContract;
  resultStructure: { ordering: Array<{ column: string | null; direction: 'asc' | 'desc' | 'unknown' }>; grouped: boolean; distinct: boolean };
  columns: Array<{ name: string; type: string; format?: string; classification: 'INTERNAL' | 'AGGREGATE' }>;
};
export type SqlStructureSummary = {
  statementCount: number;
  statementTypes: string[];
  relations: string[];
  columns: string[];
  unapprovedRelationCount: number;
  cteCount: number;
  joinCount: number;
  functions: string[];
  operators: string[];
  casts: string[];
  parameterCount: number;
  literalCount: number;
  wildcardCount: number;
};

type Node = Record<string, any>;
type Source = { scalarAggregate?: boolean; columns: Map<string, Set<string>>; types?: Map<string, { type: string; format?: string }>; classifications?: Map<string, 'INTERNAL' | 'AGGREGATE'>; relations?: Set<string>; uniqueColumns?: Set<string>; uniqueKeys?: string[][]; periodKeys?: Map<string, string>; directColumns?: Map<string, string>; authorizedIdentityRankColumns?: Set<string> };
type Scope = { outputOrigins?: Map<string, Set<string>>; aliases: Map<string, Source>; ctes: Map<string, Source>; usingColumns: Set<string> };

const MAX_SQL_LENGTH = 24_000;
const MAX_PARAMETERS = 32;
const MAX_COLUMNS = 32;
const MAX_ROWS = 100;
const MAX_AST_DEPTH = 32;
const MAX_AST_NODES = 10_000;
const READ_ONLY_FUNCTIONS = new Set([
  'abs', 'avg', 'ceil', 'ceiling', 'coalesce', 'count', 'date_part', 'date_trunc', 'dense_rank',
  'first_value', 'floor', 'greatest', 'last_value', 'least', 'lag', 'lead', 'lower', 'make_date',
  'max', 'min', 'nullif', 'ntile', 'rank', 'row_number', 'round', 'sum', 'trim', 'upper',
  'jsonb_array_length', 'jsonb_typeof', 'stddev', 'stddev_pop', 'stddev_samp', 'variance', 'var_pop', 'var_samp', 'corr',
]);
const OPERATORS = new Set(['=', '<>', '!=', '<', '>', '<=', '>=', '+', '-', '*', '/', '%', '||', 'LIKE', 'ILIKE', 'BETWEEN', 'NOT BETWEEN']);
const TYPES = new Set(['bigint', 'bool', 'boolean', 'date', 'decimal', 'double precision', 'float4', 'float8', 'int2', 'int4', 'int8', 'integer', 'numeric', 'real', 'smallint', 'text', 'timestamp', 'timestamp without time zone', 'timestamp with time zone', 'timestamptz', 'varchar']);
const EXPRESSION_NODES = new Set([
  'A_Expr', 'A_Const', 'A_Star', 'BoolExpr', 'BooleanTest', 'CaseExpr', 'CaseWhen', 'CoalesceExpr',
  'ColumnRef', 'FuncCall', 'MinMaxExpr', 'NullIfExpr', 'NullTest', 'ParamRef', 'SQLValueFunction',
  'SortBy', 'String', 'SubLink', 'TypeCast', 'TypeName', 'WindowDef',
]);
const SELECT_FIELDS = new Set([
  'targetList', 'fromClause', 'whereClause', 'groupClause', 'havingClause', 'sortClause', 'limitCount',
  'limitOffset', 'limitOption', 'op', 'withClause', 'distinctClause', 'windowClause', 'lockingClause',
  'intoClause', 'valuesLists', 'larg', 'rarg', 'all',
]);
const ALLOWED_RELATIONS = new Set<string>(ATOMIC_SQL_RELATIONS);
const VERIFIED_JOINS = new Map([
  [pair('report_assistant.reports.id', 'public.daily_reports.id'), { cardinality: 'many-to-one', many: 'report_assistant.reports', one: 'public.daily_reports', castToTextOrigin: 'public.daily_reports.id' }],
  [pair('public.daily_reports.department_id', 'public.departments.id'), { many: 'public.daily_reports', one: 'public.departments', cardinality: 'many-to-one' }],
  [pair('public.fm_monthly_records.personnel_id', 'public.personnel.id'), { many: 'public.fm_monthly_records', one: 'public.personnel', cardinality: 'many-to-one' }],
  [pair('public.attendance_devamsiz_deliveries.run_id', 'public.attendance_devamsiz_runs.id'), { many: 'public.attendance_devamsiz_deliveries', one: 'public.attendance_devamsiz_runs', cardinality: 'many-to-one' }],
  [pair('public.attendance_devamsiz_deliveries.recipient_id', 'public.attendance_notification_recipients.id'), { many: 'public.attendance_devamsiz_deliveries', one: 'public.attendance_notification_recipients', cardinality: 'many-to-one' }],
  [pair('public.attendance_recipient_assignments.recipient_id', 'public.attendance_notification_recipients.id'), { many: 'public.attendance_recipient_assignments', one: 'public.attendance_notification_recipients', cardinality: 'many-to-one' }],
] as const);

// Shared generation contract; authorization remains enforced by the validator.
export function getAtomicSqlCapabilities(relationships: readonly SqlRelationship[] = getApprovedSqlRelationships()) {
  return {
    functions: [...READ_ONLY_FUNCTIONS], operators: [...OPERATORS], casts: [...TYPES],
    maxParameters: MAX_PARAMETERS, maxRows: MAX_ROWS, maxColumns: MAX_COLUMNS,
    relationships,
    restrictions: ['No set operations (UNION, INTERSECT, EXCEPT)', 'No recursive CTEs',
      'No cast modifiers or array casts', 'Bind expression constants', 'No unverified joins; exception: explicit CROSS JOIN of two independently validated ungrouped scalar aggregate results (no row-level join)', 'No expression subqueries; use CTEs', 'Join keys must be direct columns except the exact UUID-to-text cast declared by a verified relationship; right key must retain proven uniqueness', 'No source column alias lists or lateral subqueries',
      'Protected keys may be grouped in internal CTEs and tested with direct IS NOT NULL predicates; never project them in final output or use them in other filters or window definitions',
      'Use selectable category labels for window partitions; use conditional aggregates on nonprotected fields for internal identity cohorts',
      'Every projection including CTE projections requires an explicit alias'],
  };
}

export function getApprovedSqlRelationships(): SqlRelationship[] {
  return [...VERIFIED_JOINS].map(([columns, rule]) => ({ columns, ...rule }));
}

function pair(left: string, right: string) { return [left, right].sort().join('='); }
function record(value: unknown): value is Node { return Boolean(value && typeof value === 'object' && !Array.isArray(value)); }
function oneNode(value: unknown): [string, Node] | undefined {
  if (!record(value)) return undefined;
  const keys = Object.keys(value);
  return keys.length === 1 && /^[A-Z][A-Za-z0-9_]*$/.test(keys[0]!) && record(value[keys[0]!])
    ? [keys[0]!, value[keys[0]!] as Node]
    : undefined;
}
function str(value: unknown) {
  const node = oneNode(value);
  return node?.[0] === 'String' && typeof node[1].sval === 'string' ? node[1].sval : undefined;
}
function fail(code: string, fieldPath?: string, astNodeType?: string): never {
  throw Object.assign(new Error(code), { code, ...(fieldPath ? { fieldPath } : {}), ...(astNodeType ? { astNodeType } : {}) });
}
function safePath(value: string) { return /^[a-z_][a-z0-9_.]{0,95}$/i.test(value) ? value : 'query'; }

export async function validateAtomicSql(
  sql: string,
  parameters: SqlParameter[],
  schema: SqlSchema,
  relationships: readonly SqlRelationship[] = getApprovedSqlRelationships(),
  identity?: SqlIdentityAuthorization,
): Promise<ValidatedSql> {
  if (typeof sql !== 'string' || !sql.trim() || sql.length > MAX_SQL_LENGTH) fail('SQL_LENGTH_INVALID');
  if (!Array.isArray(parameters) || parameters.length > MAX_PARAMETERS || parameters.some((item) => item !== null && typeof item !== 'string')) fail('SQL_PARAMETERS_INVALID');
  let parsed: any;
  try { parsed = await parse(sql); } catch { fail('SQL_PARSE_FAILED'); }
  if (parsed?.version == null || Math.floor(Number(parsed.version) / 10_000) !== 16) fail('SQL_PARSER_VERSION_MISMATCH');
  if (!Array.isArray(parsed.stmts) || parsed.stmts.length !== 1) fail('SQL_SINGLE_SELECT_REQUIRED');
  const root = parsed.stmts[0]?.stmt;
  if (!record(root) || Object.keys(root).length !== 1 || !root.SelectStmt) fail('SQL_SELECT_REQUIRED');

  // UUID casts are not a general SQL capability. Authorize the exact AST node
  // only when it binds a granted UUID to its direct protected identity column.
  const pendingUuidCasts = new Set<Node>();
  const uuidParameterCast = (value: unknown): Node | undefined => {
    const cast = oneNode(value);
    return cast?.[0] === 'TypeCast' && typeName(cast[1].typeName) === 'uuid' &&
      oneNode(cast[1].arg)?.[0] === 'ParamRef' ? cast[1] : undefined;
  };
  const directIdentityParameter = (value: unknown) =>
    oneNode(value)?.[0] === 'ParamRef' ? oneNode(value)![1] : uuidParameterCast(value)?.arg.ParamRef;

  if (identity?.include && identity.ids.length) {
    const select = root.SelectStmt;
    const where = oneNode(select.whereClause);
    const args = where?.[0] === 'BoolExpr' && where[1].boolop === 'OR_EXPR' ? where[1].args : [];
    const indices: number[] = [];
    if (identity.source !== 'public.personnel' || identity.column !== 'public.personnel.id' ||
        select.fromClause?.length !== 1 || select.fromClause[0]?.RangeVar?.schemaname !== 'public' ||
        select.fromClause[0]?.RangeVar?.relname !== 'personnel' || select.withClause || select.groupClause ||
        !Array.isArray(args) || args.length !== identity.ids.length) fail('SQL_PERSONAL_FILTER_NOT_ALLOWED');
    for (const arg of args) {
      const expr = oneNode(arg);
      if (expr?.[0] !== 'A_Expr' || operatorName(expr[1]) !== '=' || !expr[1].lexpr?.ColumnRef ||
          !directIdentityParameter(expr[1].rexpr)) fail('SQL_PERSONAL_FILTER_NOT_ALLOWED');
      const fields = expr[1].lexpr.ColumnRef.fields;
      const alias = select.fromClause[0].RangeVar.alias?.aliasname ?? 'personnel';
      if (fields?.length !== 2 || fields[0]?.String?.sval !== alias || fields[1]?.String?.sval !== 'id') fail('SQL_PERSONAL_FILTER_NOT_ALLOWED');
      indices.push(directIdentityParameter(expr[1].rexpr).number);
    }
    if (new Set(indices).size !== identity.ids.length || parameters.length !== identity.ids.length ||
        indices.some(index => !identity.ids.includes(parameters[index - 1] ?? '')) ||
        new Set(indices.map(index => parameters[index - 1])).size !== identity.ids.length) fail('SQL_PERSONAL_FILTER_NOT_ALLOWED');
  }

  const verifiedJoins = new Map(relationships.map((rule) => [rule.columns, rule]));
  const usedParams = new Set<number>();
  const parameterOccurrences = new Map<number, number>();
  const textEqualityBindings: TextEqualityBinding[] = [];
  let finalResultLimit: number | undefined;
  let visitedNodes = 0;
  const visitExpression = (value: unknown, scope: Scope, outputAliases = new Set<string>(), depth = 0, fieldPath = 'query'): Set<string> => {
    if (depth > MAX_AST_DEPTH) fail('SQL_AST_DEPTH_EXCEEDED');
    if (Array.isArray(value)) return new Set(value.flatMap((item, index) => [...visitExpression(item, scope, outputAliases, depth + 1, `${fieldPath}[${index}]`)]));
    if (!record(value)) return new Set();
    const current = oneNode(value);
    if (current) {
      const [kind, node] = current;
      visitedNodes++;
      if (visitedNodes > MAX_AST_NODES) fail('SQL_AST_NODE_LIMIT_EXCEEDED');
      if (kind === 'ColumnRef') {
        if (node.fields?.some((field: unknown) => oneNode(field)?.[0] === 'A_Star')) fail('SQL_WILDCARD_NOT_ALLOWED', fieldPath, 'A_Star');
        return resolveColumn(node, scope, outputAliases);
      }
      if (kind === 'A_Star') fail('SQL_WILDCARD_NOT_ALLOWED', fieldPath, kind);
      if (kind === 'A_Const') fail('SQL_LITERAL_NOT_ALLOWED', fieldPath, kind);
      if (kind === 'ParamRef') {
        const index = Number(node.number);
        if (!Number.isInteger(index) || index < 1 || index > parameters.length) fail('SQL_PARAMETER_REFERENCE_INVALID');
        usedParams.add(index);
        parameterOccurrences.set(index, (parameterOccurrences.get(index) ?? 0) + 1);
        return new Set();
      }
      if (kind === 'FuncCall') {
        validateFunction(node);
        if (node.over && expressionHasProtectedOrigin(node.over, scope) && !isAuthorizedIdentityWindow(node, scope)) fail('SQL_PERSONAL_GROUPING_NOT_ALLOWED');
        return unionOrigins(Object.entries(node).map(([key, item]) => visitExpression(item, scope, outputAliases, depth + 1, `${fieldPath}.${key}`)));
      }
      if (kind === 'A_Expr') {
        validateOperator(node);
        const list = oneNode(node.rexpr);
        if (list?.[0] === 'List') {
          if (!['AEXPR_IN', 'AEXPR_BETWEEN', 'AEXPR_NOT_BETWEEN'].includes(String(node.kind)) ||
              !Array.isArray(list[1].items) || !list[1].items.length ||
              Object.keys(list[1]).some((key) => key !== 'items')) fail('SQL_AST_NODE_NOT_ALLOWED', fieldPath, 'List');
          if (node.kind !== 'AEXPR_IN' && list[1].items.length !== 2) fail('SQL_OPERATOR_NOT_ALLOWED');
          return unionOrigins([
            visitExpression(node.lexpr, scope, outputAliases, depth + 1, `${fieldPath}.lexpr`),
            visitExpression(list[1].items, scope, outputAliases, depth + 1, `${fieldPath}.rexpr.items`),
          ]);
        }
      }
      if (kind === 'TypeCast') validateCast(node);
      if (kind === 'SQLValueFunction' && !['SVFOP_CURRENT_DATE', 'SVFOP_CURRENT_TIMESTAMP'].includes(String(node.op)))
        fail('SQL_FUNCTION_NOT_ALLOWED');
      if (kind === 'SubLink') {
        fail('SQL_SUBQUERY_FORM_NOT_ALLOWED', fieldPath, kind);
      }
      if (!EXPRESSION_NODES.has(kind)) fail('SQL_AST_NODE_NOT_ALLOWED', safePath(kind));
      if (kind === 'String' || kind === 'TypeName') return new Set();
      return unionOrigins(Object.entries(node).map(([key, item]) => visitExpression(item, scope, outputAliases, depth + 1, `${fieldPath}.${key}`)));
    }
    return unionOrigins(Object.entries(value).map(([key, item]) => visitExpression(item, scope, outputAliases, depth + 1, `${fieldPath}.${key}`)));
  };

  const validateSelect = (select: Node, outer: Scope, depth: number, requireLimit: boolean, finalOutput: boolean): Source => {
    if (depth > MAX_AST_DEPTH) fail('SQL_AST_DEPTH_EXCEEDED');
    for (const key of Object.keys(select)) if (!SELECT_FIELDS.has(key)) fail('SQL_SELECT_FIELD_NOT_ALLOWED', safePath(key));
    if (select.all || select.intoClause || select.lockingClause || select.valuesLists || select.larg || select.rarg || select.op !== 'SETOP_NONE')
      fail('SQL_SELECT_OPERATION_NOT_ALLOWED');
    if (select.limitOption !== undefined && !['LIMIT_OPTION_DEFAULT', 'LIMIT_OPTION_COUNT'].includes(select.limitOption)) fail('SQL_LIMIT_OPTION_NOT_ALLOWED');

    const ctes = new Map(outer.ctes);
    const withClause = select.withClause;
    if (withClause !== undefined && (!record(withClause) || !Array.isArray(withClause.ctes))) fail('SQL_CTE_FORM_NOT_ALLOWED');
    if (withClause) {
      const clause = withClause as Node;
      if (clause.recursive || !Array.isArray(clause.ctes)) fail('SQL_RECURSIVE_CTE_NOT_ALLOWED');
      for (const entry of clause.ctes) {
        const ctePair = oneNode(entry);
        if (ctePair?.[0] !== 'CommonTableExpr') fail('SQL_CTE_FORM_NOT_ALLOWED');
        const cte = ctePair[1];
        if (typeof cte.ctename !== 'string' || ctes.has(cte.ctename)) fail('SQL_CTE_NAME_INVALID');
        const queryPair = oneNode(cte.ctequery);
        if (queryPair?.[0] !== 'SelectStmt') fail('SQL_CTE_MUST_BE_SELECT');
        const source = validateSelect(queryPair[1], { ...outer, ctes }, depth + 1, false, false);
        const aliases = queryOutputNames(queryPair[1]);
        const cteNames = Array.isArray(cte.aliascolnames) ? cte.aliascolnames.map(str) : [];
        if (cteNames.length && (new Set(cteNames).size !== cteNames.length || cteNames.length !== aliases.length || cteNames.some((name) => !name))) fail('SQL_CTE_COLUMN_ALIAS_INVALID');
        const mapped = new Map<string, Set<string>>();
        const mappedTypes = new Map<string, { type: string; format?: string }>();
        const mappedUnique = new Set<string>();
        const mappedDirect = new Map<string, string>();
        const mappedPeriods = new Map<string, string>();
        const mappedClassifications = new Map<string, 'INTERNAL' | 'AGGREGATE'>();
        const mappedIdentityRanks = new Set<string>();
        (cteNames.length ? cteNames as string[] : aliases).forEach((name, index) => {
          mapped.set(name, source.columns.get(aliases[index]!) ?? new Set());
          if (source.uniqueColumns?.has(aliases[index]!)) mappedUnique.add(name);
          const direct = source.directColumns?.get(aliases[index]!);
          if (direct) mappedDirect.set(name, direct);
          const period = source.periodKeys?.get(aliases[index]!);
          if (period) mappedPeriods.set(name, period);
          const type = source.types?.get(aliases[index]!);
          if (type) mappedTypes.set(name, type);
          mappedClassifications.set(name, source.classifications?.get(aliases[index]!) ?? 'INTERNAL');
          if (source.authorizedIdentityRankColumns?.has(aliases[index]!)) mappedIdentityRanks.add(name);
        });
        ctes.set(cte.ctename, { scalarAggregate: source.scalarAggregate, columns: mapped, types: mappedTypes, classifications: mappedClassifications, relations: source.relations, uniqueColumns: mappedUnique, directColumns: mappedDirect, periodKeys: mappedPeriods, uniqueKeys: source.uniqueKeys?.map(key => key.map(column => (cteNames.length ? cteNames as string[] : aliases)[aliases.indexOf(column)]!)), authorizedIdentityRankColumns: mappedIdentityRanks });
      }
    }

    const scope: Scope = { aliases: new Map(), ctes, usingColumns: new Set() };
    const sources: Source[] = [];
    if (!Array.isArray(select.fromClause) || !select.fromClause.length) fail('SQL_SOURCE_REQUIRED', 'fromClause', 'SelectStmt');
    if (select.fromClause.length !== 1) fail('SQL_CROSS_JOIN_NOT_ALLOWED');
    for (const item of select.fromClause) sources.push(readFrom(item, scope, depth + 1));
    const targetList = select.targetList;
    if (!Array.isArray(targetList) || targetList.length < 1 || targetList.length > MAX_COLUMNS) fail('SQL_PROJECTION_INVALID');
    const names = queryOutputNames(select);
    const nonemptyNames = names.filter(Boolean);
    if (names.some((name) => Boolean(name) && !/^[A-Za-z][A-Za-z0-9_]{0,63}$/.test(name)) || new Set(nonemptyNames).size !== nonemptyNames.length)
      fail('SQL_OUTPUT_ALIAS_REQUIRED', 'targetList', 'ResTarget');
    const aliases = new Set(names);
    for (const [index, target] of targetList.entries()) {
      const item = oneNode(target);
      if (item?.[0] !== 'ResTarget' || !item[1].name) fail('SQL_OUTPUT_ALIAS_REQUIRED', `targetList[${index}]`, item?.[0] ?? 'ResTarget');
      visitExpression(item[1].val, scope, new Set(), depth + 1, `targetList.${safePath(item[1].name)}`);
      const origins = expressionOrigins(item[1].val, scope);
      if (finalOutput && [...origins].some(isProtectedOrigin) && !isAuthorizedIdentityAggregate(item[1].val, origins, scope) &&
          !isAuthorizedIdentityProjection(item[1].val, item[1].name, origins, scope) &&
          !isAuthorizedIdentityRankProjection(item[1].val, item[1].name, origins, scope))
        fail('SQL_PROTECTED_COLUMN_PROJECTION', safePath(item[1].name), 'ResTarget');
    }
    scope.outputOrigins = new Map(names.map((name, index) => [name, expressionOrigins(targetList[index]!.ResTarget.val, scope)]));
    if (select.whereClause !== undefined) {
      visitExpression(select.whereClause, scope, new Set(), depth + 1);
      if (hasForbiddenProtectedFilter(select.whereClause, scope, identity)) fail('SQL_PERSONAL_FILTER_NOT_ALLOWED', 'whereClause', 'WhereClause');
      collectTextEqualities(select.whereClause, scope);
    }
    if (select.havingClause !== undefined) {
      visitExpression(select.havingClause, scope, aliases, depth + 1);
      if (expressionHasProtectedOrigin(select.havingClause, scope, aliases)) fail('SQL_PERSONAL_FILTER_NOT_ALLOWED', 'havingClause', 'HavingClause');
    }
    if (select.groupClause !== undefined) {
      visitExpression(select.groupClause, scope, aliases, depth + 1);
      if (finalOutput && expressionHasProtectedOrigin(select.groupClause, scope, aliases) &&
          !(identity?.include && (select.groupClause as unknown[]).every(item => directIdentityOrigin(item, scope, identity.column))))
        fail('SQL_PERSONAL_GROUPING_NOT_ALLOWED', 'groupClause', 'GroupClause');
    }
    for (const key of ['distinctClause', 'windowClause']) if (select[key] !== undefined) {
      if (key === 'windowClause') fail('SQL_WINDOW_FORM_NOT_ALLOWED');
      visitExpression(select[key], scope, aliases, depth + 1);
      if (finalOutput && expressionHasProtectedOrigin(select[key], scope, aliases)) fail('SQL_PERSONAL_GROUPING_NOT_ALLOWED', key, key === 'distinctClause' ? 'DistinctClause' : 'WindowDef');
    }
    if (select.sortClause !== undefined) {
      visitExpression(select.sortClause, scope, aliases, depth + 1);
      if (finalOutput && expressionHasProtectedOrigin(select.sortClause, scope, aliases) && !isAuthorizedIdentityRankSort(select.sortClause, scope))
        fail('SQL_PERSONAL_SORT_NOT_ALLOWED', 'sortClause', 'SortClause');
    }
    if (select.limitCount !== undefined) {
      const limit = validateLimit(select.limitCount, parameters, usedParams, MAX_ROWS, 'limitCount');
      if (finalOutput) finalResultLimit = limit;
    }
    else if (requireLimit) fail('SQL_RESULT_LIMIT_REQUIRED');
    if (select.limitOffset !== undefined) validateLimit(select.limitOffset, parameters, usedParams, 1_000, 'limitOffset', true);
    const directColumns = new Map<string, string>();
    const authorizedIdentityRankColumns = new Set<string>();
    const uniqueColumns = new Set<string>();
    const periodKeys = new Map<string, string>();
    const uniqueKeys: string[][] = [];
    for (const [index, name] of names.entries()) {
      const expression = targetList[index]!.ResTarget.val;
      if (names[index] === 'semantic_rank' && isAuthorizedIdentityRankingWindow(expression, scope)) authorizedIdentityRankColumns.add(names[index]!);
      const period = periodKey(expression, scope);
      if (period) periodKeys.set(name, period);
      const ref = directReference(expression, scope);
      if (!ref) continue;
      const origin = ref.source.directColumns?.get(ref.column);
      if (origin) directColumns.set(name, origin);
      // A single direct GROUP BY key is unique in the grouped result, not in the fact table.
      const group = Array.isArray(select.groupClause) && select.groupClause.length === 1
        ? directReference(select.groupClause[0], scope) : undefined;
      if (origin && group && group.source === ref.source && group.column === ref.column &&
          !isProtectedOrigin(origin)) uniqueColumns.add(name);
      if (scope.aliases.size === 1 && !select.groupClause && !select.havingClause &&
          !targetList.some((target: unknown) => containsAggregate(target)) && ref.source.uniqueColumns?.has(ref.column)) uniqueColumns.add(name);
    }
    if (Array.isArray(select.groupClause) && select.groupClause.length > 1) {
      const key: string[] = [];
      for (const group of select.groupClause) {
        const ref = directReference(group, scope);
        const period = periodKey(group, scope);
        const name = names.find((name, index) => {
          const expr = targetList[index]!.ResTarget.val;
          const projected = directReference(expr, scope);
          return ref ? Boolean(projected && ref.source === projected.source && ref.column === projected.column && directColumns.has(name) && !isProtectedOrigin(directColumns.get(name)!))
            : Boolean(period && periodKeys.get(name) === period && expressionSignature(group) === expressionSignature(expr));
        });
        if (!name) { key.length = 0; break; }
        key.push(name);
      }
      if (key.length === select.groupClause.length) uniqueKeys.push([...new Set(key)]);
    }
    return {
      // Only direct, non-window scalar aggregate projections prove exactly one row.
      // LIMIT 1, DISTINCT, or a grouped result never establish this property.
      scalarAggregate: !select.groupClause && !select.havingClause && !select.distinctClause &&
        !select.windowClause && !select.limitCount && !select.limitOffset && targetList.every((target: any) => {
          const call = oneNode(target.ResTarget.val);
          return call?.[0] === 'FuncCall' && !call[1].over &&
            ['sum', 'count', 'avg', 'min', 'max'].includes((call[1].funcname ?? []).map(str).join('.'));
        }),
      directColumns, uniqueColumns, uniqueKeys, periodKeys, authorizedIdentityRankColumns,
      columns: new Map(names.map((name, index) => {
        const value = targetList[index]!.ResTarget.val;
        const origins = expressionOrigins(value, scope);
        return [name, isAuthorizedIdentityAggregate(value, origins, scope) ? new Set<string>() : origins];
      })),
      types: new Map(names.map((name, index) => [name, inferType(targetList[index]!.ResTarget.val, scope, schema)])),
      classifications: new Map(names.map((name, index) => [name, expressionClassification(targetList[index]!.ResTarget.val, scope)])),
      relations: new Set(sources.flatMap((source) => [...(source.relations ?? [])])),
    };
  };

  const rootSource = validateSelect(root.SelectStmt, { aliases: new Map(), ctes: new Map(), usingColumns: new Set() }, 0, true, true);
  if (pendingUuidCasts.size) fail('SQL_CAST_NOT_ALLOWED');
  if (usedParams.size !== parameters.length || [...usedParams].some((index) => !usedParams.has(index))) fail('SQL_PARAMETER_COUNT_MISMATCH');
  for (let i = 1; i <= parameters.length; i++) if (!usedParams.has(i)) fail('SQL_PARAMETER_COUNT_MISMATCH');
  const targetList = root.SelectStmt.targetList as any[];
  const columns = targetList.map((entry) => {
    const target = entry.ResTarget as Node;
    const name = String(target.name);
    const inferred = rootSource.types?.get(name) ?? { type: 'string' };
    return {
      name,
      type: inferred.type,
      ...(inferred.format ? { format: inferred.format } : {}),
      classification: rootSource.classifications?.get(name) ?? 'INTERNAL',
    };
  });
  if (finalResultLimit === undefined) fail('SQL_RESULT_LIMIT_REQUIRED');
  const ordering: ValidatedSql['resultStructure']['ordering'] = (root.SelectStmt.sortClause ?? []).map((entry: unknown) => {
    const sort = oneNode(entry)?.[1];
    const ref = oneNode(sort?.node);
    const fields = ref?.[0] === 'ColumnRef' ? ref[1].fields : undefined;
    const name = Array.isArray(fields) && fields.length === 1 ? str(fields[0]) : undefined;
    // Only identify unambiguous projected aliases. Other expressions remain unknown.
    const column = name && columns.some((item) => item.name === name) ? name : null;
    const direction = sort?.sortby_dir === 'SORTBY_DESC' ? 'desc' :
      sort?.sortby_dir === 'SORTBY_ASC' || sort?.sortby_dir === 'SORTBY_DEFAULT' || sort?.sortby_dir === undefined ? 'asc' : 'unknown';
    return { column, direction };
  });
  return { sql, parameters, textEqualityBindings: textEqualityBindings.filter(binding => parameterOccurrences.get(binding.parameterIndex + 1) === 1), limit: finalResultLimit, hasOrdering: ordering.length > 0, columns,
    executionShape: describeExecutionShape(root, parameters.length),
    semanticContract: deriveSqlSemanticContract(root, parameters, schema),
    resultStructure: { ordering, grouped: Boolean(root.SelectStmt.groupClause?.length), distinct: Boolean(root.SelectStmt.distinctClause?.length) } };

  function readFrom(value: unknown, scope: Scope, depth: number): Source {
    if (depth > MAX_AST_DEPTH) fail('SQL_AST_DEPTH_EXCEEDED');
    const current = oneNode(value);
    if (!current) fail('SQL_FROM_FORM_NOT_ALLOWED');
    const [kind, node] = current;
    if (kind === 'RangeVar') {
      if (node.alias?.colnames?.length) fail('SQL_SOURCE_COLUMN_ALIAS_NOT_ALLOWED');
      if (node.catalogname || node.schemaname && node.schemaname !== 'public' && node.schemaname !== 'report_assistant') fail('SQL_SCHEMA_NOT_ALLOWED');
      const tableName = String(node.relname ?? '');
      const cte = !node.schemaname ? scope.ctes.get(tableName) : undefined;
      if (cte) {
        const alias = String(node.alias?.aliasname ?? tableName);
        if (scope.aliases.has(alias)) fail('SQL_ALIAS_DUPLICATE');
        const reference = { ...cte };
        scope.aliases.set(alias, reference);
        return reference;
      }
      const relation = `${node.schemaname ?? ''}.${tableName}`;
      if (!node.schemaname) fail('SQL_SCHEMA_REQUIRED', safePath(tableName));
      if (!ALLOWED_RELATIONS.has(relation)) fail('SQL_RELATION_NOT_ALLOWED', safePath(relation));
      const metadata = schema[relation];
      if (!metadata) fail('SQL_RELATION_NOT_IN_CATALOG', safePath(relation));
      const columns = new Map(Object.entries(metadata.columns).map(([name]) => [name, new Set([`${relation}.${name}`])]));
      const types = new Map(Object.entries(metadata.columns).map(([name, column]) => [name, {
        type: /date|timestamp/i.test(column.type) ? 'string' : /int|numeric|decimal|real|double/i.test(column.type) ? 'number' : /bool/i.test(column.type) ? 'boolean' : 'string',
        ...(column.type.toLowerCase() === 'date' ? { format: 'date' } : /timestamp/i.test(column.type) ? { format: 'date-time' } : {}),
      }]));
      const uniqueColumns = new Set<string>();
      for (const rule of relationships) for (const origin of rule.columns.split('=')) {
        if (origin.startsWith(`${relation}.`) && (rule.cardinality === 'one-to-one' || rule.one === relation))
          uniqueColumns.add(origin.slice(relation.length + 1));
      }
      const source: Source = { columns, types, uniqueColumns, directColumns: new Map([...columns.keys()].map((name) => [name, `${relation}.${name}`])), classifications: new Map([...columns.keys()].map((name) => [name, 'INTERNAL' as const])), relations: new Set([relation]) };
      const alias = String(node.alias?.aliasname ?? tableName);
      if (scope.aliases.has(alias)) fail('SQL_ALIAS_DUPLICATE');
      scope.aliases.set(alias, source);
      return source;
    }
    if (kind === 'RangeSubselect') {
      if (!node.alias?.aliasname) fail('SQL_SUBQUERY_ALIAS_REQUIRED');
      if (node.alias.colnames?.length || node.lateral) fail('SQL_SUBQUERY_FORM_NOT_ALLOWED');
      const queryPair = oneNode(node.subquery);
      if (queryPair?.[0] !== 'SelectStmt') fail('SQL_SUBQUERY_FORM_NOT_ALLOWED');
      const childScope: Scope = node.lateral ? scope : { aliases: new Map(), ctes: scope.ctes, usingColumns: new Set<string>() };
      const source = validateSelect(queryPair[1], childScope, depth + 1, false, false);
      const alias = String(node.alias.aliasname);
      if (scope.aliases.has(alias)) fail('SQL_ALIAS_DUPLICATE');
      scope.aliases.set(alias, source);
      return source;
    }
    if (kind === 'JoinExpr') {
      if (node.isNatural || !node.larg || !node.rarg) fail('SQL_JOIN_FORM_NOT_ALLOWED');
      const leftScope: Scope = { aliases: new Map(), ctes: scope.ctes, usingColumns: new Set() };
      const rightScope: Scope = { aliases: new Map(), ctes: scope.ctes, usingColumns: new Set() };
      const left = readFrom(node.larg, leftScope, depth + 1);
      const right = readFrom(node.rarg, rightScope, depth + 1);
      if ([...leftScope.aliases.keys()].some((alias) => rightScope.aliases.has(alias)) || node.alias || node.join_using_alias) fail('SQL_ALIAS_DUPLICATE');
      const joined: Scope = { aliases: new Map([...leftScope.aliases, ...rightScope.aliases]), ctes: scope.ctes, usingColumns: new Set() };
      // Scalar aggregates cannot multiply fact rows. No relationship is asserted
      // between the underlying sources; all normal column/privacy checks still apply.
      if (node.jointype === 'JOIN_INNER' && !node.quals && !node.usingClause?.length &&
          left.scalarAggregate && right.scalarAggregate) {
        scope.aliases = joined.aliases;
        return combineColumns(left, right, joined.usingColumns);
      }
      const relationshipPairs: Array<[string, string]> = [];
      for (const using of (node.usingClause ?? []).map(str)) {
        if (!using || !left.columns.has(using) || !right.columns.has(using)) fail('SQL_JOIN_USING_INVALID');
        joined.usingColumns.add(using);
        if (!left.directColumns?.has(using) || !right.directColumns?.has(using) || !right.uniqueColumns?.has(using)) fail('SQL_JOIN_UNIQUENESS_NOT_PROVEN', 'usingClause', 'JoinExpr');
        const leftOrigins = left.columns.get(using)!;
        const rightOrigins = right.columns.get(using)!;
        if (leftOrigins.size !== 1 || rightOrigins.size !== 1) fail('SQL_JOIN_USING_AMBIGUOUS');
        const usingPair: [string, string] = [[...leftOrigins][0]!, [...rightOrigins][0]!];
        const rule = verifiedJoins.get(pair(...usingPair));
        if (rule?.cardinality === 'many-to-one' && rule.castToTextOrigin) fail('SQL_JOIN_PREDICATE_NOT_ALLOWED', 'usingClause', 'JoinExpr');
        relationshipPairs.push(usingPair);
      }
      if (node.quals) {
        const pairs = joinEqualityPairs(node.quals, joined, leftScope, rightScope);
        if (!pairs?.length) fail('SQL_JOIN_PREDICATE_NOT_ALLOWED', 'quals', 'JoinExpr');
        relationshipPairs.push(...pairs);
      }
      if (!relationshipPairs.length || relationshipPairs.some(([a, b]) => !verifiedJoins.has(pair(a, b))))
        fail('SQL_JOIN_RELATIONSHIP_NOT_VERIFIED', 'quals', 'JoinExpr');
      for (const [a, b] of relationshipPairs) {
        assertJoinCardinality(a, b, node.jointype, left, right);
        const rightKey = [...(right.directColumns ?? [])].find(([column, origin]) =>
          (origin === a || origin === b) && right.uniqueColumns?.has(column));
        if (!rightKey) fail('SQL_JOIN_UNIQUENESS_NOT_PROVEN', 'quals', 'JoinExpr');
      }
      if (node.quals) visitExpression(node.quals, joined, new Set(), depth + 1);
      scope.aliases = joined.aliases;
      for (const name of joined.usingColumns) scope.usingColumns.add(name);
      return combineColumns(left, right, joined.usingColumns);
    }
    fail('SQL_FROM_FORM_NOT_ALLOWED', safePath(kind));
  }

  function expressionOrigins(value: unknown, scope: Scope, outputAliases = new Set<string>()): Set<string> {
    const current = oneNode(value);
    if (current?.[0] === 'ColumnRef') return resolveColumn(current[1], scope, outputAliases);
    if (Array.isArray(value)) return unionOrigins(value.map((item) => expressionOrigins(item, scope, outputAliases)));
    if (!record(value)) return new Set();
    return unionOrigins(Object.values(current ? current[1] : value).map((item) => expressionOrigins(item, scope, outputAliases)));
  }
  function isProtectedOrigin(origin: string) {
    const dot = origin.lastIndexOf('.');
    return schema[origin.slice(0, dot)]?.columns[origin.slice(dot + 1)]?.classification === 'PERSONAL' ||
      schema[origin.slice(0, dot)]?.columns[origin.slice(dot + 1)]?.selectable === false;
  }
  function directIdentityOrigin(value: unknown, scope: Scope, column: string) {
    const ref = directReference(value, scope);
    return ref?.source.directColumns?.get(ref.column) === column;
  }
  function isAuthorizedIdentityProjection(value: unknown, alias: string, origins: Set<string>, scope: Scope) {
    return Boolean(identity?.include && alias === identity.outputAlias && origins.size === 1 &&
      [...origins][0] === identity.column && directIdentityOrigin(value, scope, identity.column));
  }
  function isAuthorizedIdentityRankProjection(value: unknown, alias: string, origins: Set<string>, scope: Scope) {
    return Boolean(alias === 'semantic_rank' && origins.size > 0 && isAuthorizedIdentityRankReference(value, scope));
  }
  function isAuthorizedIdentityRankReference(value: unknown, scope: Scope) {
    const ref = directReference(value, scope);
    const protectedOrigins = ref ? [...(ref.source.columns.get(ref.column) ?? [])].filter(isProtectedOrigin) : [];
    return Boolean(identity?.include && ref?.column === 'semantic_rank' && ref.source.authorizedIdentityRankColumns?.has(ref.column) &&
      protectedOrigins.length === 1 && protectedOrigins[0] === identity.column);
  }
  function isAuthorizedIdentityRankSort(value: unknown, scope: Scope) {
    return Array.isArray(value) && value.every((item: unknown) => {
      const sort = oneNode(item)?.[1];
      return sort && (!expressionHasProtectedOrigin(sort.node, scope) || isAuthorizedIdentityRankReference(sort.node, scope));
    });
  }
  function isAuthorizedIdentityWindow(value: unknown, scope: Scope) {
    return isAuthorizedIdentityRankingWindow(value, scope);
  }
  function isAuthorizedIdentityRankingWindow(value: unknown, scope: Scope) {
    const call = oneNode(value) ?? (record(value) && 'funcname' in value ? ['FuncCall', value] as const : undefined);
    if (!identity?.include || call?.[0] !== 'FuncCall' || functionName(call[1]) !== 'row_number') return false;
    const definition = call[1].over;
    if (!record(definition) || expressionHasProtectedOrigin(definition.partitionClause, scope) ||
        !Array.isArray(definition.orderClause) || definition.orderClause.length < 2) return false;
    const order = definition.orderClause.map((entry: unknown) => oneNode(entry)?.[1]?.node);
    const measure = directReference(order[0], scope);
    if (measure?.column !== 'measure_value' || measure.source.classifications?.get(measure.column) !== 'AGGREGATE') return false;
    const finalOrder = order.at(-1);
    const identityRef = directReference(finalOrder, scope);
    return Boolean(identityRef && identityRef.source.columns.get(identityRef.column)?.has(identity.column) &&
      identityRef.source.directColumns?.get(identityRef.column) === identity.column &&
      !order.slice(0, -1).some((expression: unknown) => expressionHasProtectedOrigin(expression, scope)) &&
      expressionOrigins(finalOrder, scope).size === 1);
  }
  function expressionHasProtectedOrigin(value: unknown, scope: Scope, outputAliases = new Set<string>()) {
    return [...expressionOrigins(value, scope, outputAliases)].some(isProtectedOrigin);
  }
  function hasForbiddenProtectedFilter(value: unknown, scope: Scope, authorized?: SqlIdentityAuthorization): boolean {
    if (!expressionHasProtectedOrigin(value, scope)) return false;
    const node = oneNode(value);
    if (node?.[0] === 'BoolExpr' && node[1].boolop === 'AND_EXPR' && Array.isArray(node[1].args))
      return node[1].args.some((arg: unknown) => hasForbiddenProtectedFilter(arg, scope, authorized));
    if (node?.[0] === 'BoolExpr' && node[1].boolop === 'OR_EXPR' && authorized?.include &&
        authorized.source === 'public.personnel' && authorized.ids.length > 1 && Array.isArray(node[1].args))
      return node[1].args.some((arg: unknown) => !expressionHasProtectedOrigin(arg, scope) ||
        hasForbiddenProtectedFilter(arg, scope, authorized));
    if (node?.[0] === 'A_Expr' && operatorName(node[1]) === '=' && authorized) {
      const parameter = (part: unknown): number | undefined => {
        const current = oneNode(part);
        if (current?.[0] === 'ParamRef') return Number(current[1].number);
        if (current?.[0] === 'TypeCast') return parameter(current[1].arg);
        return undefined;
      };
      const leftRef = directReference(node[1].lexpr, scope);
      const rightRef = directReference(node[1].rexpr, scope);
      const leftParam = parameter(node[1].lexpr);
      const rightParam = parameter(node[1].rexpr);
      const ref = leftRef && rightParam ? leftRef : rightRef && leftParam ? rightRef : undefined;
      const index = leftRef && rightParam ? rightParam : rightRef && leftParam ? leftParam : undefined;
      const origin = ref?.source.directColumns?.get(ref.column);
      const id = index ? parameters[index - 1] : undefined;
      if (origin === authorized.column && typeof id === 'string' && authorized.ids.includes(id)) {
        const cast = uuidParameterCast(leftRef && rightParam ? node[1].rexpr : node[1].lexpr);
        if (cast) {
          const parts = authorized.column.split('.');
          const column = schema[parts.slice(0, 2).join('.')]?.columns[parts[2]!];
          if (column?.type !== 'uuid' || column.classification !== 'PERSONAL' || column.selectable ||
              !personnelIdPattern.test(id)) return true;
          pendingUuidCasts.delete(cast);
        }
        return false;
      }
    }
    if (node?.[0] === 'A_Expr' && operatorName(node[1]) === '<=' && authorized?.include) {
      const rank = directReference(node[1].lexpr, scope);
      const parameter = (value: unknown): boolean => {
        const part = oneNode(value);
        return part?.[0] === 'ParamRef' || part?.[0] === 'TypeCast' && parameter(part[1].arg);
      };
      const protectedOrigins = rank ? [...(rank.source.columns.get(rank.column) ?? [])].filter(isProtectedOrigin) : [];
      if (rank?.column === 'semantic_rank' && rank.source.authorizedIdentityRankColumns?.has(rank.column) &&
        protectedOrigins.length === 1 && protectedOrigins[0] === authorized.column && parameter(node[1].rexpr)) return false;
    }
    if (node?.[0] === 'NullTest' && node[1].nulltesttype === 'IS_NOT_NULL' && !node[1].argisrow) {
      const ref = directReference(node[1].arg, scope);
      const origin = ref?.source.directColumns?.get(ref.column);
      if (origin && isProtectedOrigin(origin)) return false;
    }
    return true;
  }
  function isAuthorizedIdentityAggregate(value: unknown, origins: Set<string>, scope: Scope) {
    const node = oneNode(value);
    if (node?.[0] !== 'FuncCall' || functionName(node[1]) !== 'count' || !node[1].agg_distinct || node[1].agg_star || node[1].over || node[1].agg_filter || node[1].agg_order ||
      !Array.isArray(node[1].args) || node[1].args.length !== 1 || origins.size !== 1 || ![...origins].some(isProtectedOrigin)) return false;
    const argument = oneNode(node[1].args[0]);
    const ref = directReference(node[1].args[0], scope);
    const origin = ref?.source.directColumns?.get(ref.column);
    return argument?.[0] === 'ColumnRef' && Boolean(origin && isProtectedOrigin(origin));
  }

  function expressionClassification(value: unknown, scope: Scope): 'INTERNAL' | 'AGGREGATE' {
    if (containsAggregate(value) || [...expressionOrigins(value, scope)].some((origin) => {
      const dot = origin.lastIndexOf('.');
      return schema[origin.slice(0, dot)]?.columns[origin.slice(dot + 1)]?.classification === 'AGGREGATE';
    })) return 'AGGREGATE';
    const current = oneNode(value);
    if (current?.[0] === 'ColumnRef') {
      const fields = (current[1].fields ?? []).map(str).filter(Boolean) as string[];
      const source = fields.length > 1 ? scope.aliases.get(fields.at(-2)!) : [...scope.aliases.values()].find((item) => item.columns.has(fields[0]!));
      return source?.classifications?.get(fields.at(-1)!) ?? 'INTERNAL';
    }
    return 'INTERNAL';
  }

  function inferType(value: unknown, scope: Scope, schema: SqlSchema): { type: string; format?: string } {
    const current = oneNode(value);
    if (!current) return { type: 'string' };
    const [kind, node] = current;
    if (kind === 'ColumnRef') {
      const fields = (node.fields ?? []).map(str).filter(Boolean) as string[];
      const source = fields.length > 1 ? scope.aliases.get(fields.at(-2)!) : [...scope.aliases.values()].find((item) => item.columns.has(fields[0]!));
      const knownType = source?.types?.get(fields.at(-1)!);
      if (knownType) return knownType;
      const origins = resolveColumn(node, scope, new Set());
      const origin = [...origins][0];
      if (origin) {
        const dot = origin.lastIndexOf('.');
        const rawType = schema[origin.slice(0, dot)]?.columns[origin.slice(dot + 1)]?.type.toLowerCase() ?? '';
        if (rawType === 'date') return { type: 'string', format: 'date' };
        if (/timestamp/.test(rawType)) return { type: 'string', format: 'date-time' };
        if (/int/.test(rawType)) return { type: 'integer' };
        if (/numeric|decimal|real|double/.test(rawType)) return { type: 'number' };
        if (/bool/.test(rawType)) return { type: 'boolean' };
      }
    }
    if (kind === 'TypeCast') {
      const type = typeName(node.typeName);
      return type === 'date' ? { type: 'string', format: 'date' }
        : type.startsWith('timestamp') || type === 'timestamptz' ? { type: 'string', format: 'date-time' }
        : type === 'boolean' ? { type: 'boolean' }
          : /int|smallint|bigint/.test(type) ? { type: 'integer' }
            : /numeric|real|double/.test(type) ? { type: 'number' }
            : { type: 'string' };
    }
    if (kind === 'FuncCall') {
      const fn = functionName(node);
      if (fn === 'count' || ['rank', 'dense_rank', 'row_number', 'ntile'].includes(fn)) return { type: 'integer' };
      if (['stddev', 'stddev_pop', 'stddev_samp', 'variance', 'var_pop', 'var_samp', 'corr'].includes(fn)) return { type: 'number' };
      if (['sum', 'avg', 'round', 'abs', 'min', 'max'].includes(fn)) return fn === 'min' || fn === 'max'
        ? inferType(node.args?.[0], scope, schema) : { type: 'number' };
      if (fn === 'make_date') return { type: 'string', format: 'date' };
      if (fn === 'date_trunc') return { type: 'string', format: 'date-time' };
      if (['lower', 'upper', 'trim', 'coalesce', 'nullif'].includes(fn)) return inferType(node.args?.[0], scope, schema);
    }
    if (kind === 'A_Expr' && node.kind === 'AEXPR_NULLIF') return inferType(node.lexpr, scope, schema);
    if (kind === 'A_Expr') return ['=', '<>', '!=', '<', '>', '<=', '>=', 'LIKE', 'ILIKE'].includes(operatorName(node))
      ? { type: 'boolean' } : { type: 'number' };
    if (kind === 'BoolExpr' || kind === 'NullTest' || kind === 'BooleanTest') return { type: 'boolean' };
    if (kind === 'CaseExpr') return inferType(node.args?.[0]?.CaseWhen?.result, scope, schema);
    if (kind === 'CaseWhen') return inferType(node.result, scope, schema);
    if (kind === 'MinMaxExpr') return inferType(node.args?.[0], scope, schema);
    if (kind === 'CoalesceExpr' || kind === 'NullIfExpr') return inferType(node.args?.[0], scope, schema);
    return { type: 'string' };
  }

  function containsAggregate(value: unknown): boolean {
    const current = oneNode(value);
    if (current?.[0] === 'FuncCall' && ['avg', 'count', 'max', 'min', 'sum', 'stddev', 'stddev_pop', 'stddev_samp', 'variance', 'var_pop', 'var_samp', 'corr'].includes(functionName(current[1]))) return true;
    if (!record(value)) return Array.isArray(value) ? value.some(containsAggregate) : false;
    return Object.values(current ? current[1] : value).some(containsAggregate);
  }

  function expressionSignature(value: unknown): string {
    return JSON.stringify(value, (key, item) => key === 'location' ? undefined : item);
  }
  function periodKey(value: unknown, scope: Scope): string | undefined {
    const ref = directReference(value, scope);
    if (ref) {
      const origin = ref.source.directColumns?.get(ref.column);
      if (origin === 'public.fm_monthly_records.year') return 'fm:year';
      if (origin === 'public.fm_monthly_records.month') return 'fm:month';
      return ref.source.periodKeys?.get(ref.column);
    }
    const call = oneNode(value);
    if (call?.[0] !== 'FuncCall' || functionName(call[1]) !== 'date_part' || call[1].over || call[1].args?.length !== 2) return undefined;
    const unit = oneNode(call[1].args[0]);
    const date = directReference(call[1].args[1], scope);
    if (unit?.[0] !== 'ParamRef' || date?.source.directColumns?.get(date.column) !== 'report_assistant.reports.report_date') return undefined;
    const part = parameters[Number(unit[1].number) - 1];
    return part === 'year' || part === 'month' ? `reports:${part}` : undefined;
  }

  function joinEqualityPairs(value: unknown, scope: Scope, leftScope: Scope, rightScope: Scope): Array<[string, string]> | undefined {
    const current = oneNode(value);
    if (current?.[0] === 'BoolExpr') {
      if (current[1].boolop !== 'AND_EXPR') return undefined;
      const pairs: Array<Array<[string, string]> | undefined> = (current[1].args ?? []).map((item: unknown) => joinEqualityPairs(item, scope, leftScope, rightScope));
      return pairs.some((entry) => !entry) ? undefined : pairs.flatMap((entry) => entry ?? []);
    }
    if (current?.[0] !== 'A_Expr' || operatorName(current[1]) !== '=') return undefined;
    const joinReference = (value: unknown) => {
      const cast = oneNode(value);
      if (cast?.[0] !== 'TypeCast') {
        const ref = directReference(value, scope);
        return ref && { ...ref, castToText: false };
      }
      if (typeName(cast[1].typeName) !== 'text') return undefined;
      const ref = directReference(cast[1].arg, scope);
      return ref && { ...ref, castToText: true };
    };
    const first = joinReference(current[1].lexpr);
    const second = joinReference(current[1].rexpr);
    if (!first || !second) return undefined;
    const leftSources = [...leftScope.aliases.values()];
    const rightSources = [...rightScope.aliases.values()];
    const forward = leftSources.includes(first.source) && rightSources.includes(second.source);
    const reverse = leftSources.includes(second.source) && rightSources.includes(first.source);
    if (!forward && !reverse) return undefined;
    const l = forward ? first : second;
    const r = forward ? second : first;
    const left = l.source.directColumns?.get(l.column);
    const right = r.source.directColumns?.get(r.column);
    if (!left || !right) return undefined;
    const rule = verifiedJoins.get(pair(left, right));
    const castOrigin = rule?.cardinality === 'many-to-one' ? rule.castToTextOrigin : undefined;
    if (l.castToText !== (castOrigin === left) || r.castToText !== (castOrigin === right)) return undefined;
    if (castOrigin) {
      const originType = (origin: string) => {
        const dot = origin.lastIndexOf('.');
        const column = schema[origin.slice(0, dot)]?.columns[origin.slice(dot + 1)];
        return column?.databaseType ?? column?.type;
      };
      if (castOrigin !== 'public.daily_reports.id' || pair(left, right) !== pair('report_assistant.reports.id', 'public.daily_reports.id') ||
          originType(castOrigin) !== 'uuid' || originType('report_assistant.reports.id') !== 'text') return undefined;
    }
    return [[left, right]];
  }
  function assertJoinCardinality(
    leftOrigin: string,
    rightOrigin: string,
    joinType: string,
    left: Source,
    right: Source,
  ) {
    const relationship = verifiedJoins.get(pair(leftOrigin, rightOrigin));

    if (!relationship) {
      fail('SQL_JOIN_RELATIONSHIP_NOT_VERIFIED', 'quals', 'JoinExpr');
    }

    if (joinType !== 'JOIN_INNER' && joinType !== 'JOIN_LEFT') fail('SQL_JOIN_CARDINALITY_NOT_SAFE', 'jointype', 'JoinExpr');
    if (relationship.cardinality === 'one-to-one') {
      return;
    }

    const firstRelation = leftOrigin.slice(0, leftOrigin.lastIndexOf('.'));
    const secondRelation = rightOrigin.slice(0, rightOrigin.lastIndexOf('.'));

    const validRelationship =
      (firstRelation === relationship.many && secondRelation === relationship.one) ||
      (firstRelation === relationship.one && secondRelation === relationship.many);

    const validDirection = firstRelation === relationship.many && secondRelation === relationship.one && left.relations?.has(relationship.many) && right.relations?.has(relationship.one);
    const validJoinType = joinType === 'JOIN_INNER' || joinType === 'JOIN_LEFT';

    if (!validRelationship || !validDirection || !validJoinType) {
      fail('SQL_JOIN_CARDINALITY_NOT_SAFE', 'jointype', 'JoinExpr');
    }
  }
  // Only positive direct text equalities in WHERE conjunctions; no OR, NOT,
  // computed columns, protected fields or shared parameters.
  function collectTextEqualities(value: unknown, scope: Scope): void {
    const entry = oneNode(value);
    if (entry?.[0] === 'BoolExpr' && entry[1].boolop === 'AND_EXPR') {
      for (const arg of entry[1].args ?? []) collectTextEqualities(arg, scope);
      return;
    }
    if (entry?.[0] !== 'A_Expr' || entry[1].kind !== 'AEXPR_OP' || operatorName(entry[1]) !== '=') return;
    for (const [left, right] of [[entry[1].lexpr, entry[1].rexpr], [entry[1].rexpr, entry[1].lexpr]]) {
      const ref = directReference(left, scope);
      const origin = ref?.source.directColumns?.get(ref.column);
      if (!origin) continue;
      const dot = origin.lastIndexOf('.');
      const relation = origin.slice(0, dot), column = origin.slice(dot + 1);
      const policy = schema[relation]?.columns[column];
      if (!policy?.selectable || policy.classification !== 'INTERNAL' || policy.type !== 'text') continue;
      let param = oneNode(right);
      if (param?.[0] === 'TypeCast' && typeName(param[1].typeName) === 'text') param = oneNode(param[1].arg);
      if (param?.[0] !== 'ParamRef') continue;
      const parameterIndex = Number(param[1].number) - 1;
      if (typeof parameters[parameterIndex] !== 'string') continue;
      textEqualityBindings.push({ relation, column, parameterIndex });
    }
  }
  function directReference(value: unknown, scope: Scope): { source: Source; column: string } | undefined {
    const current = oneNode(value);
    if (current?.[0] !== 'ColumnRef') return undefined;
    const fields = (current[1].fields ?? []).map(str);
    if (fields.some((field: unknown) => !field) || fields.length < 1 || fields.length > 3) return undefined;
    const column = fields.at(-1)!;
    const candidates = fields.length === 1 ? [...scope.aliases.values()].filter((source) => source.columns.has(column))
      : [scope.aliases.get(fields.at(-2)!)].filter((source): source is Source => Boolean(source?.columns.has(column)));
    if (candidates.length !== 1) return undefined;
    resolveColumn(current[1], scope, new Set());
    return { source: candidates[0]!, column };
  }
  function validateLimit(value: unknown, values: SqlParameter[], references: Set<number>, max: number, path: string, allowZero = false) {
    const current = oneNode(value);
    if (current?.[0] === 'TypeCast') {
      validateCast(current[1]);
      if (!['int2', 'int4', 'int8', 'integer', 'smallint', 'bigint'].includes(typeName(current[1].typeName)) || oneNode(current[1].arg)?.[0] !== 'ParamRef') fail('SQL_RESULT_LIMIT_INVALID', path);
      return validateLimit(current[1].arg, values, references, max, path, allowZero);
    }
    if (current?.[0] === 'ParamRef') {
      const index = Number(current[1].number);
      const rawValue = values[index - 1];
      const parsedValue = typeof rawValue === 'string' && /^\d+$/.test(rawValue) ? Number(rawValue) : NaN;
      if (!Number.isInteger(index) || index < 1 || index > values.length || !Number.isInteger(parsedValue) || parsedValue < (allowZero ? 0 : 1) || parsedValue > max) fail('SQL_RESULT_LIMIT_INVALID', path);
      references.add(index);
      return parsedValue;
    }
    if (current?.[0] === 'A_Const') {
      const raw = current[1].ival?.ival ?? current[1].fval?.fval;
      if (!Number.isInteger(Number(raw)) || Number(raw) < (allowZero ? 0 : 1) || Number(raw) > max) fail('SQL_RESULT_LIMIT_INVALID', path);
      return Number(raw);
    }
    fail('SQL_RESULT_LIMIT_INVALID', path);
  }
  function validateFunction(node: Node) {
    const name = functionName(node);
    const parts = (node.funcname ?? []).map(str).filter(Boolean) as string[];
    if (!READ_ONLY_FUNCTIONS.has(name) || parts.length > 2 || (parts.length === 2 && parts[0] !== 'pg_catalog')) fail('SQL_FUNCTION_NOT_ALLOWED');
    if ((node.agg_star || node.agg_distinct) && !['count', 'sum', 'avg', 'min', 'max'].includes(name)) fail('SQL_AGGREGATE_FORM_NOT_ALLOWED');
    if (node.agg_star && name !== 'count') fail('SQL_AGGREGATE_FORM_NOT_ALLOWED');
  }
  function validateOperator(node: Node) {
    const name = operatorName(node);
    const parts = (node.name ?? []).map(str).filter(Boolean);
    const allowedKinds = new Set(['AEXPR_OP', 'AEXPR_IN', 'AEXPR_LIKE', 'AEXPR_ILIKE', 'AEXPR_BETWEEN', 'AEXPR_NOT_BETWEEN', 'AEXPR_NULLIF']);
    if (!allowedKinds.has(String(node.kind)) || parts.length !== 1 || !OPERATORS.has(name)) fail('SQL_OPERATOR_NOT_ALLOWED');
  }
  function validateCast(node: Node) {
    const type = typeName(node.typeName);
    if (type === 'uuid' && oneNode(node.arg)?.[0] === 'ParamRef') {
      pendingUuidCasts.add(node);
      return;
    }
    if (!TYPES.has(type)) fail('SQL_CAST_NOT_ALLOWED');
  }
  function functionName(node: Node) {
    return (node.funcname ?? []).map(str).filter(Boolean).at(-1)?.toLowerCase() ?? '';
  }
  function operatorName(node: Node) { return (node.name ?? []).map(str).filter(Boolean).at(-1)?.toUpperCase() ?? ''; }
  function typeName(value: unknown) {
    const pair = oneNode(value);
    const type = pair?.[0] === 'TypeName' ? pair[1] : record(value) ? value : undefined;
    if (!type) return '';
    const names = (type.names ?? []).map(str).filter(Boolean) as string[];
    if (type.arrayBounds?.length || type.typmods?.length || type.setof || type.pct_type || names.length < 1 || names.length > 2) return '';
    if (names.length === 2 && names[0] !== 'pg_catalog') return '';
    return names.at(-1)!.toLowerCase();
  }
  function queryOutputNames(select: Node): string[] {
    if (!Array.isArray(select.targetList)) return [];
    return select.targetList.map((item: unknown) => {
      const target = oneNode(item);
      return target?.[0] === 'ResTarget' && typeof target[1].name === 'string' ? target[1].name : '';
    });
  }
}

export async function describeAtomicSqlStructure(sql: string): Promise<SqlStructureSummary | { parseFailed: true; sqlLength: number }> {
  let parsed: any;
  try { parsed = await parse(sql); } catch { return { parseFailed: true, sqlLength: sql.length }; }
  const relations = new Set<string>();
  const columns = new Set<string>();
  const functions = new Set<string>();
  const operators = new Set<string>();
  const casts = new Set<string>();
  const cteNames = new Set<string>();
  let unapprovedRelationCount = 0, cteCount = 0, joinCount = 0, parameterCount = 0, literalCount = 0, wildcardCount = 0;
  const collectCtes = (value: unknown, depth = 0) => {
    if (depth > MAX_AST_DEPTH || !value || typeof value !== 'object') return;
    if (Array.isArray(value)) { value.forEach((item) => collectCtes(item, depth + 1)); return; }
    for (const [key, child] of Object.entries(value)) {
      if (key === 'CommonTableExpr' && record(child) && typeof child.ctename === 'string') cteNames.add(child.ctename.toLowerCase());
      collectCtes(child, depth + 1);
    }
  };
  collectCtes(parsed.stmts);
  const visit = (value: unknown, depth = 0) => {
    if (depth > MAX_AST_DEPTH || !value || typeof value !== 'object') return;
    if (Array.isArray(value)) { value.forEach((item) => visit(item, depth + 1)); return; }
    for (const [key, child] of Object.entries(value)) {
      if (key === 'RangeVar' && record(child)) {
        const relation = `${child.schemaname ?? ''}.${child.relname ?? ''}`;
        if (ALLOWED_RELATIONS.has(relation)) relations.add(relation);
        else if (!child.schemaname && cteNames.has(String(child.relname ?? '').toLowerCase())) { /* CTE reference, not a physical relation. */ }
        else unapprovedRelationCount++;
      } else if (key === 'FuncCall' && record(child)) {
        const name = (child.funcname ?? []).map(str).filter(Boolean).at(-1)?.toLowerCase();
        functions.add(name && READ_ONLY_FUNCTIONS.has(name) ? name : 'other');
      } else if (key === 'CommonTableExpr') cteCount++;
      else if (key === 'JoinExpr') joinCount++;
      else if (key === 'ParamRef') parameterCount++;
      else if (key === 'A_Const') literalCount++;
      else if (key === 'A_Star') wildcardCount++;
      else if (key === 'A_Expr' && record(child)) {
        const operator = (child.name ?? []).map(str).filter(Boolean).at(-1)?.toUpperCase();
        if (operator && OPERATORS.has(operator)) operators.add(operator);
        else if (operator) operators.add('other');
      } else if (key === 'TypeCast' && record(child)) {
        const type = (child.typeName?.names ?? []).map(str).filter(Boolean).at(-1)?.toLowerCase();
        if (type && (TYPES.has(type) || type === 'uuid')) casts.add(type);
        else if (type) casts.add('other');
      }
      else if (key === 'ColumnRef' && record(child)) {
        const fields = Array.isArray(child.fields) ? child.fields.map(str).filter((name): name is string => Boolean(name)) : [];
        const name = fields.at(-1);
        if (name && ATOMIC_SQL_RELATIONS.some((relation) => name in ATOMIC_SQL_SCHEMA[relation]!.columns)) columns.add(name);
      }
      visit(child, depth + 1);
    }
  };
  visit(parsed.stmts);
  return {
    statementCount: Array.isArray(parsed.stmts) ? parsed.stmts.length : 0,
    statementTypes: [...new Set<string>((parsed.stmts ?? []).map((entry: any): string => {
      const kind = oneNode(entry?.stmt)?.[0];
      return kind && /^[A-Z][A-Za-z0-9_]*$/.test(kind) ? kind : 'other';
    }))],
    relations: [...relations].sort(), columns: [...columns].sort(), unapprovedRelationCount, cteCount, joinCount,
    functions: [...functions].sort(), operators: [...operators].sort(), casts: [...casts].sort(), parameterCount, literalCount, wildcardCount,
  };
}

function resolveColumn(node: Node, scope: Scope, outputAliases: Set<string>): Set<string> {
  const fields = Array.isArray(node.fields) ? node.fields.map((field: unknown) => str(field)) : [];
  if (node.fields?.some((field: unknown) => oneNode(field)?.[0] === 'A_Star')) fail('SQL_WILDCARD_NOT_ALLOWED');
  if (!fields.length || fields.some((item: unknown) => !item)) fail('SQL_COLUMN_REFERENCE_INVALID');
  const names = fields as string[];
  if (names.length === 1 && outputAliases.has(names[0]!)) {
    const projected = scope.outputOrigins?.get(names[0]!);
    const physical = [...scope.aliases.values()].flatMap((source) => [...(source.columns.get(names[0]!) ?? [])]);
    return new Set([...(projected ?? []), ...physical]);
  }
  if (names.length === 1) {
    const found = [...scope.aliases.values()].filter((source) => source.columns.has(names[0]!));
    if (found.length > 1 && !scope.usingColumns.has(names[0]!)) fail('SQL_COLUMN_AMBIGUOUS', safePath(names[0]!));
    if (!found.length) fail('SQL_COLUMN_NOT_AUTHORIZED', safePath(names[0]!));
    const origins = unionOrigins(found.map((source) => source.columns.get(names[0]!) ?? new Set()));
    return origins;
  }
  if (names.length === 2) {
    const source = scope.aliases.get(names[0]!);
    const origins = source?.columns.get(names[1]!);
    if (!origins) fail('SQL_COLUMN_NOT_AUTHORIZED', safePath(`${names[0]}.${names[1]}`));
    return new Set(origins);
  }
  if (names.length === 3) {
    const source = scope.aliases.get(names[1]!);
    const origins = source?.columns.get(names[2]!);
    if (!origins || [...origins].some((origin) => !origin.startsWith(`${names[0]}.`))) fail('SQL_COLUMN_NOT_AUTHORIZED', safePath(names.join('.')));
    return new Set(origins);
  }
  fail('SQL_COLUMN_REFERENCE_INVALID');
}

function combineColumns(left: Source, right: Source, usingColumns: Set<string>) {
  const columns = new Map(left.columns);
  for (const [name, origins] of right.columns) {
    if (!columns.has(name)) columns.set(name, origins);
    else if (usingColumns.has(name)) columns.set(name, unionOrigins([columns.get(name)!, origins]));
  }
  const classifications = new Map<string, 'INTERNAL' | 'AGGREGATE'>();
  for (const name of columns.keys()) classifications.set(name,
    left.classifications?.get(name) === 'AGGREGATE' || right.classifications?.get(name) === 'AGGREGATE' ? 'AGGREGATE' : 'INTERNAL');
  return { columns, classifications, relations: new Set([...(left.relations ?? []), ...(right.relations ?? [])]) };
}
function unionOrigins(sets: Iterable<Set<string>>) { return new Set([...sets].flatMap((set) => [...set])); }
