import { personnelFM } from './personnel-fm.js';
import { completedSqlProvenance } from './execution-provenance.js';
import { Injectable, Logger, OnModuleDestroy, OnModuleInit } from '@nestjs/common';
import { PrismaClient } from '@prisma/client';
import { Pool } from 'pg';
import { config } from '../../config.js';
import type { AuthPrincipal } from '../../auth/auth.types.js';
import { approvedPersonnelIdentityColumn, fold, personnelIdPattern, readLocalPersonnelDirectory, resolveLocalPersonnelIdentity, resolveLocalPersonnelNames } from './local-personnel-identity.js';
import { ATOMIC_SQL_RELATIONS, ATOMIC_SQL_SCHEMA } from './atomic-sql-business-context.js';
import { validateAtomicSql, getApprovedSqlRelationships, type SqlIdentityAuthorization, type SqlRelationship, type SqlParameter, type SqlSchema } from './sql-query-validator.js';

const MAX_RESULT_ROWS = 100;
const MAX_RESULT_BYTES = 100_000;
const QUERY_TIMEOUT_MS = 15_000;
const allowedRelations = new Set<string>(ATOMIC_SQL_RELATIONS);
export { validateAtomicSqlDatabaseTarget } from './atomic-database-target.js';
import { validateAtomicSqlDatabaseTarget } from './atomic-database-target.js';

export async function assertRestrictedAtomicSqlDatabaseRole(connectionString: string, expectedDatabase: string) {
  const pool = new Pool({ connectionString, connectionTimeoutMillis: 3000, statement_timeout: 5000, max: 1 });
  try {
    await pool.query('BEGIN READ ONLY');
    const role = await pool.query(`
      SELECT current_database() AS database, r.rolsuper, r.rolcreatedb, r.rolcreaterole,
             r.rolreplication, r.rolbypassrls, r.rolinherit,
             EXISTS (SELECT 1 FROM pg_auth_members m WHERE m.member = r.oid) AS has_role_memberships,
             pg_has_role(current_user, 'pg_read_all_data', 'MEMBER') AS broad_read,
             pg_has_role(current_user, 'pg_write_all_data', 'MEMBER') AS broad_write
      FROM pg_roles r WHERE r.rolname = current_user
    `);
    const current = role.rows[0];
    if (!current || current.database !== expectedDatabase || current.rolsuper || current.rolcreatedb || current.rolcreaterole ||
      current.rolreplication || current.rolbypassrls || current.rolinherit || current.has_role_memberships || current.broad_read || current.broad_write)
      throw new Error('ATOMIC_SQL_DATABASE_ROLE_TOO_PRIVILEGED');
    const access = await pool.query(`
      SELECT n.nspname || '.' || c.relname AS relation,
        has_table_privilege(current_user, c.oid, 'SELECT') OR has_any_column_privilege(current_user, c.oid, 'SELECT') AS readable,
        has_table_privilege(current_user, c.oid, 'INSERT') OR has_any_column_privilege(current_user, c.oid, 'INSERT') OR
        has_table_privilege(current_user, c.oid, 'UPDATE') OR has_any_column_privilege(current_user, c.oid, 'UPDATE') OR
        has_table_privilege(current_user, c.oid, 'DELETE') OR has_table_privilege(current_user, c.oid, 'TRUNCATE') OR
        has_table_privilege(current_user, c.oid, 'REFERENCES') OR has_table_privilege(current_user, c.oid, 'TRIGGER') AS writable
      FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
      WHERE n.nspname IN ('public', 'report_assistant') AND c.relkind IN ('r', 'v', 'm', 'p')
    `);
    for (const item of access.rows) if ((item.readable || item.writable) && (!allowedRelations.has(item.relation) || item.writable))
      throw new Error('ATOMIC_SQL_DATABASE_GRANTS_OUT_OF_SCOPE');
    if (ATOMIC_SQL_RELATIONS.some((relation) => !access.rows.some((row) => row.relation === relation && row.readable)))
      throw new Error('ATOMIC_SQL_DATABASE_READ_GRANTS_MISSING');
    await pool.query('COMMIT');
  } catch (error) {
    await pool.query('ROLLBACK').catch(() => undefined);
    throw error;
  } finally { await pool.end(); }
}

@Injectable()
export class AtomicSqlAnalyticsService implements OnModuleInit, OnModuleDestroy {
  private readonly logger = new Logger(AtomicSqlAnalyticsService.name);
  private initializationStatus: 'not_configured' | 'initializing' | 'ready' | 'unavailable' = 'not_configured';
  private initializationError?: string;
  private prisma?: PrismaClient;
  private ready = false;
  private catalog?: SqlSchema;
  private relationships: SqlRelationship[] = [];
  private readonly identityGrants = new WeakMap<SqlIdentityAuthorization, { principal: AuthPrincipal; requestId: string }>();

  async onModuleInit() {
    if (!config.semanticDatabaseUrl) return;
    this.initializationStatus = 'initializing';
    try {
      await this.initialize();
      this.initializationStatus = 'ready';
      this.initializationError = undefined;
    } catch (error) {
      this.ready = false;
      this.catalog = undefined;
      this.relationships = [];
      this.prisma = undefined;
      this.initializationStatus = 'unavailable';
      const knownErrors = new Set([
        'ATOMIC_SQL_DATABASE_URL_INVALID', 'ATOMIC_SQL_DATABASE_URL_MUST_USE_POSTGRES',
        'ATOMIC_SQL_DATABASE_URL_OPTION_NOT_ALLOWED', 'SEMANTIC_ANALYTICS_PRODUCTION_DISABLED',
        'ATOMIC_SQL_DATABASE_TARGET_NOT_ALLOWLISTED', 'ATOMIC_SQL_DATABASE_ROLE_TOO_PRIVILEGED',
        'ATOMIC_SQL_DATABASE_GRANTS_OUT_OF_SCOPE', 'ATOMIC_SQL_DATABASE_READ_GRANTS_MISSING',
        'SEMANTIC_DATABASE_PARSER_VERSION_MISMATCH', 'SEMANTIC_DATABASE_SCHEMA_MISSING',
        'SEMANTIC_DATABASE_SCHEMA_MISMATCH',
      ]);
      this.initializationError = error instanceof Error && knownErrors.has(error.message)
        ? error.message : 'SEMANTIC_DATABASE_INITIALIZATION_FAILED';
      this.logger.error(`SQL analytics disabled: ${this.initializationError}`);
    }
  }

  get initializationState() {
    return { status: this.initializationStatus, errorCode: this.initializationError };
  }

  private async initialize() {
    if (!config.semanticDatabaseUrl) throw new Error('SEMANTIC_DATABASE_INITIALIZATION_FAILED');
    const production = process.env.NODE_ENV === 'production';
    const target = validateAtomicSqlDatabaseTarget(config.semanticDatabaseUrl, {
      production, enabled: config.semanticProductionEnabled,
      allowedTarget: config.semanticAllowedTarget,
      expectedDatabase: config.semanticExpectedDatabase,
    });
    await assertRestrictedAtomicSqlDatabaseRole(target.toString(), target.pathname.slice(1));
    const prisma = new PrismaClient({ datasources: { db: { url: target.toString() } } });
    try {
      const versionRows = await prisma.$queryRawUnsafe<Array<{ version: number }>>('SELECT current_setting(\'server_version_num\')::int AS version');
      if (Math.floor(Number(versionRows[0]?.version) / 10_000) !== 16) throw new Error('SEMANTIC_DATABASE_PARSER_VERSION_MISMATCH');
      const rows = await prisma.$queryRawUnsafe<Array<{ relation: string; column_name: string; data_type: string }>>(`
        SELECT table_schema || '.' || table_name AS relation, column_name, data_type
        FROM information_schema.columns
        WHERE (table_schema || '.' || table_name) = ANY($1::text[])
      `, [...ATOMIC_SQL_RELATIONS]);
      const seen = new Map(rows.map(({ relation, column_name }) => [`${relation}.${column_name}`, true]));
      for (const [relation, metadata] of Object.entries(ATOMIC_SQL_SCHEMA)) {
        if (!rows.some((row) => row.relation === relation)) throw new Error('SEMANTIC_DATABASE_SCHEMA_MISSING');
        for (const [column, expected] of Object.entries(metadata.columns)) {
          const actual = rows.find((row) => row.relation === relation && row.column_name === column)?.data_type;
          if (
            !seen.has(`${relation}.${column}`) ||
            !actual ||
            !compatibleType(expected.type, actual)
          ) {
            this.logger.error(
              `Schema mismatch: ${relation}.${column} | ` +
              `Expected: ${expected.type} | ` +
              `Actual: ${actual ?? 'MISSING_OR_NOT_VISIBLE'}`
            );

            throw new Error('SEMANTIC_DATABASE_SCHEMA_MISMATCH');
          }
        }
      }
      // Live schema discovery never grants access beyond the approved policy.
      // Only valid, immediate, non-partial single-column unique indexes prove uniqueness.
      const uniqueRows = await prisma.$queryRawUnsafe<Array<{ origin: string }>>(`
        SELECT n.nspname || '.' || c.relname || '.' || a.attname AS origin
        FROM pg_catalog.pg_index i
        JOIN pg_catalog.pg_class c ON c.oid = i.indrelid
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid AND a.attnum = i.indkey[0]
        WHERE i.indisunique AND i.indisvalid AND i.indisready AND i.indimmediate
          AND i.indnkeyatts = 1 AND i.indpred IS NULL AND i.indexprs IS NULL
          AND (n.nspname || '.' || c.relname) = ANY($1::text[])
      `, [...ATOMIC_SQL_RELATIONS]);
      const unique = new Set(uniqueRows.map((row) => row.origin));
      this.relationships = getApprovedSqlRelationships().filter((rule) => {
        const endpoints = rule.columns.split('=');
        if (rule.cardinality === 'many-to-one' && rule.castToTextOrigin) {
          const typeOf = (origin: string) => rows.find((row) => `${row.relation}.${row.column_name}` === origin)?.data_type;
          if (typeOf(rule.castToTextOrigin) !== 'uuid' || endpoints.some((origin) => origin !== rule.castToTextOrigin && typeOf(origin) !== 'text')) return false;
        }
        if (rule.cardinality === 'one-to-one') return endpoints.every((origin) => unique.has(origin));
        return endpoints.some((origin) => origin.startsWith(`${rule.one}.`) && unique.has(origin));
      });
      this.catalog = Object.fromEntries(Object.entries(ATOMIC_SQL_SCHEMA).map(([relation, policy]) => [relation, {
        columns: Object.fromEntries(Object.entries(policy.columns).map(([name, column]) => [name, {
          ...column,
          databaseType: rows.find((row) => row.relation === relation && row.column_name === name)!.data_type,
        }])),
      }]));
      this.prisma = prisma;
      this.ready = true;
    } catch (error) {
      await prisma.$disconnect().catch(() => undefined);
      throw error;
    }
  }

  async onModuleDestroy() { await this.prisma?.$disconnect(); }

  getSchemaCatalog(): SqlSchema {
    if (!this.ready || !this.catalog) throw new Error('SEMANTIC_DATABASE_UNAVAILABLE');
    return structuredClone(this.catalog);
  }

  getRelationships(): SqlRelationship[] {
    if (!this.ready) throw new Error('SEMANTIC_DATABASE_UNAVAILABLE');
    return structuredClone(this.relationships);
  }

  async personnelOvertime(intent: Parameters<typeof personnelFM>[1]) {
    if (!this.ready || !this.prisma) throw new Error('SEMANTIC_DATABASE_UNAVAILABLE');
    return this.prisma.$transaction(async tx => {
      await tx.$executeRawUnsafe('SET TRANSACTION READ ONLY');
      await tx.$executeRawUnsafe('SET LOCAL search_path TO pg_catalog');
      await tx.$executeRawUnsafe("SET LOCAL statement_timeout = '5000ms'");
      return personnelFM(tx, intent);
    }, { isolationLevel: 'RepeatableRead', maxWait: 3000, timeout: 12000 });
  }

  async resolvePersonnelIdentity(name: string) {
    if (!this.ready || !this.prisma) throw new Error('SEMANTIC_DATABASE_UNAVAILABLE');
    return this.prisma.$transaction(async tx => {
      await tx.$executeRawUnsafe('SET TRANSACTION READ ONLY');
      await tx.$executeRawUnsafe('SET LOCAL search_path TO pg_catalog');
      return resolveLocalPersonnelIdentity(tx, name);
    }, { isolationLevel: 'RepeatableRead', maxWait: 3000, timeout: 5000 });
  }

  // The directory is used only inside this process for prompt protection and
  // rehydrating authorized conversation references. Never include it in a prompt.
  async readPersonnelDirectory(principal: AuthPrincipal) {
    if (!this.canUsePersonnelIdentity(principal) || !this.prisma) throw new Error('SQL_SEMANTIC_IDENTITY_UNAUTHORIZED');
    return this.prisma.$transaction(async tx => {
      await tx.$executeRawUnsafe('SET TRANSACTION READ ONLY');
      await tx.$executeRawUnsafe('SET LOCAL search_path TO pg_catalog');
      await tx.$executeRawUnsafe("SET LOCAL statement_timeout = '3000ms'");
      const people = await readLocalPersonnelDirectory(tx);
      if (people.length > 20000) throw new Error('SQL_SEMANTIC_IDENTITY_DIRECTORY_LIMIT');
      return people;
    }, { isolationLevel: 'RepeatableRead', maxWait: 3000, timeout: 5000 });
  }

  canUsePersonnelIdentity(principal: AuthPrincipal) {
    return Boolean(this.ready && principal.userId && principal.tenantId && principal.authMethod === 'jwt' &&
      principal.tenantId === process.env.ICN_PERSONNEL_FM_TENANT_ID);
  }

  async authorizePersonnelIdentity(input: {
    principal: AuthPrincipal; requestId: string; source: string; column: string;
    include: boolean; name?: string; personnelId?: string; personnelSet?: readonly { id: string; name: string }[];
  }): Promise<SqlIdentityAuthorization | undefined> {
    const { principal, requestId, source, column, include, name, personnelId, personnelSet } = input;
    const boundedLookup = personnelSet !== undefined;
    if (boundedLookup && (!include || name || personnelId || source !== 'public.personnel' || column !== 'public.personnel.id' || personnelSet.length < 2 || personnelSet.length > 32 || new Set(personnelSet.map(p => p.id)).size !== personnelSet.length || personnelSet.some(p => !personnelIdPattern.test(p.id)))) return undefined;
    if (!requestId || (include ? Boolean(name || personnelId) : !name)) return undefined;
    if (!approvedPersonnelIdentityColumn(source, column, include, this.getSchemaCatalog(), this.getRelationships(), boundedLookup)) return undefined;
    if (!this.canUsePersonnelIdentity(principal)) throw new Error('SQL_SEMANTIC_IDENTITY_UNAUTHORIZED');
    let ids: string[] = [];
    if (personnelSet) {
      if (!this.prisma) return undefined;
      ids = personnelSet.map(person => person.id);
      const actual = await this.prisma.$transaction(async tx => {
        await tx.$executeRawUnsafe('SET TRANSACTION READ ONLY');
        await tx.$executeRawUnsafe('SET LOCAL search_path TO pg_catalog');
        return resolveLocalPersonnelNames(tx, ids);
      }, { isolationLevel: 'RepeatableRead', maxWait: 3000, timeout: 5000 });
      if (personnelSet.some(person => !actual.has(person.id) || fold(actual.get(person.id)!) !== fold(person.name))) return undefined;
    } else if (!include && name) {
      if (personnelId !== undefined) {
        // IDs are supplied only by the server-owned, request-local identity vault.
        // Recheck the live approved directory; do not trust cached identity grants.
        if (!personnelIdPattern.test(personnelId) || !this.prisma) return undefined;
        const actual = await this.prisma.$transaction(async tx => {
          await tx.$executeRawUnsafe('SET TRANSACTION READ ONLY');
          await tx.$executeRawUnsafe('SET LOCAL search_path TO pg_catalog');
          return resolveLocalPersonnelNames(tx, [personnelId]);
        }, { isolationLevel: 'RepeatableRead', maxWait: 3000, timeout: 5000 });
        const actualName = actual.get(personnelId);
        if (!actualName || fold(actualName) !== fold(name)) return undefined;
        ids = [personnelId];
      } else {
        const match = await this.resolvePersonnelIdentity(name);
        if (match.status !== 'exact') return undefined;
        ids = [match.person.id];
      }
    }
    const grant: SqlIdentityAuthorization = Object.freeze({
      column, outputAlias: 'personnel_ref', include, ids: Object.freeze(ids), requestId,
      tenantId: principal.tenantId, userId: principal.userId, source,
    });
    this.identityGrants.set(grant, { principal: { ...principal }, requestId });
    return grant;
  }

  get isReady() { return this.ready; }

  // Request-local, bounded lookup. No discovered values leave this method.
  async diagnoseTextCaseMismatch(sql: string, parameters: SqlParameter[], signal?: AbortSignal): Promise<boolean> {
    const validated = await validateAtomicSql(sql, parameters, this.getSchemaCatalog(), this.getRelationships());
    const ident = (name: string) => {
      if (!/^[a-z_][a-z0-9_]*$/.test(name)) throw new Error('SQL_IDENTIFIER_INVALID');
      return `"${name}"`;
    };
    // One probe per diagnosis; no broad enumeration or personal columns.
    if (validated.textEqualityBindings.length !== 1 || signal?.aborted) return false;
    const binding = validated.textEqualityBindings[0]!;
    const value = parameters[binding.parameterIndex];
    if (typeof value !== 'string' || !value.trim()) return false;
    const column = ident(binding.column);
    const relation = binding.relation.split('.').map(ident).join('.');
    const probe = `SELECT ${column} AS matched_value FROM ${relation} WHERE lower(${column}) = lower($1::text) GROUP BY ${column} LIMIT 2`;
    const result = await this.execute(probe, [value], signal, 2_000);
    return result.rows.length === 1 && typeof result.rows[0]?.matched_value === 'string' && result.rows[0].matched_value !== value;
  }

  async execute(sql: string, parameters: SqlParameter[], signal?: AbortSignal, timeoutMs = QUERY_TIMEOUT_MS,
    identity?: SqlIdentityAuthorization, authorization?: { principal: AuthPrincipal; requestId: string; protectIdentity?: (name: string, id: string) => string }) {
    const queryTimeout = Math.max(1, Math.min(QUERY_TIMEOUT_MS, Math.floor(timeoutMs)));
    if (!this.prisma || !this.ready) throw new Error('SEMANTIC_DATABASE_UNAVAILABLE');
    if (signal?.aborted) throw new Error('SQL_QUERY_CANCELLED');
    if (identity) {
      const grant = this.identityGrants.get(identity);
      if (!grant || !authorization || !this.canUsePersonnelIdentity(authorization.principal) || grant.requestId !== authorization.requestId ||
          identity.requestId !== authorization.requestId || grant.principal.userId !== authorization.principal.userId ||
          grant.principal.tenantId !== authorization.principal.tenantId || grant.principal.authMethod !== authorization.principal.authMethod ||
          identity.userId !== authorization.principal.userId || identity.tenantId !== authorization.principal.tenantId ||
          identity.ids.some(id => !personnelIdPattern.test(id)))
        throw new Error('SQL_SEMANTIC_IDENTITY_AUTHORIZATION_INVALID');
    }
    const validated = await validateAtomicSql(sql, parameters, this.getSchemaCatalog(), this.getRelationships(), identity);
    try {
      const { rows, snapshot, names } = await this.prisma.$transaction(async (tx) => {
        await tx.$executeRawUnsafe('SET TRANSACTION READ ONLY');
        await tx.$executeRawUnsafe('SET LOCAL search_path TO pg_catalog');
        await tx.$executeRawUnsafe(`SET LOCAL statement_timeout = '${queryTimeout}ms'`);
        await tx.$executeRawUnsafe('SET LOCAL lock_timeout = \'3000ms\'');
        await tx.$executeRawUnsafe('SET LOCAL work_mem = \'16MB\'');
        await tx.$executeRawUnsafe('SET LOCAL max_parallel_workers_per_gather = 0');
        const snapshots = await tx.$queryRawUnsafe<Array<{ snapshot: string }>>(
          'SELECT pg_current_snapshot()::text AS snapshot');
        const snapshot = snapshots[0]?.snapshot;
        const rows = await tx.$queryRawUnsafe<Record<string, unknown>[]>(validated.sql, ...validated.parameters);
        const ids = identity?.include ? [...new Set(rows.map(row => row[identity.outputAlias]).filter((id): id is string => typeof id === 'string'))] : [];
        const names = identity?.include ? await resolveLocalPersonnelNames(tx, ids) : undefined;
        return { rows, snapshot, names };
      }, { isolationLevel: 'RepeatableRead', maxWait: 3_000, timeout: queryTimeout + 3_000 });
      if (rows.length > MAX_RESULT_ROWS) throw new Error('SQL_RESULT_LIMIT_EXCEEDED');
      if (signal?.aborted) throw new Error('SQL_QUERY_CANCELLED');
      const normalizedRows = rows.map((row) => Object.fromEntries(Object.entries(row).map(([name, value]) => [name,
        typeof value === 'bigint' ? String(value)
          : value && typeof value === 'object' && typeof (value as { toFixed?: unknown }).toFixed === 'function'
            ? (value as { toFixed: () => string }).toFixed()
            : value instanceof Date ? value.toISOString() : value,
      ])));
      if (identity?.include) {
        const ids = [...new Set(normalizedRows.map(row => row[identity.outputAlias]).filter((id): id is string => typeof id === 'string'))];
        if (identity.ids.length && (ids.length !== identity.ids.length || normalizedRows.length !== ids.length ||
            ids.some(id => !identity.ids.includes(id)))) throw new Error('SQL_SEMANTIC_IDENTITY_ENRICHMENT_FAILED');
        if (identity.ids.length) {
          const positions = new Map(identity.ids.map((id, index) => [id, index]));
          normalizedRows.sort((a, b) => positions.get(String(a[identity.outputAlias]))! - positions.get(String(b[identity.outputAlias]))!);
        }
        if (ids.some(id => !snapshot || typeof names?.get(id) !== 'string')) throw new Error('SQL_SEMANTIC_IDENTITY_ENRICHMENT_FAILED');
        for (const row of normalizedRows) {
          const id = String(row[identity.outputAlias]);
          const name = names?.get(id);
          if (!name || !personnelIdPattern.test(id)) throw new Error('SQL_SEMANTIC_IDENTITY_ENRICHMENT_FAILED');
          row[identity.outputAlias] = authorization?.protectIdentity ? authorization.protectIdentity(name, id) : name;
        }
      }
      if (Buffer.byteLength(JSON.stringify(normalizedRows), 'utf8') > MAX_RESULT_BYTES) throw new Error('SQL_RESULT_SIZE_LIMIT_EXCEEDED');
      return {
        columns: validated.columns.map(column => identity && ((identity.include && column.name === identity.outputAlias) || (identity.source === 'public.personnel' && column.classification === 'INTERNAL')) ? { ...column, classification: 'PERSONAL' } : column), rows: normalizedRows, rowCount: normalizedRows.length,
        limitReached: normalizedRows.length >= validated.limit, hasOrdering: validated.hasOrdering,
        orderedTopNEligible: validated.hasOrdering, resultStructure: validated.resultStructure,
        semanticContract: validated.semanticContract,
        provenance: completedSqlProvenance({
          sql: validated.sql, parameters: validated.parameters,
          limit: validated.limit, shape: validated.executionShape, rowCount: normalizedRows.length, snapshot
        })
      };
    } catch (error) {
      if (error instanceof Error && /^SQL_[A-Z0-9_]+$/.test(error.message)) throw error;
      const metadataCode = (error as { meta?: { code?: unknown } })?.meta?.code;
      throw Object.assign(new Error('SQL_EXECUTION_FAILED'), {
        code: 'SQL_EXECUTION_FAILED',
        ...(typeof metadataCode === 'string' && /^[0-9A-Z]{5}$/.test(metadataCode) ? { databaseCode: metadataCode } : {}),
        recoverable: true,
      });
    }
  }
}

function compatibleType(expected: string, actual: string) {
  const type = actual.toLowerCase();
  if (expected === 'text') return ['text', 'character varying', 'character'].includes(type);
  if (expected === 'integer') return ['integer', 'smallint', 'bigint'].includes(type);
  if (expected === 'numeric') return ['numeric', 'real', 'double precision', 'integer', 'smallint', 'bigint'].includes(type);
  if (expected === 'uuid') return type === 'uuid';
  if (expected === 'date') return type === 'date';
  if (expected === 'timestamptz') return type === 'timestamp with time zone';
  if (expected === 'boolean') return type === 'boolean';
  return expected === type;
}
