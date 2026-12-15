type TargetPolicy = {
  production?: boolean;
  enabled?: boolean;
  allowedTarget?: string;
  expectedDatabase?: string;
};
const localTargets = new Set(['localhost:5432/atomic_ai_test', '127.0.0.1:5432/atomic_ai_test', '[::1]:5432/atomic_ai_test']);

export function validateAtomicSqlDatabaseTarget(connectionString: string, policy: TargetPolicy = {}) {
  let database: URL;
  try { database = new URL(connectionString); } catch { throw new Error('ATOMIC_SQL_DATABASE_URL_INVALID'); }
  if (!['postgres:', 'postgresql:'].includes(database.protocol)) throw new Error('ATOMIC_SQL_DATABASE_URL_MUST_USE_POSTGRES');
  if (!database.hostname || !/^\/[a-zA-Z0-9_]+$/.test(database.pathname) || database.hash)
    throw new Error('ATOMIC_SQL_DATABASE_URL_INVALID');
  // Do not allow driver-specific query parameters to override the verified endpoint.
  for (const key of database.searchParams.keys()) {
    if (key !== 'schema') throw new Error('ATOMIC_SQL_DATABASE_URL_OPTION_NOT_ALLOWED');
  }
  database.searchParams.delete('schema');
  const target = `${database.hostname.toLowerCase()}:${database.port || '5432'}${database.pathname}`;
  if (!policy.production && localTargets.has(target)) return database;
  if (!policy.enabled) throw new Error('SEMANTIC_ANALYTICS_PRODUCTION_DISABLED');
  if (!policy.allowedTarget || target !== policy.allowedTarget || !policy.expectedDatabase ||
      database.pathname !== `/${policy.expectedDatabase}`)
    throw new Error('ATOMIC_SQL_DATABASE_TARGET_NOT_ALLOWLISTED');
  // Remote deployments must use an independently secured private tunnel endpoint.
  return database;
}
