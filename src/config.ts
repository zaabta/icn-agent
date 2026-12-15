import 'dotenv/config';

export function requireEnv(name: string): string {
  const v = process.env[name];
  if (!v) throw new Error(`Missing ${name}; see .env.example`);
  return v;
}
// Provider credentials are resolved by the existing model settings service.
// Keep the project's documented Gemini-specific secret name as the source of truth.
if (!process.env.GOOGLE_API_KEY && process.env.GEMINI_API_KEY) {
  process.env.GOOGLE_API_KEY = process.env.GEMINI_API_KEY;
}
const explicitCompanyWorkspaceId = process.env.COMPANY_WORKSPACE_ID?.trim();
const companyWorkspaceId = explicitCompanyWorkspaceId
  ? explicitCompanyWorkspaceId.startsWith('replace-with-')
    ? undefined
    : explicitCompanyWorkspaceId
  : process.env.NODE_ENV !== 'production'
    ? process.env.DEV_TENANT_ID?.trim()
    : undefined;

export const config = {
  port: Number(process.env.PORT || 3220),
  apiHost: process.env.API_HOST || '127.0.0.1',
  databaseUrl: process.env.DATABASE_URL || 'postgres://sitepilot:sitepilot@localhost:5444/sitepilot',
  semanticProductionEnabled: process.env.ATOMIC_SEMANTIC_PRODUCTION_ENABLED === 'true',
  semanticAllowedTarget: process.env.ATOMIC_SEMANTIC_ALLOWED_TARGET?.trim(),
  semanticExpectedDatabase: process.env.ATOMIC_SEMANTIC_EXPECTED_DATABASE?.trim(),
  semanticDatabaseUrl: process.env.ATOMIC_SEMANTIC_DATABASE_URL,
  // Company knowledge uses one existing canonical workspace. DEV_TENANT_ID
  // remains a backwards-compatible local fallback only.
  companyWorkspaceId,
  installationOwnerUserId: process.env.INSTALLATION_OWNER_USER_ID?.trim(),
  tenantId: companyWorkspaceId || process.env.DEV_TENANT_ID || 'demo-workspace',
  approvedLocalModelEndpoints: (process.env.APPROVED_LOCAL_MODEL_ENDPOINTS || '')
    .split(',')
    .map((endpoint) => endpoint.trim())
    .filter(Boolean),
  maxBytes: Number(process.env.MAX_FILE_BYTES || 10485760),
  uploadDir: process.env.UPLOAD_DIR || '.sitepilot-data/uploads',
  dtosBaseUrl: process.env.DTOS_BASE_URL?.trim() || undefined,
  dtosClientId: process.env.DTOS_CLIENT_ID?.trim() || undefined,
  dtosClientSecret: process.env.DTOS_CLIENT_SECRET || undefined,
  dtosFolder: process.env.DTOS_FOLDER?.trim() || 'icn-ai',
  maxBatchFiles: Math.min(20, Math.max(1, Number(process.env.MAX_BATCH_FILES || 10))),
  maxBatchBytes: Number(process.env.MAX_BATCH_BYTES || 52428800),
  maxTenantDocuments: Math.max(1, Number(process.env.MAX_TENANT_DOCUMENTS || 1000)),
  redisUrl: process.env.REDIS_URL || 'redis://127.0.0.1:6391',
  documentQueue: process.env.DOCUMENT_QUEUE || 'sitepilot-document-processing',
  documentWorkerConcurrency: Math.min(8, Math.max(1, Number(process.env.DOCUMENT_WORKER_CONCURRENCY || 2))),
  documentJobAttempts: Math.min(5, Math.max(1, Number(process.env.DOCUMENT_JOB_ATTEMPTS || 3))),
  agentTrace: process.env.AGENT_TRACE === 'true',
  conversationOwnerId: process.env.DEV_CONVERSATION_OWNER_ID || 'diagnostic-user',
};
