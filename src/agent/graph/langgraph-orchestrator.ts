import { Annotation, END, START, StateGraph } from '@langchain/langgraph';
import { randomUUID } from 'node:crypto';
import type { TypegraphService } from '../../typegraph/typegraph.service.js';
import type { StructuredDataService } from '../../documents/structured-data.service.js';
import type { BackendTools } from '../tools/backend-tools.js';
import type { AtomicSqlAnalyticsService } from '../semantic/atomic-sql-analytics.service.js';
import { runAtomicSqlQuestion } from '../semantic/atomic-sql-agent.js';
import type { AuthPrincipal } from '../../auth/auth.types.js';
import type { RuntimeModelSnapshot } from '../../llm-admin/runtime-model.js';
import type { StructuredSelection } from '../conversation/structured-selection.js';
import { fold, personnelIdPattern, type LocalPersonnel } from '../semantic/local-personnel-identity.js';
import { createPrivacyGateway, type PrivacyGateway } from '../../privacy/privacy-gateway.js';
import type { PrivacyPolicyConfig } from '../../privacy/privacy-policies.js';
import {
  createAgentToolRegistry,
  plannedToolSelections,
  type ToolCatalogEntry,
  type CachedToolEvidence,
  type ToolEvidenceResult,
  type PlannedToolSelection,
} from '../tools/tool-registry.js';
import { createPlannerNode, type AgentPlan, type PlannerState } from './planner-node.js';
import { createAnswerProvider } from './answer-provider.js';
import { createLangGraphModel } from './model-factory.js';
import { classifyCustomToolFailure } from '../tools/custom-http-tool.js';
import type {
  GraphTurn,
  GraphProgress,
  GraphUsage,
  RouterModel,
  PlannerModel,
  AnswerModel,
  GraphSource,
} from './graph-model-types.js';
export type {
  GraphTurn,
  GraphProgress,
  GraphUsage,
  RouterModel,
  PlannerModel,
  AnswerModel,
  GraphSource,
} from './graph-model-types.js';

export type GraphResult = {
  answer: string;
  sources: GraphSource[];
  persistenceSources: GraphSource[];
  evidenceReferences: Array<{
    claimIndex: number;
    evidenceIds: string[];
    citationIds: string[];
    sources: GraphSource[];
  }>;
  toolsCalled: string[];
  citationValidation: 'valid' | 'no-evidence' | 'fallback';
  verificationStatus: 'unverified' | 'not_required';
  outcome: 'success' | 'empty' | 'clarification' | 'failure';
  executionStatus: 'completed' | 'failed';
  requestId: string;
  terminationReason: string;
  llmCalls: number;
  contextRelevant: boolean;
  pendingToolCall: PendingToolCall | null;
  toolEvidence: CachedToolEvidence[];
};
export const SITEPILOT_GRAPH_EDGES = [
  'START->agent',
  'agent->tool_executor|answer_provider',
  'tool_executor->tool_executor|agent|answer_provider',
  'answer_provider->END',
] as const;
const MAX_PLANNING_ITERATIONS = 5;
const MAX_TOOL_EXECUTIONS = 5;
const MAX_REQUEST_LLM_CALLS = 16;
type ToolResult = ToolEvidenceResult;
export type PendingToolCall = {
  kind?: 'intent';
  toolId: string;
  args: Record<string, unknown>;
  missingFields: string[];
  intent: string;
  attempts: number;
};

function canonicalArgs(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalArgs);
  if (value && typeof value === 'object') return Object.fromEntries(
    Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, canonicalArgs(item)]));
  return value;
}

function toolCallKey(selection: { id: string; args: unknown }) {
  return `${selection.id}:${JSON.stringify(canonicalArgs(selection.args))}`;
}

function cachedToolResults(evidence: CachedToolEvidence[], principal: AuthPrincipal): ToolResult[] {
  return evidence.map((item) => ({
    requestedScope: item.requestedScope, name: item.toolId, kind: 'tool', capturedAt: item.capturedAt, invocationId: item.invocationId,
    classification: item.classification, version: item.version, input: item.input, inputSchema: item.inputSchema,
    result: item.data, outputSchema: item.outputSchema,
    scope: item.scope ?? { tenantId: principal.tenantId, userId: principal.userId },
    ...(item.scope && item.execution ? { execution: item.execution } : {}),
  }));
}

function cacheableToolEvidence(results: ToolResult[], privacy: PrivacyGateway): CachedToolEvidence[] {
  const latest: CachedToolEvidence[] = [];
  for (const entry of results) {
    if (
      entry.kind !== 'tool' ||
      !Number.isInteger(entry.version) ||
      entry.result === undefined ||
      (entry.execution && (entry.execution.status !== 'completed' ||
        entry.execution.evidence.authorization !== 'authorized' ||
        entry.execution.evidence.completeness === 'incomplete'))
    )
      continue;
    let input = entry.input;
    let inputSchema = entry.inputSchema;
    let outputSchema = entry.outputSchema;
    let data = entry.result;
    // SQL results are already bounded by the execution service. Preserve complete
    // rows in encrypted conversation storage, independently of prompt budgets.
    const cacheLimit = entry.name === 'sql_analytics' ? 160_000 : 6000;
    try {
      if (JSON.stringify({ input, inputSchema, data, outputSchema }).length > cacheLimit && entry.name === 'sql_analytics') {
        const result = entry.result as any;
        const rows = Array.isArray(result?.rows) ? result.rows.slice() : [];
        while (rows.length && JSON.stringify({ input, inputSchema, data: { ...result, rows, contextTruncated: true }, outputSchema }).length > cacheLimit) rows.pop();
        data = { ...result, rows, contextTruncated: rows.length < (result.rowCount ?? rows.length), rowsOmitted: Math.max(0, (result.rowCount ?? rows.length) - rows.length) };
      }
      if (JSON.stringify({ input, inputSchema, data, outputSchema }).length > cacheLimit) continue;
    } catch {
      continue;
    }
    const localPersonnelReferences = entry.name === 'sql_analytics' && entry.scope &&
      entry.execution?.evidence.authorization === 'authorized'
      ? privacy.exportPersonnelReferences({ input, data, requestedScope: entry.requestedScope }) : [];
    latest.push({
      ...(localPersonnelReferences.length ? { localPersonnelReferences } : {}),
      ...(entry.scope ? { scope: entry.scope } : {}),
      ...(entry.requestedScope ? { requestedScope: entry.requestedScope } : {}),
      ...(entry.execution ? { execution: entry.execution } : {}),
      toolId: entry.name,
      version: entry.version as number,
      input,
      ...(inputSchema ? { inputSchema } : {}),
      data,
      ...(outputSchema ? { outputSchema } : {}),
      capturedAt: entry.capturedAt ?? new Date().toISOString(),
      ...(entry.classification ? { classification: entry.classification } : {}),
      ...(entry.invocationId ? { invocationId: entry.invocationId } : {}),
    });
  }
  return latest.slice(-4);
}

export function rehydratePersonnelEvidence(evidence: CachedToolEvidence[], principal: AuthPrincipal,
  privacy: PrivacyGateway, directory: readonly LocalPersonnel[]): CachedToolEvidence[] {
  const namesById = new Map(directory.map(person => [person.id, person.name]));
  return evidence.flatMap(item => {
    const references = item.localPersonnelReferences;
    if (!references?.length) {
      const data = item.data as { rows?: Array<{ personnel_ref?: unknown }> } | null;
      if (item.toolId === 'sql_analytics' && Array.isArray(data?.rows) &&
          data.rows.some(row => typeof row?.personnel_ref === 'string' && row.personnel_ref.startsWith('⟦VALUE:'))) return [];
      return [item];
    }
    const capturedAt = Date.parse(item.capturedAt);
    if (principal.authMethod !== 'jwt' || item.toolId !== 'sql_analytics' || item.classification !== 'AGGREGATE' ||
        item.scope?.tenantId !== principal.tenantId || item.scope?.userId !== principal.userId ||
        item.execution?.status !== 'completed' || item.execution.evidence.authorization !== 'authorized' ||
        item.execution.evidence.completeness === 'incomplete' || !Number.isFinite(capturedAt) ||
        capturedAt > Date.now() + 60_000 || Date.now() - capturedAt > 30 * 60_000 || references.length > 100)
      return [];
    const rows = (item.data as { rows?: Array<{ personnel_ref?: unknown }> } | null)?.rows;
    if (!Array.isArray(rows) || rows.some(row => row?.personnel_ref !== undefined &&
      !references.some(ref => ref.reference === row.personnel_ref))) return [];
    const mappings = new Map<string, string>();
    const present = new Set((JSON.stringify({ input: item.input, data: item.data, requestedScope: item.requestedScope }) ?? '').match(/⟦VALUE:STRING:[^⟧]+⟧/g) ?? []);
    for (const { reference, id } of references) {
      if (!/^⟦VALUE:STRING:[0-9a-f-]{36}⟧$/i.test(reference) || !personnelIdPattern.test(id) || mappings.has(reference) || !present.has(reference)) return [];
      const name = namesById.get(id);
      if (!name) return [];
      const token = privacy.protectIdentity(name, id);
      if (!privacy.getPersonnelReference(token)) return [];
      mappings.set(reference, token);
    }
    // Replace only in the scoped decrypted cache. Fresh tokens are unavailable
    // to user-supplied old messages or arbitrary copied references.
    const refresh = <T>(value: T): T => value === undefined ? value : JSON.parse(
      JSON.stringify(value).replace(/⟦VALUE:STRING:[^⟧]+⟧/g, token => mappings.get(token) ?? token),
    ) as T;
    const { localPersonnelReferences: _local, ...rest } = item;
    const hydrated = { ...rest, input: refresh(item.input), data: refresh(item.data),
      requestedScope: refresh(item.requestedScope) };
    return [{ ...hydrated, localPersonnelReferences: privacy.exportPersonnelReferences(hydrated) }];
  });
}

const GraphState = Annotation.Root({
  message: Annotation<string>,
  history: Annotation<GraphTurn[]>,
  memories: Annotation<Array<{ category: string; content: string }>>,
  previousSelection: Annotation<StructuredSelection | undefined>,
  previousContext: Annotation<
    | { summary?: string; entities?: string[]; sources?: Array<{ documentId?: string; filename: string; sourceRef: string }> }
    | undefined
  >,
  principal: Annotation<AuthPrincipal>,
  signal: Annotation<AbortSignal>,
  requestId: Annotation<string>,
  runtime: Annotation<{
    router: RuntimeModelSnapshot;
    planner: RuntimeModelSnapshot;
    answer: RuntimeModelSnapshot;
  }>,
  backendTools: Annotation<BackendTools | undefined>,
  progress: Annotation<GraphProgress | undefined>,
  route: Annotation<'workspace' | 'conversation'>,
  contextRelevant: Annotation<boolean>,
  catalog: Annotation<ToolCatalogEntry[]>,
  plan: Annotation<AgentPlan | undefined>,
  pendingToolCall: Annotation<PendingToolCall | null>,
  recoveryContext: Annotation<PlannerState['recoveryContext']>,
  boundSubjects: Annotation<string[]>,
  entityIssue: Annotation<PlannerState['entityIssue']>,
  toolEvidence: Annotation<CachedToolEvidence[]>,
  toolResults: Annotation<ToolResult[]>,
  toolsCalled: Annotation<string[]>,
  sourceLimitations: Annotation<string[]>,
  persistenceSources: Annotation<GraphSource[]>,
  answer: Annotation<string>,
  sources: Annotation<GraphSource[]>,
  evidenceReferences: Annotation<
    Array<{ claimIndex: number; evidenceIds: string[]; citationIds: string[]; sources: GraphSource[] }>
  >,
  citationValidation: Annotation<GraphResult['citationValidation']>,
  verificationStatus: Annotation<GraphResult['verificationStatus']>,
  outcome: Annotation<GraphResult['outcome']>,
  llmCalls: Annotation<number>,
  pendingSelections: Annotation<PlannedToolSelection[]>,
  attemptedToolCalls: Annotation<string[]>,
  executionAttempts: Annotation<number>,
  planningAttempts: Annotation<number>,
  lastToolFailure: Annotation<Record<string, unknown> | undefined>,
  terminationReason: Annotation<string | undefined>,
  consumeLlmCall: Annotation<(() => void) | undefined>,
  startedAt: Annotation<number>,
});

/** Build a request-scoped graph. Existing TypeGraph and authorized BackendTools remain the only data access paths. */
export function createLangGraphOrchestrator(deps: {
  typegraph: TypegraphService;
  structuredData?: StructuredDataService;
  principal: AuthPrincipal;
  privacyPolicyConfig?: PrivacyPolicyConfig;
  resolveDocumentClassifications?: (ids: string[], tenantId: string) => Promise<Map<string, string>>;
  onPrivacyMetrics?: (metrics: ReturnType<ReturnType<typeof createPrivacyGateway>['snapshotMetrics']>) => Promise<void> | void;
  backendTools?: BackendTools;
  atomicSqlAnalytics?: AtomicSqlAnalyticsService;
  capabilities?: { sqlAnalytics: boolean; rag: boolean; mcp: boolean; customTools: boolean };
  onToolAudit?: (action: string, details: Record<string, unknown>) => Promise<void> | void;
  executionContext?: { conversationId: string; logicalRequestId: string };
  runtime: { router: RuntimeModelSnapshot; planner: RuntimeModelSnapshot; answer: RuntimeModelSnapshot };
  progress?: GraphProgress;
  onDiagnostic?: (event: Record<string, unknown>) => void;
  onUsage?: (record: GraphUsage) => Promise<void> | void;
  onPlannerDiagnostic?: (diagnostic: {
    requestId: string;
    tenantId: string;
    availableToolIds: string[];
    selectedOperation: string;
    selectedToolId?: string;
    schemaValidationOutcome: string;
  }) => Promise<void> | void;
  models?: { router: RouterModel; planner: PlannerModel; answer: AnswerModel };
}) {
  const reportDiagnostic = (event: Record<string, unknown>) => {
    try { deps.onDiagnostic?.(event); } catch { /* Diagnostics must not alter execution. */ }
  };
  const privacy = createPrivacyGateway(deps.privacyPolicyConfig, deps.principal.tenantId);
  const toolRegistry = createAgentToolRegistry(deps);
  const sqlGenerationCalls = new Map<string, number>();
  const takeSqlGenerationCalls = (requestId: string) => {
    const calls = sqlGenerationCalls.get(requestId) ?? 0;
    sqlGenerationCalls.delete(requestId);
    return calls;
  };
  const activeCapabilities = deps.capabilities ?? { sqlAnalytics: true, rag: true, mcp: true, customTools: true };
  const plan = createPlannerNode({
    privacy,
    model: deps.models?.planner,
    routerModel: deps.models?.router,
    onUsage: deps.onUsage,
    onDiagnostic: deps.onPlannerDiagnostic,
    onExecutionDiagnostic: reportDiagnostic,
  });
  const planner = async (state: PlannerState & {
    plan?: AgentPlan;
    toolsCalled: string[];
    planningAttempts: number;
    executionAttempts: number;
    attemptedToolCalls: string[];
    pendingSelections: PlannedToolSelection[];
    lastToolFailure?: Record<string, any>;
    contextRelevant: boolean;
    toolResults: ToolResult[];
  }) => {
    if (state.planningAttempts >= MAX_PLANNING_ITERATIONS || state.signal.aborted ||
      state.llmCalls >= MAX_REQUEST_LLM_CALLS) {
      return { plan: state.plan, pendingSelections: [],
        terminationReason: state.llmCalls >= MAX_REQUEST_LLM_CALLS ? 'llm_call_limit' as const : 'planning_limit' as const };
    }
    const catalog = state.catalog.length ? state.catalog : await toolRegistry.catalog(state.principal);
    const planned = await plan({ ...state, catalog, currentToolResults: state.toolResults,
      planningAttempts: state.planningAttempts });
    const assessment = planned.plan.evidenceAssessment;
    const selectedIds = new Set(assessment?.evidenceIds ?? []);
    const priorToolResults = planned.plan.route === 'workspace' && planned.plan.operation === 'respond' &&
      planned.plan.contextRelevant && assessment?.status === 'sufficient' && !state.toolResults.length
      ? cachedToolResults((state.toolEvidence ?? []).filter((item, index) =>
          selectedIds.has(`P${index + 1}`) &&
          (!item.scope || (item.scope.tenantId === state.principal.tenantId && item.scope.userId === state.principal.userId)) &&
          catalog.some((tool) => tool.id === item.toolId && tool.version === item.version) &&
          !(item.data as { contextTruncated?: boolean } | null)?.contextTruncated), state.principal)
      : state.toolResults;
    const selectedPriorIds = (state.toolEvidence ?? []).map((_, index) => `P${index + 1}`).filter(id => selectedIds.has(id));
    const remapLocal = planned.plan.localMeasure?.evidenceId.startsWith('P') &&
      !state.toolResults.length && priorToolResults.length === 1 && selectedPriorIds.length === 1 &&
      planned.plan.localMeasure.evidenceId === selectedPriorIds[0] && priorToolResults[0].execution;
    const selectedCurrent = planned.plan.route === 'workspace' && planned.plan.operation === 'respond' &&
      assessment?.status === 'sufficient' && state.toolResults.length > 0 &&
      selectedIds.size > 0 && [...selectedIds].every(id => /^T[1-9]\d*$/.test(id) && Number(id.slice(1)) <= state.toolResults.length);
    const selectedCurrentResults = selectedCurrent ? state.toolResults.filter((_, i) => selectedIds.has(`T${i + 1}`)) : priorToolResults;
    const originalIds = selectedCurrent ? state.toolResults.map((_, i) => `T${i + 1}`).filter(id => selectedIds.has(id)) : !state.toolResults.length ? selectedPriorIds : [];
    const remapIds = originalIds.length > 0 && originalIds.length === selectedCurrentResults.length && planned.plan.operation === 'respond';
    const effectivePlan = { ...planned.plan,
      ...(remapIds ? { evidenceAssessment: { ...assessment!, evidenceIds: originalIds.map((_, i) => `T${i + 1}`) },
        ...(planned.plan.localMeasure && originalIds.includes(planned.plan.localMeasure.evidenceId) ? { localMeasure: { ...planned.plan.localMeasure, evidenceId: `T${originalIds.indexOf(planned.plan.localMeasure.evidenceId) + 1}` } } : {}) } : {}),
      ...(planned.plan.scopeResolution ? {} : state.plan?.scopeResolution ? { scopeResolution: state.plan.scopeResolution } : {}),
      ...(remapLocal ? { localMeasure: { ...planned.plan.localMeasure!, evidenceId: 'T1' },
        evidenceAssessment: { ...assessment!, evidenceIds: ['T1'] } } : {}),
      ...(planned.plan.resolvedRequest ? {} : state.plan?.resolvedRequest ? { resolvedRequest: state.plan.resolvedRequest } : {}) };
    const pendingIntent = state.pendingToolCall?.kind === 'intent' ? state.pendingToolCall : null;
    if (pendingIntent && !effectivePlan.pendingDisposition)
      throw new Error('INTENT_DISPOSITION_REQUIRED');
    if (pendingIntent && effectivePlan.pendingDisposition === 'resume' &&
      ['retrieve', 'registered_tool', 'sequence'].includes(effectivePlan.operation) && !effectivePlan.resolvedRequest)
      throw new Error('RESOLVED_REQUEST_REQUIRED');
    const task = effectivePlan.resolvedRequest ?? state.plan?.resolvedRequest ?? state.message;
    const selection = effectivePlan.entitySelection;
    const boundSubjects = state.boundSubjects?.length ? state.boundSubjects : planned.selectedEntities;
    const rawSelections = plannedToolSelections(effectivePlan, task).flatMap(call => {
      if (call.id !== 'sql_analytics') return [call];
      if (!selection || selection === 'none') {
        if (boundSubjects.length && !boundSubjects.every(ref => task.includes(ref))) return [];
        return [call];
      }
      // Keep each selection inside the validated parameter and tool argument limits.
      const refs = planned.selectedEntities;
      if (refs.length !== boundSubjects.length || refs.some((ref, index) => ref !== boundSubjects[index])) return [];
      const size = selection.mode === 'individual' ? 1 : 20;
      const calls: PlannedToolSelection[] = [];
      const description = task.replace(/⟦VALUE:STRING:[^⟧]+⟧/g, '').trim();
      for (let i = 0; i < refs.length; i += size) {
        const subset = refs.slice(i, i + size);
        calls.push({ id: call.id, args: { task: description + '\nSelected subjects: ' + subset.join(' ') } });
      }
      if (!calls.length || calls.length + state.executionAttempts > MAX_TOOL_EXECUTIONS)
        throw new Error('SQL_SEMANTIC_IDENTITY_PLAN_REQUIRED');
      return calls;
    });
    let candidates = rawSelections;
    let priorAttempts = state.attemptedToolCalls;
    const failedCall = state.lastToolFailure;
    if (failedCall?.status === 'failed') {
      if (planned.plan.recoveryAction === 'retry' && failedCall.retrySafe) {
        candidates = rawSelections.filter(({ id }) => id === failedCall.toolId).slice(0, 1)
          .map((item) => ({ ...item, args: failedCall.args ?? item.args }));
        const failedKey = toolCallKey({ id: failedCall.toolId, args: failedCall.args });
        priorAttempts = priorAttempts.filter((key) => key !== failedKey);
      } else if (planned.plan.recoveryAction === 'alternative') {
        candidates = rawSelections.filter(({ id }) => id !== failedCall.toolId);
      } else candidates = [];
    }
    const documentRecovery = state.recoveryContext?.category === 'DOCUMENT_SEARCH_RETURNED_NO_HITS';
    if (documentRecovery) {
      const recovery = state.recoveryContext!;
      candidates = planned.plan.recoveryAction === 'retry' && recovery.retrySafe
        ? candidates.filter(({ id, args }) => {
            if (id !== 'document_search') return false;
            const next = args as Record<string, unknown>;
            const sameSource = next.source === recovery.source && next.documentId === recovery.documentId;
            const queryChanged = typeof next.query === 'string' && next.query !== recovery.attemptedQuery;
            const modeChanged = next.mode === 'document' && recovery.availableStrategies?.includes('bounded_document_retrieval') && recovery.mode !== 'document';
            const sameMode = (next.mode ?? 'relevant') === (recovery.mode ?? 'relevant');
            return sameSource && (queryChanged || modeChanged) && (sameMode || modeChanged);
          })
        : [];
    }
    const attempted = new Set(priorAttempts);
    const pendingSelections = candidates.filter(({ id, args }) => {
      const key = toolCallKey({ id, args });
      if (attempted.has(key)) {
        console.info(JSON.stringify({ event: 'agent_tool_execution_skipped', requestId: state.requestId,
          route: state.route, selectedToolId: id, reason: 'identical_invocation_already_attempted' }));
        return false;
      }
      // Also deduplicate selections queued by this same plan.
      attempted.add(key);
      return true;
    });
    const duplicateOnly = rawSelections.length > 0 && !pendingSelections.length &&
      rawSelections.every((selection) => attempted.has(toolCallKey(selection)));
    const planNeedsTool = ['registered_tool', 'retrieve', 'sequence'].includes(planned.plan.operation);
    const repeatedInvalidCall = state.lastToolFailure?.status === 'invalid' && !pendingSelections.length;
    const rejectedDocumentRecovery = documentRecovery && rawSelections.length > 0 && !pendingSelections.length;
    const missingFields = state.pendingToolCall?.missingFields ?? [];
    const finalPlan = repeatedInvalidCall ? {
      ...effectivePlan, operation: 'clarify' as const,
      reply: effectivePlan.reply ?? `Please provide valid values for: ${missingFields.join(', ') || 'the required tool arguments'}.`,
    } : rejectedDocumentRecovery ? { ...effectivePlan, operation: 'respond' as const } : effectivePlan;
    const terminationReason = pendingSelections.length ? undefined :
      repeatedInvalidCall ? 'planner_requested_clarification' :
      rejectedDocumentRecovery ? 'recovery_not_authorized' :
      planNeedsTool && rawSelections.length ? 'duplicate_invocation' :
      finalPlan.operation === 'clarify' ? 'planner_requested_clarification' :
      state.lastToolFailure ? 'recovery_no_progress' : 'agent_selected_no_tool';
    let nextPending = state.pendingToolCall;
    if (effectivePlan.pendingDisposition === 'new_request') nextPending = null;
    if (finalPlan.operation === 'clarify' && finalPlan.missingFields?.length && finalPlan.reply?.trim()) {
      const previous = pendingIntent && effectivePlan.pendingDisposition === 'resume' ? pendingIntent : null;
      // Persist user-supplied text, not model-generated tool arguments or privacy references.
      const intent = previous ? `${previous.intent}\n${state.message}` : state.message;
      if (intent.length > 6000 || (previous?.attempts ?? 0) >= 2) {
        // End the bounded clarification chain without failing the SSE request.
        // The existing localized clarification reply is returned; no stale intent is persisted.
        nextPending = null;
      } else nextPending = { kind: 'intent', toolId: 'intent_clarification', args: {},
        missingFields: finalPlan.missingFields, intent, attempts: (previous?.attempts ?? 0) + 1 };
    } else if (finalPlan.operation === 'clarify' && !nextPending) {
      throw new Error('INTENT_CLARIFICATION_FIELDS_REQUIRED');
    } else if (finalPlan.operation !== 'clarify' && pendingIntent) nextPending = null;
    return {
      ...planned, boundSubjects, pendingToolCall: nextPending, plan: finalPlan, route: finalPlan.route,
      contextRelevant: finalPlan.contextRelevant,
      catalog,
      toolResults: selectedCurrentResults,
      planningAttempts: state.planningAttempts + 1, pendingSelections,
      terminationReason,
      attemptedToolCalls: priorAttempts,
      ...(pendingSelections.length ? { lastToolFailure: undefined } : {}),
    };
  };

  const toolExecutor = async (state: typeof GraphState.State) => {
    privacy.setExecutionStage('tool_execution');
    const selection = state.pendingSelections[0];
    if (!selection) {
      return { pendingSelections: [],
        terminationReason: state.terminationReason ?? (state.route === 'conversation' ? 'conversation_complete' : 'planner_selected_no_tool') };
    }
    if (state.executionAttempts >= MAX_TOOL_EXECUTIONS) return { pendingSelections: [], terminationReason: 'execution_limit' };
    const pendingToolCall = state.pendingToolCall?.kind !== 'intent' && state.pendingToolCall?.toolId === selection.id ? {
      ...selection, args: { ...state.pendingToolCall.args, ...(selection.args as Record<string, unknown> ?? {}) },
    } : selection;
    const key = toolCallKey(pendingToolCall);
    if (state.attemptedToolCalls.includes(key)) return {
      pendingSelections: [], terminationReason: 'duplicate_invocation',
      recoveryContext: { category: 'DUPLICATE_TOOL_INVOCATION', retrySafe: false, attemptedCalls: state.attemptedToolCalls.slice(-5) },
    };
    const startedAt = performance.now();
    let result: Awaited<ReturnType<typeof toolRegistry.execute>>;
    try {
      result = await toolRegistry.execute(pendingToolCall, {
        principal: state.principal, route: state.route, signal: state.signal, requestId: state.requestId,
        invocationId: randomUUID(), previousSelection: state.previousSelection,
        maxContextChars: state.runtime.answer.maxContextChars ?? 16_000, catalog: state.catalog,
        backendTools: state.backendTools, progress: state.progress,
        audit: deps.onToolAudit, restore: (value, schema) => privacy.restoreForTool(value, schema, pendingToolCall.id === 'sql_analytics'),
        runSqlAnalytics: deps.atomicSqlAnalytics?.isReady ? (task) => runAtomicSqlQuestion({
          selectionMode: state.plan?.entitySelection && state.plan.entitySelection !== 'none'
            ? state.plan.entitySelection.mode : undefined,
          service: deps.atomicSqlAnalytics!, question: task, originalRequest: state.message, history: state.history,
          runtime: state.runtime.planner, requestId: state.requestId, signal: state.signal, privacy,
          principal: state.principal,
          model: deps.models?.planner,
          consumeLlmCall: () => {
            state.consumeLlmCall?.();
            sqlGenerationCalls.set(state.requestId, (sqlGenerationCalls.get(state.requestId) ?? 0) + 1);
          },
          onUsage: deps.onUsage,
          onDiagnostic: reportDiagnostic,
        }) : undefined,
      });
    } catch (error) {
      const failure = classifyCustomToolFailure(error);
      const code = error instanceof Error && /^[A-Z][A-Z0-9_]{2,80}$/.test(error.message) ? error.message : 'TOOL_EXECUTION_FAILED';
      console.info(JSON.stringify({ event: 'agent_tool_execution_result', requestId: state.requestId,
        toolId: selection.id, status: 'failed', recoverable: Boolean(failure?.recoverable),
        durationMs: Math.round(performance.now() - startedAt), errorCode: code }));
      reportDiagnostic({ event: 'agent_tool_execution_result', requestId: state.requestId,
        toolId: selection.id, status: 'failed', recoverable: Boolean(failure?.recoverable),
        durationMs: Math.round(performance.now() - startedAt), errorCode: code });
      const unsupportedSql = selection.id === "sql_analytics" && code === "SQL_CAPABILITY_UNAVAILABLE";
      const exhaustedSql = selection.id === "sql_analytics" && code === "SQL_ANALYTICS_FAILED";
      const rejectedPlan = selection.id === "sql_analytics" && [
        "SQL_SEMANTIC_PLAN_INVALID", "SQL_SEMANTIC_IDENTITY_PLAN_REQUIRED",
        "SQL_SEMANTIC_IDENTITY_REFERENCE_REQUIRED", "SQL_SEMANTIC_IDENTITY_REFERENCE_INVALID",
        "SQL_SEMANTIC_IDENTITY_AMBIGUOUS", "SQL_SEMANTIC_IDENTITY_ENRICHMENT_FAILED",
      ].includes(code);
      if (!failure?.recoverable && !exhaustedSql && !unsupportedSql && !rejectedPlan) throw error;
      return {
        llmCalls: state.llmCalls + takeSqlGenerationCalls(state.requestId),
        attemptedToolCalls: [...state.attemptedToolCalls, key], executionAttempts: state.executionAttempts + 1,
        pendingSelections: [], lastToolFailure: { status: 'failed', toolId: selection.id, code, args: selection.args, recoverable: Boolean(failure?.recoverable), retrySafe: Boolean(failure?.retrySafe) },
        recoveryContext: failure?.recoverable ? { category: failure.category, failedToolId: selection.id, retrySafe: Boolean(failure.retrySafe), attemptedCalls: [...state.attemptedToolCalls, key].slice(-5) } : undefined,
        sourceLimitations: [...state.sourceLimitations, rejectedPlan ? 'The semantic plan failed validation. No SQL result was produced; do not infer a numeric answer or absence of records.' : unsupportedSql ? 'The SQL capability assessment reported a missing required measure, grain, source or relationship. No SQL result was produced; explain the limitation without claiming verified absence across other sources.' : exhaustedSql ? 'The authorized SQL tool could not produce a validated query within its retry budget.' : 'An authorized tool could not retrieve data because the upstream service or network was unavailable.'],
        terminationReason: failure?.recoverable ? undefined : 'tool_execution_failed',
      };
    }
    const attemptedToolCalls = [...state.attemptedToolCalls, key];
    const executionAttempts = state.executionAttempts + 1;
    console.info(JSON.stringify({ event: 'agent_tool_execution_result', requestId: state.requestId,
      toolId: selection.id, status: result.status, durationMs: Math.round(performance.now() - startedAt),
      ...(result.status === 'invalid' ? { validationIssues: result.validationIssues?.map(({ path, code }) => ({ path, code })) ?? [] } : {}) }));
    reportDiagnostic({ event: 'agent_tool_execution_result', requestId: state.requestId,
      toolId: selection.id, status: result.status, durationMs: Math.round(performance.now() - startedAt),
      ...(result.status === 'invalid' ? { validationIssues: result.validationIssues?.map(({ path, code }) => ({ path, code })) ?? [] } : {}) });
    if (result.status === 'unavailable') return {
      attemptedToolCalls, executionAttempts, pendingSelections: [],
      lastToolFailure: { status: 'failed', toolId: selection.id, code: 'TOOL_UNAVAILABLE', recoverable: false },
      terminationReason: 'tool_unavailable',
    };
    if (result.status === 'invalid') return {
      llmCalls: state.llmCalls + takeSqlGenerationCalls(state.requestId),
      attemptedToolCalls, executionAttempts, pendingSelections: [],
      lastToolFailure: { status: 'invalid', toolId: selection.id, validationIssues: result.validationIssues ?? [], recoverable: true },
      recoveryContext: { category: 'TOOL_ARGUMENT_VALIDATION', failedToolId: selection.id, retrySafe: false,
        validationIssues: result.validationIssues ?? [], attemptedCalls: attemptedToolCalls.slice(-5),
        remainingExecutionAttempts: Math.max(0, MAX_TOOL_EXECUTIONS - executionAttempts) },
      ...(result.missingFields.length ? { pendingToolCall: { toolId: selection.id,
        args: (selection.args && typeof selection.args === 'object' ? selection.args : {}) as Record<string, unknown>,
        missingFields: result.missingFields, intent: state.pendingToolCall?.intent ?? state.message,
        attempts: (state.pendingToolCall?.attempts ?? 0) + 1 } } : {}),
    };
    if (result.result.execution) {
      const { evidence } = result.result.execution;
      reportDiagnostic({ event: 'agent_tool_evidence', requestId: state.requestId, toolId: selection.id,
        execution: evidence.execution, authorization: evidence.authorization, completeness: evidence.completeness,
        intentSatisfied: evidence.intentSatisfied, answerVerified: evidence.answerVerified, reason: evidence.reason });
    }
    const toolResults = [...state.toolResults, { ...result.result,
      ...(state.plan?.scopeResolution ? { requestedScope: state.plan.scopeResolution } : {}) }];
    const toolEvidence = cacheableToolEvidence(toolResults, privacy);
    const nextSelections = state.pendingSelections.slice(1);
    const doc = result.result.kind === 'documents' ? result.result.result as any : undefined;
    const noDocHits = result.result.name === 'documentSearch' && !doc?.hits?.length;
    // Recovery describes the latest execution, not a previously resolved failure.
    let recoveryContext: PlannerState['recoveryContext'] = undefined;
    if (noDocHits && nextSelections.length === 0) {
      const args = selection.args as Record<string, unknown>;
      const hasAuthorizedCandidates = Number(doc?.diagnostics?.candidateDocumentCount ?? 0) > 0;
      recoveryContext = { category: 'DOCUMENT_SEARCH_RETURNED_NO_HITS', failedToolId: selection.id, retrySafe: true,
        attemptedQuery: typeof args.query === 'string' ? args.query : state.message,
        ...(typeof args.source === 'string' ? { source: args.source } : {}),
        ...(typeof args.documentId === 'string' ? { documentId: args.documentId } : {}),
        ...(args.mode === 'relevant' || args.mode === 'document' ? { mode: args.mode } : {}),
        ...(Number.isInteger(args.offset) ? { offset: Number(args.offset) } : {}),
        attemptedCalls: attemptedToolCalls.slice(-5), availableStrategies: hasAuthorizedCandidates
          ? ['rephrase_hybrid_query', ...(doc.documentLocations?.length === 1 ? ['bounded_document_retrieval'] : [])]
          : [],
        remainingExecutionAttempts: Math.max(0, MAX_TOOL_EXECUTIONS - executionAttempts) };
    }
    const finalTerminationReason = executionAttempts >= MAX_TOOL_EXECUTIONS && nextSelections.length ? 'execution_limit' : undefined;
    return {
      llmCalls: state.llmCalls + takeSqlGenerationCalls(state.requestId),
      toolResults, toolsCalled: [...state.toolsCalled, result.result.name], toolEvidence,
      pendingSelections: nextSelections, attemptedToolCalls, executionAttempts,
      sourceLimitations: [...state.sourceLimitations, ...(result.result.sourceLimitations ?? [])],
      pendingToolCall: null,
      recoveryContext,
      terminationReason: finalTerminationReason,
      lastToolFailure: undefined,
    };
  };

  const afterAgent = (state: typeof GraphState.State) => {
    const destination = state.pendingSelections.length && state.executionAttempts < MAX_TOOL_EXECUTIONS
      ? 'tool_executor' : 'answer_provider';
    console.info(JSON.stringify({ event: 'agent_graph_transition', from: 'agent', to: destination,
      requestId: state.requestId, planningIteration: state.planningAttempts, executionAttempts: state.executionAttempts, llmCalls: state.llmCalls }));
    return destination;
  };
  const afterToolExecution = (state: typeof GraphState.State) => {
    const latest = state.toolResults.at(-1);
    // A completed read-only invocation is not proof that the request is covered.
    // Reassess once the queued actions finish, retaining the existing budgets.
    const lastSelection = state.attemptedToolCalls.at(-1);
    const completedReadOnly = state.catalog.some((tool) => tool.readOnly === true &&
      lastSelection?.startsWith(`${tool.id}:`));
    const evidence = latest?.execution?.evidence;
    // Only bypass reassessment when the tool explicitly verifies complete intent coverage.
    const verifiedCoverage = latest?.execution?.status === 'completed' &&
      evidence?.authorization === 'authorized' && evidence.completeness === 'complete' &&
      evidence.intentSatisfied === true && evidence.answerVerified === 'verified' &&
      state.executionAttempts === 1 && state.plan?.operation === 'registered_tool';
    // A second SQL generation cannot fetch another page of this bounded read.
    const cappedDetail = state.executionAttempts === 1 && state.toolResults.length === 1 &&
      state.plan?.operation === 'registered_tool' && latest?.name === 'sql_analytics' &&
      evidence?.reason === 'possible_row_truncation' && evidence.authorization === 'authorized' &&
      latest.execution?.status === 'completed' && Boolean((latest.result as { recordOutputs?: unknown })?.recordOutputs);
    const needsAgent = (completedReadOnly && !verifiedCoverage) || state.lastToolFailure !== undefined ||
      latest?.execution?.evidence.completeness === 'incomplete' || latest?.sourceLimitations?.length ||
      state.recoveryContext?.category === 'DOCUMENT_SEARCH_RETURNED_NO_HITS';
    const destination = state.terminationReason || state.executionAttempts >= MAX_TOOL_EXECUTIONS
      ? 'answer_provider'
      : state.pendingSelections.length ? 'tool_executor'
        : !cappedDetail && needsAgent && state.planningAttempts < MAX_PLANNING_ITERATIONS && state.llmCalls < MAX_REQUEST_LLM_CALLS - 3 && !state.signal.aborted
          ? 'agent' : 'answer_provider';
    console.info(JSON.stringify({ event: 'agent_graph_transition', from: 'tool_executor', to: destination,
      requestId: state.requestId, planningIteration: state.planningAttempts, executionAttempts: state.executionAttempts, llmCalls: state.llmCalls }));
    return destination;
  };
  const answerProvider = createAnswerProvider({ privacy, model: deps.models?.answer, onUsage: deps.onUsage,
    resolveDocumentClassifications: deps.resolveDocumentClassifications, onDiagnostic: reportDiagnostic });
  const answer = async (state: typeof GraphState.State) => {
    let result: Awaited<ReturnType<typeof answerProvider>>;
    try {
      result = await answerProvider(state);
    } catch (error) {
      const code = error && typeof error === 'object' && 'code' in error &&
        typeof error.code === 'string' && /^[A-Z][A-Z0-9_]{2,80}$/.test(error.code)
        ? error.code
        : undefined;
      reportDiagnostic({ event: 'agent_answer_failure', requestId: state.requestId,
        failureType: error instanceof Error ? error.name : 'unknown', ...(code ? { errorCode: code } : {}) });
      throw error;
    }
    const diagnostic = { event: 'agent_graph_complete', requestId: state.requestId, route: state.route,
      terminationReason: ('terminationReason' in result ? result.terminationReason : undefined) ?? state.terminationReason ?? 'completed', planningIterations: state.planningAttempts,
      toolExecutions: state.executionAttempts, llmCalls: 'llmCalls' in result ? result.llmCalls : state.llmCalls, outcome: result.outcome,
      privacy: (() => { const metrics = privacy.snapshotMetrics(); return { maskedValues: metrics.maskedValueCount,
        redactedValues: metrics.redactedValueCount, restoredValues: metrics.restoredValueCount,
        unresolvedReferences: metrics.unresolvedReferenceCount, unresolvedRequestReferences: metrics.unresolvedRequestReferenceCount,
        restorationMs: Math.round(metrics.restorationMs) }; })(), durationMs: Math.round(performance.now() - state.startedAt) };
    console.info(JSON.stringify(diagnostic));
    reportDiagnostic(diagnostic);
    return result;
  };

  const graph = new StateGraph(GraphState)
    .addNode('agent', planner)
    .addNode('tool_executor', toolExecutor)
    .addNode('answer_provider', answer)
    .addEdge(START, 'agent')
    .addConditionalEdges('agent', afterAgent, {
      tool_executor: 'tool_executor',
      answer_provider: 'answer_provider',
    })
    .addConditionalEdges('tool_executor', afterToolExecution, {
      tool_executor: 'tool_executor',
      agent: 'agent',
      answer_provider: 'answer_provider',
    })
    .addEdge('answer_provider', END)
    .compile();

  return {
    graph,
    async invoke(input: {
      message: string;
      history: GraphTurn[];
      signal: AbortSignal;
      memories?: Array<{ category: string; content: string }>;
      previousSelection?: StructuredSelection;
      previousContext?: {
        summary?: string;
        entities?: string[];
        sources?: Array<{ documentId?: string; filename: string; sourceRef: string }>;
      };
      pendingToolCall?: PendingToolCall | null;
      toolEvidence?: CachedToolEvidence[];
    }): Promise<GraphResult> {
      const requestId = randomUUID();
      const llmBudget = { used: 0 };
      privacy.setRequestId(requestId);
      try {
        // Protect identities before even the first router invocation. The bounded
        // directory is local, authorized by the existing tenant/JWT gate, and
        // discarded with the request's privacy state.
        const directory = activeCapabilities.sqlAnalytics && deps.atomicSqlAnalytics?.isReady &&
          deps.atomicSqlAnalytics.canUsePersonnelIdentity?.(deps.principal)
          ? await deps.atomicSqlAnalytics.readPersonnelDirectory(deps.principal) : [];
        privacy.registerPersonnelNames(directory.map(person => person.name));
        privacy.setDestination(deps.runtime.router);
        const safeToolEvidence = rehydratePersonnelEvidence(input.toolEvidence ?? [], deps.principal, privacy, directory);
        if (input.signal.aborted) throw new Error('SQL_QUERY_CANCELLED');
        let entityIssue: PlannerState['entityIssue'];
        const message = directory.length ? privacy.protectIdentityText(input.message).replace(/⟦VALUE:STRING:[^⟧]+⟧/g, token => {
          const mention = privacy.getPersonnelReference(token);
          if (!mention || input.message.includes(token)) {
            entityIssue = 'invalid';
            return '[REDACTED]';
          }
          const normalized = fold(mention.name);
          const matches = directory.filter(person => fold(person.name) === normalized);
          if (matches.length !== 1) {
            entityIssue = matches.length ? 'ambiguous' : 'missing';
            return token;
          }
          const person = matches[0]!;
          return privacy.protectIdentity(person.name, person.id);
        }) : input.message;
        const state = await graph.invoke({
          message, entityIssue, boundSubjects: [],
          history: input.history,
          memories: input.memories ?? [],
          previousSelection: input.previousSelection,
          previousContext: input.previousContext,
          principal: deps.principal,
          signal: input.signal,
          requestId,
          runtime: deps.runtime,
          backendTools: deps.backendTools,
          progress: deps.progress,
          route: 'conversation',
          contextRelevant: false,
          catalog: [],
          plan: undefined,
          pendingToolCall: input.pendingToolCall ?? null,
          recoveryContext: undefined,
          toolEvidence: safeToolEvidence,
          toolResults: [],
          toolsCalled: [],
          sourceLimitations: [],
          persistenceSources: [],
          answer: '',
          sources: [],
          evidenceReferences: [],
          citationValidation: 'valid',
          verificationStatus: 'not_required',
          outcome: 'success',
          llmCalls: 0,
          pendingSelections: [],
          attemptedToolCalls: [],
          executionAttempts: 0,
          planningAttempts: 0,
          lastToolFailure: undefined,
          terminationReason: undefined,
          consumeLlmCall: () => {
            if (llmBudget.used >= MAX_REQUEST_LLM_CALLS) throw new Error('LLM_CALL_BUDGET_EXHAUSTED');
            llmBudget.used++;
          },
          startedAt: performance.now(),
        });
        return {
          answer: state.answer,
          sources: state.sources,
          persistenceSources: state.persistenceSources,
          evidenceReferences: state.evidenceReferences,
          toolsCalled: state.toolsCalled,
          citationValidation: state.citationValidation,
          verificationStatus: state.verificationStatus,
          outcome: state.outcome,
          pendingToolCall: state.pendingToolCall,
          toolEvidence: state.toolEvidence,
          executionStatus: 'completed',
          requestId,
          terminationReason: state.terminationReason ?? 'completed',
          llmCalls: llmBudget.used,
          contextRelevant: state.contextRelevant,
        };
      } finally {
        await Promise.resolve(deps.onPrivacyMetrics?.(privacy.snapshotMetrics())).catch(() => undefined);
        privacy.reset();
      }
    },
  };
}
