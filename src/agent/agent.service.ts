import { PersonnelTurns, personnelMessageMarker, isPersonnelMessage, pendingPersonnelMessage } from './semantic/personnel-fm.js';
import { BackendTools } from './tools/backend-tools.js';
import { structuredSelectionSchema, type StructuredSelection } from './conversation/structured-selection.js';
import { BadRequestException, Inject, Injectable, NotFoundException, OnModuleDestroy, Optional } from '@nestjs/common';
import { PrismaService } from '../prisma/prisma.service.js';
import { TypegraphService } from '../typegraph/typegraph.service.js';
import { config } from '../config.js';
import { readRuntimeSettings } from '../llm-admin/runtime-settings.js';
import { StructuredDataService } from '../documents/structured-data.service.js';
import type { AuthPrincipal } from '../auth/auth.types.js';
import { readTenantTrace } from './graph/trace-diagnostics.js';
import { persistPlannerDiagnostic } from './graph/trace-diagnostics.js';
import { AgentRequestFailure, safeAgentFailure } from './graph/provider-errors.js';
import { ActiveAgentRunRegistry, AgentRunCancelledError } from './active-run-registry.js';
import { ConversationContextService } from './conversation/conversation-context.service.js';
import { conversationEntitiesSchema, conversationEvidenceReferencesSchema } from './conversation/conversation-context.js';
import { UserMemoryService } from './conversation/user-memory.service.js';
import { modelForRole, resolveRuntimeModels, type RuntimeModelInput } from '../llm-admin/runtime-model.js';
import { persistUsage } from '../llm-admin/usage-recorder.js';
import { createLangGraphOrchestrator } from './graph/langgraph-orchestrator.js';
import type { PendingToolCall } from './graph/langgraph-orchestrator.js';
import type { CachedToolEvidence } from './tools/tool-registry.js';
import { AgentAnswerVote, type Prisma } from '@prisma/client';
import { personnelIdPattern } from './semantic/local-personnel-identity.js';
import { loadPrivacyPolicyConfig } from '../privacy/privacy-policies.js';
import { AtomicSqlAnalyticsService } from './semantic/atomic-sql-analytics.service.js';
import { LLM_ROLE } from '../llm-admin/llm-admin.constants.js';

export interface VerifiedSource {
  citationId: string;
  documentId: string;
  documentVersionId?: string;
  chunkId?: string;
  pageNumber?: number;
  location?: string;
  headingPath?: string[];
  sheetName?: string;
  rowStart?: number;
  rowEnd?: number;
  rowNumbers?: number[];
  cellRange?: string;
  cellRefs?: string[];
  matchedCell?: string;
  contentHash?: string;
  paragraphStart?: number;
  paragraphEnd?: number;
  filename: string;
  sourceRef: string;
  chunkIndex: number;
}

export interface AgentStreamResult {
  answer: string;
  sources: VerifiedSource[];
  evidenceReferences: Array<{
    claimIndex: number;
    evidenceIds: string[];
    citationIds: string[];
    sources: VerifiedSource[];
  }>;
  toolsCalled: string[];
  conversationId: string;
  timing: Record<string, number | null>;
  citationValidation: 'valid' | 'no-evidence' | 'fallback';
  verificationStatus?: 'unverified' | 'not_required';
  outcome?: 'success' | 'empty' | 'clarification' | 'failure';
  executionStatus?: 'completed' | 'failed';
}

type EventWriter = (event: string, data: Record<string, unknown>) => Promise<void>;
type AgentMessage = { role: 'user'; content: string } | { role: 'assistant'; content: string };

@Injectable()
export class AgentService implements OnModuleDestroy {
  private readonly typegraph: TypegraphService;
  private readonly structuredData: StructuredDataService;
  private readonly conversationContext: ConversationContextService;
  private readonly userMemory: UserMemoryService;
  private readonly activeRuns = new ActiveAgentRunRegistry();
  constructor(
    @Inject(TypegraphService) typegraph: TypegraphService,
    @Inject(PrismaService) private readonly prisma: PrismaService,
    @Inject(StructuredDataService) structuredData: StructuredDataService,
    @Optional() @Inject(BackendTools) private readonly backendTools?: BackendTools,
    @Optional() @Inject(ConversationContextService) conversationContext?: ConversationContextService,
    @Optional() @Inject(UserMemoryService) userMemory?: UserMemoryService,
    @Optional() @Inject(AtomicSqlAnalyticsService) private readonly atomicSqlAnalytics?: AtomicSqlAnalyticsService,
  ) {
    this.typegraph = typegraph;
    this.structuredData = structuredData;
    this.conversationContext = conversationContext ?? new ConversationContextService(prisma);
    this.userMemory = userMemory ?? new UserMemoryService(prisma);
  }

  async onModuleDestroy() {
    await this.activeRuns.shutdown();
  }

  readTrace(traceId: string, tenantId: string) {
    return readTenantTrace(traceId, tenantId, this.prisma);
  }
  async createConversation(principal: AuthPrincipal) {
    const conversation = await this.prisma.conversation.create({
      data: { tenantId: principal.tenantId, ownerId: principal.userId },
      select: { id: true, createdAt: true },
    });
    return conversation;
  }

  async listConversations(principal: AuthPrincipal, limit = 50, cursor?: string) {
    const pageSize = Math.max(1, Math.min(100, Math.trunc(limit)));
    if (
      cursor &&
      !(await this.prisma.conversation.findFirst({
        where: { id: cursor, tenantId: principal.tenantId, ownerId: principal.userId, deletedAt: null },
        select: { id: true },
      }))
    )
      throw new NotFoundException('CONVERSATION_CURSOR_NOT_FOUND');
    const rows = await this.prisma.conversation.findMany({
      where: { tenantId: principal.tenantId, ownerId: principal.userId, deletedAt: null },
      orderBy: [{ updatedAt: 'desc' }, { id: 'desc' }],
      take: pageSize + 1,
      ...(cursor ? { cursor: { id: cursor }, skip: 1 } : {}),
      select: { id: true, title: true, createdAt: true, updatedAt: true },
    });
    const hasMore = rows.length > pageSize;
    const conversations = rows.slice(0, pageSize);
    const nextCursor = hasMore ? conversations.at(-1)?.id : null;
    const ids = conversations.map((item) => item.id);
    await this.reconcileStaleTurns(ids);
    const messages = ids.length
      ? await this.prisma.message.findMany({
          where: { conversationId: { in: ids } },
          orderBy: [{ createdAt: 'desc' }, { role: 'asc' }],
          distinct: ['conversationId'],
          select: {
            id: true,
            conversationId: true,
            role: true,
            content: true,
            status: true,
            stage: true,
            createdAt: true,
          },
        })
      : [];
    const latest = new Map(messages.map((item) => [item.conversationId, item]));
    return {
      hasMore,
      nextCursor,
      meta: {
        limit: pageSize,
        count: conversations.length,
        hasMore,
        nextCursor,
        direction: 'older' as const,
      },
      conversations: conversations.map((conversation) => ({
        ...conversation,
        lastMessage: latest.get(conversation.id) ?? null,
      })),
    };
  }

  async getConversation(
    conversationId: string,
    principal: AuthPrincipal,
    page: { limit?: number; cursor?: string } = {},
  ) {
    const conversation = await this.prisma.conversation.findFirst({
      where: {
        id: conversationId,
        tenantId: principal.tenantId,
        ownerId: principal.userId,
        deletedAt: null,
      },
      select: {
        id: true,
        title: true,
        createdAt: true,
        updatedAt: true,
      },
    });
    if (!conversation) throw new NotFoundException('CONVERSATION_NOT_FOUND');
    await this.reconcileStaleTurns([conversationId]);
    const limit = Math.min(200, Math.max(1, Math.trunc(page.limit ?? 100)));
    // UI pagination is independent of the model context budget. Validate cursor
    // ownership before using Prisma's unique cursor.
    if (
      page.cursor &&
      !(await this.prisma.message.findFirst({
        where: { id: page.cursor, conversationId },
        select: { id: true },
      }))
    )
      throw new NotFoundException('MESSAGE_CURSOR_NOT_FOUND');
    const rows = await this.prisma.message.findMany({
      where: { conversationId },
      orderBy: [{ createdAt: 'desc' }, { role: 'asc' }, { id: 'desc' }],
      take: limit + 1,
      ...(page.cursor ? { cursor: { id: page.cursor }, skip: 1 } : {}),
    });
    const hasMore = rows.length > limit;
    const messages = rows.slice(0, limit);
    const nextCursor = hasMore ? messages.at(-1)?.id : null;
    const feedbackRows = messages.some((item) => item.role === 'assistant')
      ? await this.prisma.agentAnswerFeedback.findMany({
          where: {
            tenantId: principal.tenantId,
            userId: principal.userId,
            conversationId,
            messageId: { in: messages.filter((item) => item.role === 'assistant').map((item) => item.id) },
          },
          orderBy: [{ createdAt: 'desc' }, { id: 'desc' }],
          distinct: ['messageId'],
          select: { messageId: true, vote: true },
        })
      : [];
    const answerFeedback: Record<string, 'like' | 'dislike'> = {};
    for (const feedback of feedbackRows) {
      if (feedback.vote !== AgentAnswerVote.CLEAR)
        answerFeedback[feedback.messageId] = feedback.vote === AgentAnswerVote.LIKE ? 'like' : 'dislike';
    }
    return {
      ...conversation,
      answerFeedback,
      hasMore,
      nextCursor,
      meta: { limit, count: messages.length, hasMore, nextCursor, direction: 'older' as const },
      messages: messages
        .map(({ structuredSelection: _selection, ...item }) => item)
        .reverse()
        .sort(
          (a, b) =>
            a.createdAt.getTime() - b.createdAt.getTime() ||
            (a.role === 'user' ? -1 : b.role === 'user' ? 1 : 0),
        ),
    };
  }

  async renameConversation(conversationId: string, title: string, principal: AuthPrincipal) {
    const result = await this.prisma.conversation.updateMany({
      where: { id: conversationId, tenantId: principal.tenantId, ownerId: principal.userId, deletedAt: null },
      data: { title, updatedAt: new Date() },
    });
    if (!result.count) throw new NotFoundException('CONVERSATION_NOT_FOUND');
    return { id: conversationId, title };
  }

  async deleteConversation(conversationId: string, principal: AuthPrincipal) {
    const deletedAt = new Date();
    const result = await this.prisma.conversation.updateMany({
      where: { id: conversationId, tenantId: principal.tenantId, ownerId: principal.userId, deletedAt: null },
      data: { deletedAt, updatedAt: deletedAt },
    });
    if (!result.count) throw new NotFoundException('CONVERSATION_NOT_FOUND');
    return { id: conversationId, deletedAt };
  }

  async recordAnswerFeedback(messageId: string, vote: AgentAnswerVote, principal: AuthPrincipal) {
    const answer = await this.prisma.message.findFirst({
      where: {
        id: messageId,
        role: 'assistant',
        conversation: { tenantId: principal.tenantId, ownerId: principal.userId, deletedAt: null },
      },
      select: { id: true, conversationId: true, content: true, status: true, createdAt: true, structuredSelection: true },
    });
    if (!answer || answer.status !== 'completed') throw new NotFoundException('ANSWER_NOT_FOUND');

    const [question, executionLog, usage] = await Promise.all([
      this.prisma.message.findFirst({
        where: { conversationId: answer.conversationId, role: 'user', createdAt: { lte: answer.createdAt } },
        orderBy: { createdAt: 'desc' },
        select: { content: true },
      }),
      this.prisma.agentExecutionLog.findFirst({
        where: { messageId: answer.id, tenantId: principal.tenantId, userId: principal.userId },
        select: { question: true, diagnostics: true, timing: true, outcome: true, executionStatus: true },
      }),
      this.prisma.llmUsage.findMany({
        where: {
          tenantId: principal.tenantId,
          userId: principal.userId,
          conversationId: answer.conversationId,
          logicalRequestId: answer.id,
        },
        orderBy: { createdAt: 'asc' },
        take: 100,
        select: { role: true, provider: true, modelId: true, inputTokens: true, outputTokens: true, totalTokens: true, status: true, latencyMs: true },
      }),
    ]);
    const questionText = executionLog?.question ?? question?.content;
    if (questionText === undefined) throw new BadRequestException('ANSWER_QUESTION_NOT_FOUND');

    const feedback = await this.prisma.agentAnswerFeedback.create({
      data: {
        tenantId: principal.tenantId,
        userId: principal.userId,
        conversationId: answer.conversationId,
        messageId: answer.id,
        vote,
        question: isPersonnelMessage(answer.structuredSelection) ? '[Personel FM]' : questionText,
        answer: isPersonnelMessage(answer.structuredSelection) ? '[Yerel personel yanıtı]' : answer.content,
        executionLog: JSON.parse(JSON.stringify(executionLog ?? { diagnostics: [], timing: null, outcome: null, executionStatus: null })) as Prisma.InputJsonValue,
        usage: JSON.parse(JSON.stringify(usage)) as Prisma.InputJsonValue,
      },
      select: { id: true, vote: true, createdAt: true },
    });
    return feedback;
  }

  async listMemories(principal: AuthPrincipal) {
    return this.userMemory.list(principal);
  }

  async createMemory(input: { category?: unknown; content?: unknown }, principal: AuthPrincipal) {
    return this.userMemory.create(input, principal);
  }

  async updateMemory(id: string, input: { category?: unknown; content?: unknown }, principal: AuthPrincipal) {
    return this.userMemory.update(id, input, principal);
  }

  async deleteMemory(id: string, principal: AuthPrincipal) {
    return this.userMemory.delete(id, principal);
  }

  async ask(message: string, conversationId: string | undefined, principal: AuthPrincipal) {
    const runtime = await resolveRuntimeModels(this.prisma);
    return this.askLangGraph(message, conversationId, principal, runtime);
  }

  async test(message: string, capabilities: { sqlAnalytics: boolean; rag: boolean; mcp: boolean; customTools: boolean }, principal: AuthPrincipal, onDiagnostic?: (event: Record<string, unknown>) => void) {
    const runtime = await resolveRuntimeModels(this.prisma);
    return this.askLangGraph(message, undefined, principal, runtime, capabilities, onDiagnostic);
  }

  protected async createGraph(
    principal: AuthPrincipal,
    runtime: RuntimeModelInput,
    progress?: (event: string, data: Record<string, unknown>) => Promise<void> | void,
    requestContext?: { conversationId: string; logicalRequestId: string },
    capabilities?: { sqlAnalytics: boolean; rag: boolean; mcp: boolean; customTools: boolean },
    onDiagnostic?: (event: Record<string, unknown>) => void,
  ) {
    const privacyPolicyConfig = await loadPrivacyPolicyConfig(this.prisma, principal.tenantId);
    return createLangGraphOrchestrator({
      typegraph: this.typegraph,
      structuredData: this.structuredData,
      principal,
      privacyPolicyConfig,
      resolveDocumentClassifications: async (ids, tenantId) => {
        const documents = await this.prisma.appDocument.findMany({ where: { id: { in: ids }, tenantId }, select: { id: true, privacyClassification: true } });
        return new Map(documents.map((document) => [document.id, document.privacyClassification]));
      },
      onPrivacyMetrics: (metrics) => this.prisma.auditLog.create({
        data: { tenantId: principal.tenantId, userId: principal.userId, action: 'AI_PRIVACY_DECISION', details: metrics as Prisma.InputJsonValue },
      }).then(() => undefined),
      backendTools: this.backendTools,
      atomicSqlAnalytics: config.semanticDatabaseUrl ? this.atomicSqlAnalytics : undefined,
      capabilities,
      onDiagnostic,
      onToolAudit: (action, details) => this.prisma.auditLog.create({
        data: { tenantId: principal.tenantId, userId: principal.userId, action, details: details as Prisma.InputJsonValue },
      }).then(() => undefined),
      executionContext: requestContext,
      runtime: {
        router: modelForRole(runtime, 'ROUTER'),
        planner: modelForRole(runtime, 'PLANNER'),
        answer: modelForRole(runtime, 'ANSWER'),
      },
      progress,
      onPlannerDiagnostic: (diagnostic) => persistPlannerDiagnostic(this.prisma, diagnostic),
      onUsage: (record) =>
        persistUsage(
          this.prisma,
          {
            tenantId: principal.tenantId,
            userId: principal.userId,
            conversationId: requestContext?.conversationId,
            logicalRequestId: requestContext?.logicalRequestId ?? record.requestId,
            runtime: modelForRole(runtime, record.role),
          },
          {
            usage: record.usage,
            status: record.status,
            latencyMs: record.latencyMs,
            source: 'langchain-openai',
            error: record.error,
            errorCategory: record.error ? safeAgentFailure(record.error)?.code : undefined,
            finishReason: record.finishReason,
          },
        ),
    });
  }
  async stream(
    message: string,
    conversationId: string | undefined,
    abortSignal: AbortSignal,
    write: EventWriter,
    principal: AuthPrincipal,
  ): Promise<AgentStreamResult> {
    const startedAt = performance.now();
    const runtime = await resolveRuntimeModels(this.prisma);
    const run = this.activeRuns.create(principal);
    const overallDeadlineMs = Math.min(
      600_000,
      runtime.router.requestTimeoutMs! + runtime.planner.requestTimeoutMs! + runtime.answer.maxStreamDurationMs!,
    );
    const runSignal = AbortSignal.any([
      abortSignal,
      run.controller.signal,
      AbortSignal.timeout(overallDeadlineMs),
    ]);
    const runWriter: EventWriter = (event, data) =>
      write(event, event === 'status' ? { ...data, runId: run.runId } : data);
    try {
      const result = await this.streamLangGraph(
        message,
        conversationId,
        runSignal,
        runWriter,
        principal,
        run.runId,
        runtime,
      );
      this.activeRuns.finish(run.runId, 'completed');
      return result;
    } catch (error) {
      if (run.cancelRequested) {
        this.activeRuns.finish(run.runId, 'cancelled');
        throw new AgentRunCancelledError(
          run.runId,
          Math.max(0, Date.now() - (run.cancelRequestedAtMs ?? Date.now())),
        );
      }
      if (runSignal.aborted && !safeAgentFailure(runSignal.reason)) {
        this.activeRuns.finish(run.runId, 'cancelled');
        throw runSignal.reason ?? new Error('CLIENT_DISCONNECTED');
      }
      this.activeRuns.finish(run.runId, 'failed');
      const failure = safeAgentFailure(error);
      console.error(JSON.stringify({
        event: 'agent_stream_service_failure',
        requestId: failure?.requestId ?? run.runId,
        runId: run.runId,
        failureCode: failure?.code ?? (error instanceof Error ? error.name : 'UNKNOWN_ERROR'),
        classified: Boolean(failure),
        durationMs: Math.max(0, Math.round(performance.now() - startedAt)),
      }));
      if (failure && !failure.requestId)
        throw new AgentRequestFailure(failure.code, {
          requestId: run.runId,
          retryable: failure.retryable,
          retryAfterMs: failure.retryAfterMs,
          telemetry: ['INVALID_MODEL_OUTPUT', 'OUTPUT_TRUNCATED', 'TOOL_EXECUTION_FAILED', 'PRIVACY_BLOCKED', 'MASKING_FAILED', 'INVALID_PRIVACY_REFERENCE', 'EVIDENCE_VALIDATION_FAILED'].includes(
            failure.code,
          )
            ? undefined
            : { providerErrors: 1, totalMs: Math.round(performance.now() - startedAt) },
        });
      throw error;
    }
  }

  private readonly personnelTurns = new PersonnelTurns();

  private personnelKey(principal: AuthPrincipal, conversationId?: string) {
    return JSON.stringify([principal.tenantId, principal.userId, conversationId]);
  }

  private async resolvePersonnelTurn(principal: AuthPrincipal, conversationId: string | undefined, message: string) {
    // The generic path enforces the shared privacy pipeline and persists entity
    // evidence. Never dispatch a legacy name-bearing shortcut when it is enabled.
    if (process.env.ICN_SEMANTIC_PLAN_ENABLED === 'true') return undefined;
    const key = this.personnelKey(principal, conversationId);
    if (conversationId) {
      const latest = await this.prisma.message.findFirst({
        where: { conversationId, conversation: { tenantId: principal.tenantId, ownerId: principal.userId, deletedAt: null } },
        orderBy: [{ createdAt: 'desc' }, { role: 'asc' }, { id: 'desc' }],
        select: { role: true, status: true, structuredSelection: true },
      });
      this.personnelTurns.remember(key, latest?.role === 'assistant' && latest.status === 'completed'
        ? pendingPersonnelMessage(latest.structuredSelection) : undefined);
    }
    const intent = this.personnelTurns.take(key, message);
    if (!intent) return undefined;
    const policy = await loadPrivacyPolicyConfig(this.prisma, principal.tenantId);
    return policy.rules.some(rule => rule.enabled) || policy.sensitiveTerms.length ||
        policy.maskingEnabled === false || policy.unmaskingEnabled === false ? undefined : intent;
  }

  private async localPersonnel(
    intent: NonNullable<ReturnType<PersonnelTurns['take']>>,
    turn: { conversationId: string; assistantMessageId: string },
    principal: AuthPrincipal, enabled: boolean, startedAt: number,
    finalize?: () => void,
  ) {
    const { tenantId, userId } = principal;
    const requestId = turn.assistantMessageId;
    const audit = (action: string) => this.prisma.auditLog.create({
      data: { tenantId, userId, action, details: { requestId, operation:'personnel_fm' } },
    });
    const run = async () => {
      if (!enabled || !userId || !tenantId || principal.authMethod !== 'jwt' ||
          tenantId !== process.env.ICN_PERSONNEL_FM_TENANT_ID ||
          !config.semanticDatabaseUrl || !this.atomicSqlAnalytics?.isReady)
        return { answer:'Kişisel fazla mesai sorgusu bu çalışma alanında etkin değil.', outcome:'empty' as const, next:undefined };
      await audit('AI_SQL_ANALYTICS_STARTED');
      try {
        const result = await this.atomicSqlAnalytics.personnelOvertime(intent);
        await audit('AI_SQL_ANALYTICS_COMPLETED');
        return result;
      } catch {
        await audit('AI_SQL_ANALYTICS_FAILED');
        return { answer:'Personel sorgusu tamamlanamadı. Okuma yetkilerini kontrol edin.', outcome:'failure' as const, next:undefined };
      }
    };
    const { answer, outcome, next } = await run();
    finalize?.();
    const executionStatus = outcome === 'failure' ? 'failed' as const : 'completed' as const;
    const timing = { llmCalls:0, totalMs:Math.round(performance.now()-startedAt), orchestration:0 };
    await this.saveAssistant(turn.conversationId, requestId, answer, undefined,
      principal, [], false, executionStatus, [], null, [], personnelMessageMarker(next));
    await this.persistExecutionLog(requestId, turn.conversationId, '[Personel FM]', principal,
      { diagnostics:[{event:'local_personnel_fm', outcome}], timing, outcome, executionStatus });
    this.personnelTurns.remember(this.personnelKey(principal,turn.conversationId), next);
    return { answer, outcome, executionStatus, requestId, timing, conversationId:turn.conversationId,
      sources:[], evidenceReferences:[], toolsCalled:['personnel_fm'],
      citationValidation:'no-evidence' as const, verificationStatus:'not_required' as const };
  }

  private async askLangGraph(
    message: string,
    conversationId: string | undefined,
    principal: AuthPrincipal,
    runtime: RuntimeModelInput,
    capabilities?: { sqlAnalytics: boolean; rag: boolean; mcp: boolean; customTools: boolean },
    onDiagnostic?: (event: Record<string, unknown>) => void,
  ) {
    const startedAt = performance.now();
    const diagnostics: Record<string, unknown>[] = [];
    let omittedDiagnostics = 0;
    const captureDiagnostic = (event: Record<string, unknown>) => {
      if (diagnostics.length < 100) diagnostics.push(event);
      else omittedDiagnostics++;
      onDiagnostic?.(event);
    };
    const local = await this.resolvePersonnelTurn(principal, conversationId, message);
    const turn = await this.beginTurn(message, conversationId, principal, Boolean(local));
    let graph;
    try {
      if (local) return await this.localPersonnel(local, turn, principal, capabilities?.sqlAnalytics ?? true, startedAt);
      graph = await this.createGraph(principal, runtime, undefined, {
      conversationId: turn.conversationId,
      logicalRequestId: turn.assistantMessageId,
      }, capabilities, captureDiagnostic);
      const final = await graph.invoke({
        message,
        history: turn.prompt.slice(0, -1),
        memories: turn.userMemories,
        previousSelection: turn.previousSelection,
        pendingToolCall: turn.pendingToolCall,
        toolEvidence: turn.toolEvidence,
        previousContext: {
          summary: turn.conversationSummary ?? '',
          entities: turn.contextEntities ?? [],
          sources: (turn.evidenceRefs ?? []).map(({ documentId, filename, sourceRef }) => ({ documentId, filename, sourceRef })),
        },
        signal: AbortSignal.timeout(modelForRole(runtime, LLM_ROLE.ANSWER).requestTimeoutMs ?? 180000),
      });
      await this.saveAssistant(
        turn.conversationId,
        turn.assistantMessageId,
        final.answer,
        undefined,
        principal,
        final.persistenceSources,
        final.contextRelevant,
        final.outcome === 'failure' ? 'failed' : 'completed',
        final.evidenceReferences,
        final.outcome === 'failure' ? undefined : final.pendingToolCall ?? null,
        final.outcome === 'failure' ? undefined : final.toolEvidence ?? [],
      );
      await this.persistExecutionLog(turn.assistantMessageId, turn.conversationId, message, principal, {
        diagnostics: omittedDiagnostics
          ? [...diagnostics.slice(0, 99), { event: 'diagnostics_truncated', omittedEvents: omittedDiagnostics }]
          : diagnostics,
        timing: { totalMs: Math.round(performance.now() - startedAt), llmCalls: final.llmCalls },
        outcome: final.outcome,
        executionStatus: final.executionStatus,
      });
      return {
        answer: final.answer,
        sources: final.sources,
        evidenceReferences: final.evidenceReferences,
        toolsCalled: final.toolsCalled,
        citationValidation: final.citationValidation,
        verificationStatus: final.verificationStatus,
        executionStatus: final.executionStatus,
        outcome: final.outcome,
        conversationId: turn.conversationId,
        requestId: final.requestId,
        timing: {
          llmCalls: final.llmCalls,
          totalMs: Math.round(performance.now() - startedAt),
          orchestration: 1,
        },
      };
    } catch (error) {
      await this.finishAssistantTurn(turn.conversationId, turn.assistantMessageId, 'failed').catch(
        () => undefined,
      );
      const failure = safeAgentFailure(error);
      if (failure)
        throw new AgentRequestFailure(failure.code, {
          requestId: turn.assistantMessageId,
          retryable: failure.retryable,
          retryAfterMs: failure.retryAfterMs,
          telemetry: failure.telemetry,
        });
      throw error;
    }
  }

  private async streamLangGraph(
    message: string,
    conversationId: string | undefined,
    abortSignal: AbortSignal,
    write: EventWriter,
    principal: AuthPrincipal,
    runId: string,
    runtime: RuntimeModelInput,
  ): Promise<AgentStreamResult> {
    const startedAt = performance.now();
    const diagnostics: Record<string, unknown>[] = [];
    let omittedDiagnostics = 0;
    const captureDiagnostic = (event: Record<string, unknown>) => {
      if (diagnostics.length < 100) diagnostics.push(event);
      else omittedDiagnostics++;
    };
    const local = await this.resolvePersonnelTurn(principal, conversationId, message);
    const turn = await this.beginTurn(message, conversationId, principal, Boolean(local));
    this.activeRuns.bindConversation(runId, turn.conversationId);
    await write('status', {
      status: 'started',
      orchestration: 'langgraph',
      conversationId: turn.conversationId,
      turnId: turn.assistantMessageId,
    });
    let timeToFirstTextMs: number | null = null;
    let currentStage = 'graph_creation';
    try {
      if (local) {
        const result = await this.localPersonnel(local, turn, principal, true, startedAt,
          () => this.activeRuns.beginFinalization(runId, abortSignal));
        await write('sources', { sources:[] });
        await write('text-delta', { text:result.answer, verification:result.verificationStatus });
        await write('stage', { stage:result.executionStatus, status:result.executionStatus });
        await write('done', { ...result, finishObserved:true, telemetry:result.timing });
        return result;
      }
      const graph = await this.createGraph(
        principal,
        runtime,
        async (event, data) => {
          if (event === 'stage' && typeof data.stage === 'string') {
            currentStage = data.stage;
            await this.updateAssistantStage(turn.conversationId, turn.assistantMessageId, data.stage);
          }
          await write(event, data);
        },
        { conversationId: turn.conversationId, logicalRequestId: turn.assistantMessageId },
        undefined,
        captureDiagnostic,
      );
      const final = await graph.invoke({
        message,
        history: turn.prompt.slice(0, -1),
        memories: turn.userMemories,
        previousSelection: turn.previousSelection,
        pendingToolCall: turn.pendingToolCall,
        toolEvidence: turn.toolEvidence,
        previousContext: {
          summary: turn.conversationSummary ?? '',
          entities: turn.contextEntities ?? [],
          sources: (turn.evidenceRefs ?? []).map(({ documentId, filename, sourceRef }) => ({ documentId, filename, sourceRef })),
        },
        signal: abortSignal,
      });
      this.activeRuns.beginFinalization(runId, abortSignal);
      await this.saveAssistant(
        turn.conversationId,
        turn.assistantMessageId,
        final.answer,
        undefined,
        principal,
        final.persistenceSources,
        final.contextRelevant,
        final.outcome === 'failure' ? 'failed' : 'completed',
        final.evidenceReferences,
        final.outcome === 'failure' ? undefined : final.pendingToolCall ?? null,
        final.outcome === 'failure' ? undefined : final.toolEvidence ?? [],
      );
      await this.persistExecutionLog(turn.assistantMessageId, turn.conversationId, message, principal, {
        diagnostics: omittedDiagnostics
          ? [...diagnostics.slice(0, 99), { event: 'diagnostics_truncated', omittedEvents: omittedDiagnostics }]
          : diagnostics,
        timing: { totalMs: Math.round(performance.now() - startedAt), llmCalls: final.llmCalls },
        outcome: final.outcome,
        executionStatus: final.executionStatus,
      });
      await write('sources', { sources: final.sources });
      timeToFirstTextMs = Math.round(performance.now() - startedAt);
      await write('text-delta', { text: final.answer, verification: final.verificationStatus });
      const timing = {
        timeToFirstStatusMs: Math.round(performance.now() - startedAt),
        timeToFirstTextMs,
        totalMs: Math.round(performance.now() - startedAt),
        llmCalls: final.llmCalls,
        orchestration: 1,
      };
      const result = {
        answer: final.answer,
        sources: final.sources,
        evidenceReferences: final.evidenceReferences,
        toolsCalled: final.toolsCalled,
        citationValidation: final.citationValidation,
        verificationStatus: final.verificationStatus,
        executionStatus: final.executionStatus,
        outcome: final.outcome,
        conversationId: turn.conversationId,
        timing,
      };
      await write('stage', {
        stage: final.outcome === 'failure' ? 'failed' : 'completed',
        status: final.outcome === 'failure' ? 'failed' : 'completed',
        message: final.outcome === 'failure' ? 'Answer generation failed' : 'Answer is ready',
      });
      await write('done', { ...result, requestId: final.requestId, finishObserved: true, telemetry: timing });
      return result;
    } catch (error) {
      const failure = safeAgentFailure(error);
      console.error(JSON.stringify({
        event: 'agent_stream_graph_failure',
        diagnosticCode: error instanceof Error &&
          [
            'INTENT_DISPOSITION_REQUIRED',
            'RESOLVED_REQUEST_REQUIRED',
            'INTENT_CLARIFICATION_LIMIT',
            'INTENT_CLARIFICATION_FIELDS_REQUIRED',
          ].includes(error.message)
            ? error.message
            : 'UNCLASSIFIED',
        requestId: failure?.requestId ?? turn.assistantMessageId,
        runId,
        stage: currentStage,
        executionPath: 'shared_langgraph_invoke',
        failureCode: failure?.code ?? (error instanceof Error ? error.name : 'UNKNOWN_ERROR'),
        classified: Boolean(failure),
        durationMs: Math.max(0, Math.round(performance.now() - startedAt)),
      }));
      await this.finishAssistantTurn(
        turn.conversationId,
        turn.assistantMessageId,
        abortSignal.aborted ? 'interrupted' : 'failed',
      ).catch(() => undefined);
      if (failure)
        throw new AgentRequestFailure(failure.code, {
          requestId: turn.assistantMessageId,
          retryable: failure.retryable,
          retryAfterMs: failure.retryAfterMs,
          telemetry: failure.telemetry,
        });
      throw error;
    }
  }

  async cancelRun(runId: string, principal: AuthPrincipal) {
    const requestStartedAt = Date.now();
    const run = this.activeRuns.getOwned(runId, principal);
    if (!run || !run.conversationId) throw new NotFoundException('AGENT_RUN_NOT_FOUND');
    // Recheck private conversation ownership in persistent state. The API guard
    // has already revalidated the JWT, workspace membership, and user status.
    const conversation = await this.prisma.conversation.findFirst({
      where: { id: run.conversationId, tenantId: principal.tenantId, ownerId: principal.userId },
      select: { id: true },
    });
    if (!conversation) throw new NotFoundException('AGENT_RUN_NOT_FOUND');
    const result = await this.activeRuns.cancel(run);
    return { ...result, ackLatencyMs: Math.max(result.ackLatencyMs, Date.now() - requestStartedAt) };
  }

  private async beginTurn(
    message: string,
    conversationId: string | undefined,
    principal: AuthPrincipal,
    localPersonnel = false,
  ): Promise<{
    conversationId: string;
    assistantMessageId: string;
    prompt: AgentMessage[];
    previousSelection?: StructuredSelection;
    userMemories: Array<{ category: 'preference' | 'fact' | 'project' | 'decision'; content: string }>;
    evidenceRefs: Array<{
      documentId: string;
      filename: string;
      sourceRef: string;
      documentVersionId?: string;
    }>;
    contextEntities: string[];
    conversationSummary: string;
    pendingToolCall: PendingToolCall | null;
    toolEvidence: CachedToolEvidence[];
  }> {
    const runtimeSettings = await readRuntimeSettings(this.prisma);
    const conversation = conversationId
      ? await this.prisma.conversation.findFirst({
          where: {
            id: conversationId,
            tenantId: principal.tenantId,
            ownerId: principal.userId,
            deletedAt: null,
          },
          select: { id: true },
        })
      : await this.prisma.conversation.create({
          data: { tenantId: principal.tenantId, ownerId: principal.userId },
          select: { id: true },
        });
    if (!conversation) throw new NotFoundException('CONVERSATION_NOT_FOUND');

    const [context, userMemories] = await Promise.all([
      this.conversationContext.load(conversation.id, principal),
      this.userMemory.forPrompt(principal),
    ]);

    const history = await this.prisma.message.findMany({
      where: {
        conversationId: conversation.id,
        OR: [{ role: 'user' }, { role: 'assistant', status: 'completed' }],
      },
      // PostgreSQL now() is shared by the two inserts in a turn's transaction.
      // Reverse chronological order must put assistant before user on that tie,
      // so reversing the bounded page restores the actual dialogue order.
      orderBy: [{ createdAt: 'desc' }, { role: 'asc' }, { id: 'desc' }],
      take: Number(runtimeSettings.AGENT_HISTORY_MESSAGES),
      select: { role: true, content: true, structuredSelection: true },
    });
    const [, assistantMessage] = await this.prisma.$transaction([
      this.prisma.message.create({
        data: { conversationId: conversation.id, role: 'user', content: message, ...(localPersonnel ? { structuredSelection: personnelMessageMarker() as Prisma.InputJsonValue } : {}) },
      }),
      this.prisma.message.create({
        data: {
          conversationId: conversation.id,
          role: 'assistant',
          content: '',
          status: 'processing',
          stage: 'thinking',
          ...(localPersonnel ? { structuredSelection: personnelMessageMarker() as Prisma.InputJsonValue } : {}),
        },
      }),
      this.prisma.conversation.update({ where: { id: conversation.id }, data: { updatedAt: new Date() } }),
    ]);
    const prompt = history
      .filter((item) => !isPersonnelMessage(item.structuredSelection) && (item.role !== 'assistant' || item.content.trim()))
      .reverse()
      .map((item) => ({
        role: item.role === 'assistant' ? ('assistant' as const) : ('user' as const),
        content: item.content.slice(0, Number(runtimeSettings.AGENT_HISTORY_MESSAGE_CHARS)),
      }));
    prompt.push({ role: 'user', content: message });
    const storedSelection = context
      ? context.activeSelection
      : history.find((item) => item.role === 'assistant' && item.structuredSelection && !isPersonnelMessage(item.structuredSelection))?.structuredSelection;
    const previous = structuredSelectionSchema.safeParse(storedSelection);
    const contextEntities = conversationEntitiesSchema.safeParse(context?.entities);
    const evidenceRefs = conversationEvidenceReferencesSchema.safeParse(context?.evidenceRefs);
    const savedEvidenceRefs = evidenceRefs.success ? evidenceRefs.data : [];
    return {
      conversationId: conversation.id,
      assistantMessageId: assistantMessage.id,
      prompt,
      previousSelection: previous.success ? previous.data : undefined,
      userMemories,
      evidenceRefs: savedEvidenceRefs,
      contextEntities: contextEntities.success ? contextEntities.data : [],
      conversationSummary: typeof context?.summary === 'string' ? context.summary.slice(0, 2000) : '',
      pendingToolCall: this.parsePendingToolCall(context?.pendingToolCall),
      toolEvidence: this.parseToolEvidence(context?.toolEvidence),
    };
  }

  private parsePendingToolCall(value: unknown): PendingToolCall | null {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
    const pending = value as Record<string, unknown>;
    if (
      typeof pending.toolId !== 'string' ||
      !/^[a-z][a-z0-9_-]{0,63}$/.test(pending.toolId) ||
      !pending.args ||
      typeof pending.args !== 'object' ||
      Array.isArray(pending.args) ||
      !Array.isArray(pending.missingFields) ||
      !pending.missingFields.every((field) => typeof field === 'string') ||
      typeof pending.intent !== 'string' ||
      !Number.isInteger(pending.attempts) ||
      (pending.attempts as number) < 1 ||
      (pending.attempts as number) > 2
    )
      return null;
    return {
      ...(pending.kind === 'intent' ? { kind: 'intent' as const } : {}),
      toolId: pending.toolId,
      args: pending.args as Record<string, unknown>,
      missingFields: pending.missingFields as string[],
      intent: pending.intent.slice(0, 6000),
      attempts: pending.attempts as number,
    };
  }

  private parseToolEvidence(value: unknown): CachedToolEvidence[] {
    if (!Array.isArray(value)) return [];
    const now = Date.now();
    return value.flatMap((item): CachedToolEvidence[] => {
      if (!item || typeof item !== 'object' || Array.isArray(item)) return [];
      const evidence = item as Record<string, unknown>;
      const capturedAt = typeof evidence.capturedAt === 'string' ? Date.parse(evidence.capturedAt) : NaN;
      const semanticTool = Boolean(config.semanticDatabaseUrl) && evidence.toolId === 'sql_analytics';
      if (
        typeof evidence.toolId !== 'string' ||
        (!/^custom_[a-z0-9_-]{1,64}$/.test(evidence.toolId) && !semanticTool) ||
        (semanticTool && evidence.classification !== 'AGGREGATE') ||
        !Number.isInteger(evidence.version) ||
        (evidence.version as number) < 1 ||
        !Number.isFinite(capturedAt) ||
        capturedAt > now + 60_000 ||
        now - capturedAt > 30 * 60_000 ||
        evidence.input === undefined ||
        evidence.data === undefined
      )
        return [];
      try {
        const cacheLimit = semanticTool ? 160_000 : 6000;
        const size = JSON.stringify({ input: evidence.input, inputSchema: evidence.inputSchema, data: evidence.data, outputSchema: evidence.outputSchema }).length;
        if (size > cacheLimit) {
          console.info(JSON.stringify({ event: 'agent_evidence_cache_rejected', reason: 'size_limit', toolId: evidence.toolId, size, cacheLimit }));
          return [];
        }
      } catch {
        return [];
      }
      const scope = evidence.scope as CachedToolEvidence['scope'];
      const execution = evidence.execution as CachedToolEvidence['execution'];
      const validScope = scope && typeof scope.tenantId === 'string' && scope.tenantId.length > 0 &&
        typeof scope.userId === 'string' && scope.userId.length > 0;
      const metadata = execution?.evidence;
      const validExecution = execution?.status === 'completed' && metadata?.execution === 'completed' &&
        metadata.authorization === 'authorized' &&
        ['complete', 'not_assessed'].includes(metadata.completeness) &&
        typeof metadata.intentSatisfied === 'boolean' &&
        ['verified', 'unverified', 'not_applicable'].includes(metadata.answerVerified) &&
        typeof metadata.reason === 'string';
      // Never promote legacy or malformed SQL cache entries to authorized evidence.
      if (semanticTool && (!validScope || !validExecution)) return [];
      const refs = evidence.localPersonnelReferences;
      if (refs !== undefined && (!semanticTool || !validScope || !validExecution || !Array.isArray(refs) ||
          refs.length > 100 || refs.some(ref => !ref || typeof ref.reference !== 'string' ||
            !/^⟦VALUE:STRING:[0-9a-f-]{36}⟧$/i.test(ref.reference) ||
            typeof ref.id !== 'string' || !personnelIdPattern.test(ref.id)) ||
          new Set(refs.map(ref => ref.reference)).size !== refs.length)) return [];
      const prior = evidence.requestedScope as CachedToolEvidence['requestedScope'];
      const stringArray = (v: unknown): v is string[] => Array.isArray(v) && v.length <= 24 &&
        v.every(item => typeof item === 'string' && item.length <= 100);
      const requestedScope = prior && ['new', 'inherit', 'change'].includes(prior.relation) &&
        Array.isArray(prior.constraints) && prior.constraints.length <= 24 &&
        prior.constraints.every(c => c && typeof c.dimension === 'string' && c.dimension.length <= 100 &&
          typeof c.value === 'string' && c.value.length <= 500) &&
        stringArray(prior.removedDimensions) && (prior.changedDimensions === undefined || stringArray(prior.changedDimensions))
        ? { relation: prior.relation, constraints: prior.constraints.map(c => ({ dimension: c.dimension, value: c.value })),
          removedDimensions: prior.removedDimensions, ...(prior.changedDimensions ? { changedDimensions: prior.changedDimensions } : {}) } : undefined;
      return [{
        ...(refs?.length ? { localPersonnelReferences: refs.map(ref => ({ reference: ref.reference, id: ref.id })) } : {}),
        ...(requestedScope ? { requestedScope } : {}),
        ...(validScope && scope ? { scope: { tenantId: scope.tenantId, userId: scope.userId } } : {}),
        ...(validScope && validExecution ? { execution } : {}),
        toolId: evidence.toolId,
        version: evidence.version as number,
        input: evidence.input,
        ...(evidence.inputSchema !== undefined ? { inputSchema: evidence.inputSchema } : {}),
        data: evidence.data,
        ...(evidence.outputSchema !== undefined ? { outputSchema: evidence.outputSchema } : {}),
        ...(typeof evidence.classification === 'string' ? { classification: evidence.classification } : {}),
        ...(typeof evidence.invocationId === 'string' ? { invocationId: evidence.invocationId } : {}),
        capturedAt: new Date(capturedAt).toISOString(),
      }];
    }).slice(-4);
  }

  private async persistToolEvidence(
    conversationId: string,
    principal: AuthPrincipal,
    toolEvidence: CachedToolEvidence[],
    transaction: Prisma.TransactionClient,
  ) {
    try {
      await this.conversationContext.setToolEvidence(conversationId, principal, this.parseToolEvidence(toolEvidence), transaction);
    } catch (error) {
      if (
        error instanceof Error &&
        ['LLM_CREDENTIALS_ENCRYPTION_KEY_REQUIRED', 'LLM_CREDENTIALS_ENCRYPTION_KEY_INVALID'].includes(error.message)
      ) {
        console.warn(JSON.stringify({ event: 'conversation_tool_evidence_not_persisted', errorCode: error.message }));
        return;
      }
      throw error;
    }
  }

  private async persistExecutionLog(
    messageId: string,
    conversationId: string,
    question: string,
    principal: AuthPrincipal,
    result: { diagnostics: Record<string, unknown>[]; timing: Record<string, number>; outcome: string; executionStatus: string },
  ) {
    try {
      const diagnostics = JSON.parse(JSON.stringify(result.diagnostics)) as Prisma.InputJsonValue;
      const timing = JSON.parse(JSON.stringify(result.timing)) as Prisma.InputJsonValue;
      await this.prisma.agentExecutionLog.upsert({
        where: { messageId },
        create: {
          messageId,
          tenantId: principal.tenantId,
          userId: principal.userId,
          conversationId,
          question,
          diagnostics,
          timing,
          outcome: result.outcome,
          executionStatus: result.executionStatus,
        },
        update: { question, diagnostics, timing, outcome: result.outcome, executionStatus: result.executionStatus },
      });
    } catch {
      console.warn(JSON.stringify({ event: 'agent_execution_log_persistence_failed', messageId }));
    }
  }

  private async saveAssistant(
    conversationId: string,
    assistantMessageId: string,
    content: string,
    selection?: StructuredSelection,
    principal?: AuthPrincipal,
    sources: VerifiedSource[] = [],
    preserveConversationContext = false,
    status: 'completed' | 'failed' = 'completed',
    evidenceReferences: AgentStreamResult['evidenceReferences'] = [],
    pendingToolCall?: PendingToolCall | null,
    toolEvidence?: CachedToolEvidence[],
    localMarker?: ReturnType<typeof personnelMessageMarker>,
  ) {
    const contextModel = (this.prisma as unknown as { conversationContext?: { upsert?: unknown } })
      .conversationContext;
    if (principal && contextModel?.upsert) {
      await this.prisma.$transaction(async (transaction) => {
        await transaction.message.updateMany({
          where: { id: assistantMessageId, conversationId, role: 'assistant' },
          data: {
            content,
            status,
            stage: status === 'failed' ? 'failed' : null,
            evidenceReferences: (status === 'completed' ? evidenceReferences : []) as unknown as Prisma.InputJsonValue,
            ...(localMarker ? { structuredSelection: localMarker as Prisma.InputJsonValue } : selection ? { structuredSelection: selection } : {}),
          },
        });
        await transaction.conversation.update({
          where: { id: conversationId },
          data: { updatedAt: new Date() },
        });
        if (status === 'completed')
          await this.conversationContext.saveTurn(
            transaction,
            conversationId,
            principal,
            localMarker ? '[Yerel personel yanıtı]' : content,
            sources,
            selection,
            preserveConversationContext,
          );
        if (status === 'completed' && pendingToolCall !== undefined)
          await this.conversationContext.setPendingToolCall(
            conversationId, principal,
            pendingToolCall as unknown as Prisma.InputJsonValue | null,
            transaction,
          );
        if (status === 'completed' && toolEvidence !== undefined)
          await this.persistToolEvidence(conversationId, principal, toolEvidence, transaction);
      });
      return;
    }
    await this.prisma.$transaction([
      this.prisma.message.updateMany({
        where: { id: assistantMessageId, conversationId, role: 'assistant' },
        data: {
          content,
          status,
          stage: status === 'failed' ? 'failed' : null,
          evidenceReferences: (status === 'completed' ? evidenceReferences : []) as unknown as Prisma.InputJsonValue,
          ...(localMarker ? { structuredSelection: localMarker as Prisma.InputJsonValue } : selection ? { structuredSelection: selection } : {}),
        },
      }),
      this.prisma.conversation.update({ where: { id: conversationId }, data: { updatedAt: new Date() } }),
    ]);
  }

  private async updateAssistantStage(conversationId: string, assistantMessageId: string, stage: string) {
    await this.prisma.$transaction([
      this.prisma.message.updateMany({
        where: { id: assistantMessageId, conversationId, role: 'assistant', status: 'processing' },
        data: { stage },
      }),
      this.prisma.conversation.update({ where: { id: conversationId }, data: { updatedAt: new Date() } }),
    ]);
  }

  private async finishAssistantTurn(
    conversationId: string,
    assistantMessageId: string,
    status: 'interrupted' | 'failed',
  ) {
    await this.prisma.$transaction([
      this.prisma.message.updateMany({
        where: { id: assistantMessageId, conversationId, role: 'assistant', status: 'processing' },
        data: { status, stage: status },
      }),
      this.prisma.conversation.update({ where: { id: conversationId }, data: { updatedAt: new Date() } }),
    ]);
  }

  private async reconcileStaleTurns(conversationIds: string[]) {
    if (!conversationIds.length) return;
    const runtime = await readRuntimeSettings(this.prisma);
    const staleBefore = new Date(Date.now() - Number(runtime.AGENT_REQUEST_TIMEOUT_MS) - 10_000);
    await this.prisma.message.updateMany({
      where: {
        conversationId: { in: conversationIds },
        role: 'assistant',
        status: 'processing',
        createdAt: { lt: staleBefore },
      },
      data: { status: 'interrupted', stage: 'interrupted' },
    });
  }
}
