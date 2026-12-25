import { renderMultiEvidence } from '../semantic/multi-evidence-renderer.js';
import { renderLocalTable } from '../semantic/local-table-gate.js';
import {
  renderCompleteRows,
  renderCappedComparison,
  renderVerifiedScalar,
  renderLocalScalar,
  presentationFor,
} from '../semantic/result-renderer.js';
import { missingRowBindings } from '../semantic/answer-completeness.js';
import { evaluateLocalMeasure } from '../semantic/local-measure-gate.js';
import { HumanMessage, SystemMessage } from '@langchain/core/messages';
import { z } from 'zod';
import type { RuntimeModelSnapshot } from '../../llm-admin/runtime-model.js';
import type { AuthPrincipal } from '../../auth/auth.types.js';
import type { GraphSource, GraphUsage, GraphProgress } from './graph-model-types.js';
import type { AgentPlan } from './planner-node.js';
import type { ToolCatalogEntry, ToolEvidenceResult } from '../tools/tool-registry.js';
import type { PrivacyGateway } from '../../privacy/privacy-gateway.js';
import { createLangGraphModel } from './model-factory.js';
import { ANSWER_SYSTEM_PROMPT } from './agent-prompts.js';
import { normalizeUsage } from './graph-usage.js';
import { structuredOutputMethod } from '../../llm-admin/model-capabilities.js';
import { boundedConversationContext } from './retrieval-policy.js';
import { invokeStructuredOutput } from './structured-output.js';

type Turn = { role: 'user' | 'assistant'; content: string };
type Reference = { evidenceId: string; source: GraphSource };

function toolResultsPrompt(
  results: ToolEvidenceResult[],
  privacy: PrivacyGateway,
  principal: AuthPrincipal,
  classifications: Map<string, string>,
) {
  const references: Reference[] = [];
  let evidenceIndex = 0;
  let citationIndex = 0;
  const sources = new Map<string, GraphSource>();
  const promptResults = results
    .map((entry, resultIndex) => {
      if (entry.kind === 'documents' && !(entry.result as any)?.hits?.length) return undefined;
      if (
        !entry.scope ||
        entry.scope.tenantId !== principal.tenantId ||
        entry.scope.userId !== principal.userId
      )
        throw new Error('TOOL_RESULT_SCOPE_MISMATCH');
      if (
        entry.execution &&
        (entry.execution.status !== 'completed' || entry.execution.evidence.authorization !== 'authorized')
      )
        return undefined;
      const result: any = entry.result;
      const data =
        entry.kind === 'documents' && Array.isArray(result?.hits)
          ? {
              ...result,
              hits: result.hits.map((hit: any) => {
                const id = `E${++evidenceIndex}`;
                const citation = hit?.citation;
                if (
                  citation &&
                  typeof citation.documentId === 'string' &&
                  typeof citation.filename === 'string' &&
                  Number.isInteger(citation.chunkIndex) &&
                  typeof hit.sourceRef === 'string'
                ) {
                  const key = `${citation.documentId}:${citation.documentVersionId ?? ''}:${citation.chunkId ?? citation.chunkIndex}:${hit.sourceRef}`;
                  let source = sources.get(key);
                  if (!source) {
                    source = {
                      ...citation,
                      citationId: `C${++citationIndex}`,
                      filename: citation.filename,
                      sourceRef: hit.sourceRef,
                      chunkIndex: citation.chunkIndex,
                    } as GraphSource;
                    sources.set(key, source);
                  }
                  references.push({ evidenceId: id, source });
                }
                const classification = classifications.get(String(citation?.documentId)) ?? 'UNKNOWN';
                return {
                  evidenceId: id,
                  sourceRef: privacy.mask(String(hit.sourceRef ?? ''), {
                    source: 'document',
                    documentClassification: classification,
                  }),
                  citation: {
                    ...citation,
                    filename: privacy.mask(String(citation?.filename ?? ''), {
                      source: 'document',
                      documentClassification: classification,
                    }),
                  },
                  content: privacy.mask(String(hit.content ?? '').slice(0, 4000), {
                    source: 'document',
                    documentClassification: classification,
                    unstructured: true,
                  }),
                };
              }),
            }
          : result;
      const evidenceId = `T${resultIndex + 1}`;
      const recordSources = (((result as any)?.records ?? []) as any[]).flatMap((record, index) =>
        record?.source ? [{ source: record.source, evidenceId: `${evidenceId}:S${index + 1}` }] : [],
      );
      const referenceSources = [
        ...((result as any)?.sources ?? []).map((source: any) => ({ source, evidenceId })),
        ...recordSources,
        ...((result as any)?.record?.source ? [{ source: (result as any).record.source, evidenceId }] : []),
        ...((result as any)?.group?.sources ?? []).map((source: any) => ({ source, evidenceId })),
      ];
      references.push(
        ...referenceSources.flatMap(({ source, evidenceId: sourceEvidenceId }: any) => {
          if (
            !source ||
            typeof source.documentId !== 'string' ||
            typeof source.filename !== 'string' ||
            typeof source.sourceRef !== 'string' ||
            !Number.isInteger(source.chunkIndex)
          )
            return [];
          const key = `${source.documentId}:${source.documentVersionId ?? ''}:${source.chunkId ?? source.chunkIndex}:${source.sourceRef}`;
          let resolved = sources.get(key);
          if (!resolved) {
            resolved = { ...source, citationId: `C${++citationIndex}` } as GraphSource;
            sources.set(key, resolved);
          }
          return [{ evidenceId: sourceEvidenceId, source: resolved }];
        }),
      );
      const protectedResult =
        entry.kind === 'documents'
          ? undefined
          : entry.kind === 'structured' && Array.isArray((data as any)?.records)
            ? JSON.stringify({
                ...(data as any),
                records: (data as any).records.map((record: any) => {
                  const classification = classifications.get(
                    String(record.documentId ?? record.source?.documentId),
                  );
                  return JSON.parse(
                    privacy.protectEvidence(record, undefined, {
                      source: 'document',
                      documentClassification: classification,
                    }),
                  );
                }),
              })
            : privacy.protectEvidence(data, entry.outputSchema, {
                source: 'registered-tool',
                classification: entry.classification,
              });
      let safeResult: any = data;
      if (typeof protectedResult === 'string') {
        try {
          safeResult = JSON.parse(protectedResult);
        } catch {
          safeResult = protectedResult;
        }
      }
      const identifiedResult =
        entry.kind === 'structured' && Array.isArray((safeResult as any)?.records)
          ? {
              ...(safeResult as any),
              records: (safeResult as any).records.map((record: any, index: number) => ({
                ...record,
                evidenceId: `${evidenceId}:S${index + 1}`,
              })),
            }
          : safeResult;
      return {
        evidenceId,
        toolId: entry.name,
        kind: entry.kind ?? 'tool',
        status: entry.execution?.status ?? 'completed',
        classification: entry.classification,
        result: typeof identifiedResult === 'string' ? identifiedResult.slice(0, 12000) : identifiedResult,
        capturedAt: entry.capturedAt,
      };
    })
    .filter(Boolean);
  return { promptResults, references, sources: [...sources.values()] };
}

export function createAnswerProvider(deps: {
  privacy: Pick<
    PrivacyGateway,
    | 'protectEvidence'
    | 'restoreForAnswer'
    | 'authorizeLocalDerivation'
    | 'protectDerivedMeasure'
    | 'mask'
    | 'setDestination'
    | 'allowValues'
    | 'invoke'
    | 'setExecutionStage'
  >;
  model?: import('./graph-model-types.js').AnswerModel;
  onUsage?: (record: GraphUsage) => Promise<void> | void;
  onDiagnostic?: (event: Record<string, unknown>) => void;
  resolveDocumentClassifications?: (ids: string[], tenantId: string) => Promise<Map<string, string>>;
}) {
  const reportDiagnostic = (event: Record<string, unknown>) => {
    console.info(JSON.stringify(event));
    try {
      deps.onDiagnostic?.(event);
    } catch {
      /* Diagnostics must not alter execution. */
    }
  };
  return async (state: {
    route: 'conversation' | 'workspace';
    plan?: AgentPlan;
    message: string;
    history: Turn[];
    memories: Array<{ category: string; content: string }>;
    catalog: ToolCatalogEntry[];
    toolResults: ToolEvidenceResult[];
    principal: AuthPrincipal;
    signal: AbortSignal;
    requestId: string;
    runtime: { answer: RuntimeModelSnapshot };
    sourceLimitations: string[];
    pendingToolCall: { missingFields: string[] } | null;
    progress?: GraphProgress;
    consumeLlmCall?: () => void;
    llmCalls: number;
    startedAt: number;
  }) => {
    deps.privacy.setExecutionStage('answer_provider');
    deps.privacy.setDestination(state.runtime.answer);
    const plan: AgentPlan = state.plan ?? {
      route: state.route,
      contextRelevant: false,
      operation: 'respond',
    };
    const startProgress = () =>
      state.progress?.('stage', {
        stage: 'answer_provider',
        status: 'in_progress',
        message: 'Preparing response',
      });
    await startProgress();
    const clarification = plan.operation === 'clarify';
    if (clarification && plan.reply?.trim()) {
      const answer = deps.privacy.restoreForAnswer(plan.reply.trim());
      if (
        answer.trim() &&
        !/⟪ICN_(?:MASKED_VALUE|TRUSTED_METADATA)_|⟦VALUE:|\[FR_|ICNCELL_|\[REDACTED/.test(answer)
      ) {
        await state.progress?.('clarification_required', {
          question: answer,
          missingFields: state.pendingToolCall?.missingFields ?? plan.missingFields ?? [],
        });
        await state.progress?.('stage', {
          stage: 'answer_provider',
          status: 'completed',
          message: 'Response ready',
        });
        return {
          answer,
          evidenceReferences: [],
          sources: [],
          persistenceSources: [],
          citationValidation: 'no-evidence' as const,
          verificationStatus: 'not_required' as const,
          outcome: 'clarification' as const,
          llmCalls: state.llmCalls,
        };
      }
    }

    const documentIds = [
      ...new Set(
        state.toolResults
          .flatMap((item) =>
            item.kind === 'documents'
              ? ((item.result as any)?.hits ?? []).map((hit: any) => hit?.citation?.documentId)
              : item.kind === 'structured'
                ? ((item.result as any)?.records ?? []).map(
                    (record: any) => record?.documentId ?? record?.source?.documentId,
                  )
                : [],
          )
          .filter((id: unknown): id is string => typeof id === 'string'),
      ),
    ];
    const classifications =
      deps.resolveDocumentClassifications && documentIds.length
        ? await deps.resolveDocumentClassifications(documentIds, state.principal.tenantId)
        : new Map<string, string>();
    const prepared = toolResultsPrompt(
      state.toolResults,
      deps.privacy as PrivacyGateway,
      state.principal,
      classifications,
    );
    const entry = state.toolResults[0];
    const record = entry?.result as { recordOutputs?: unknown; columns?: { name: string }[]; rowCount?: number } | undefined;
    if (state.route === 'workspace' && plan.operation === 'registered_tool' && state.toolResults.length === 1 &&
        entry?.name === 'sql_analytics' && record?.recordOutputs &&
        entry.execution?.evidence.reason === 'possible_row_truncation') {
      const answer = renderCappedComparison({
        raw: record, protectedResult: prepared.promptResults[0]?.result,
        fields: record.columns?.map(column => column.name) ?? [],
        authorized: entry.execution.status === 'completed' && entry.execution.evidence.authorization === 'authorized' &&
          entry.scope?.tenantId === state.principal.tenantId && entry.scope?.userId === state.principal.userId,
        presentation: presentationFor(state.message), restore: value => deps.privacy.restoreForAnswer(value),
      });
      reportDiagnostic({ event: 'agent_renderer', requestId: state.requestId, mode: 'deterministic_table',
        reason: answer ? 'possible_row_truncation' : 'protected_row_contract_failed', rows: answer ? record.rowCount : 0 });
      reportDiagnostic({ event: 'agent_answer_completeness', requestId: state.requestId, requested: true,
        verifiable: false, mode: 'deterministic_table' });
      await state.progress?.('stage', { stage: 'answer_provider', status: 'completed', message: 'Response ready' });
      return { answer: answer ?? '', evidenceReferences: [], sources: [], persistenceSources: prepared.sources,
        citationValidation: 'no-evidence' as const, verificationStatus: 'unverified' as const,
        outcome: answer ? 'success' as const : 'empty' as const, terminationReason: 'evidence_incomplete', llmCalls: state.llmCalls };
    }
    // Compute only on authorized complete evidence, never on restored references.
    // The planner establishes grain; the local gate enforces the field contract.
    if (plan.localMeasure && 'fields' in plan.localMeasure) {
      const answer = renderLocalTable(
        state,
        { ...plan, localMeasure: plan.localMeasure },
        prepared.promptResults,
        deps.privacy,
        presentationFor(state.message),
      );
      reportDiagnostic({
        event: 'agent_renderer',
        requestId: state.requestId,
        mode: answer === undefined ? 'local_table_unavailable' : 'deterministic_local_table',
      });
      await state.progress?.('stage', {
        stage: 'answer_provider',
        status: 'completed',
        message: 'Response ready',
      });
      return {
        answer:
          answer ??
          'The requested table could not be completed under the current evidence and privacy constraints.',
        evidenceReferences: [],
        sources: [],
        persistenceSources: prepared.sources,
        citationValidation: 'no-evidence' as const,
        verificationStatus: 'unverified' as const,
        outcome: answer === undefined ? ('empty' as const) : ('success' as const),
        llmCalls: state.llmCalls,
      };
    }
    const local = evaluateLocalMeasure(
      state,
      {
        ...plan,
        localMeasure: plan.localMeasure && !('fields' in plan.localMeasure) ? plan.localMeasure : undefined,
      },
      prepared.promptResults.length,
      deps.privacy,
    );
    reportDiagnostic({
      event: 'agent_local_measure_gate',
      requestId: state.requestId,
      status: local.status,
      ...(local.status === 'skipped' ? { reason: local.reason } : {}),
    });
    // A selected local computation must not silently fall through to model arithmetic.
    if (plan.localMeasure && state.route === 'workspace' && plan.operation === 'respond') {
      const restored = local.status === 'ok' ? deps.privacy.restoreForAnswer(local.value) : undefined;
      const rendered = renderLocalScalar(
        plan.localMeasure.kind,
        restored,
        presentationFor(state.message, 'field' in plan.localMeasure ? plan.localMeasure.field : undefined),
      );
      const valid = rendered !== undefined;
      const answer =
        rendered ??
        'The requested calculation could not be completed under the current evidence and privacy constraints.';
      reportDiagnostic({
        event: 'agent_renderer',
        requestId: state.requestId,
        mode: valid ? 'deterministic_scalar' : 'local_measure_unavailable',
        reason:
          local.status === 'skipped'
            ? local.reason
            : valid
              ? 'authorized_local_measure'
              : 'restoration_unavailable',
      });
      await state.progress?.('stage', {
        stage: 'answer_provider',
        status: 'completed',
        message: 'Response ready',
      });
      return {
        answer,
        evidenceReferences: [],
        sources: [],
        persistenceSources: prepared.sources,
        citationValidation: 'no-evidence' as const,
        verificationStatus: 'unverified' as const,
        outcome: valid ? ('success' as const) : ('empty' as const),
        ...(!valid ? { terminationReason: 'local_measure_unavailable' } : {}),
        llmCalls: state.llmCalls,
      };
    }
    const executionIncomplete = state.toolResults.some(
      (item) =>
        item.execution &&
        (item.execution.status !== 'completed' ||
          item.execution.evidence.authorization !== 'authorized' ||
          item.execution.evidence.completeness === 'incomplete'),
    );
    const incomplete =
      executionIncomplete ||
      plan.evidenceAssessment?.status === 'partial' ||
      plan.evidenceAssessment?.status === 'insufficient';
    // Prefer the already computed aggregate over model transcription.
    if (
      state.route === 'workspace' &&
      plan.operation === 'respond' &&
      !incomplete &&
      plan.evidenceAssessment?.status === 'sufficient' &&
      plan.evidenceAssessment.evidenceIds.length === 1 &&
      plan.evidenceAssessment.evidenceIds[0] === 'T1' &&
      state.toolResults.length === 1 &&
      prepared.promptResults.length === 1
    ) {
      const entry = state.toolResults[0];
      const item = prepared.promptResults[0];
      const answer = item ? renderVerifiedScalar({
        raw: entry.result,
        protectedResult: item.result,
        fields: [],
        presentation: presentationFor(state.message),
        restore: (value) => deps.privacy.restoreForAnswer(value),
        authorized:
          entry.name === 'sql_analytics' &&
          item.toolId === 'sql_analytics' &&
          entry.scope?.tenantId === state.principal.tenantId &&
          entry.scope?.userId === state.principal.userId &&
          entry.execution?.status === 'completed' &&
          entry.execution.evidence.authorization === 'authorized' &&
          entry.execution.evidence.completeness === 'complete',
      }) : null;
      if (answer !== undefined) {
        reportDiagnostic({
          event: 'agent_renderer',
          requestId: state.requestId,
          mode: 'deterministic_scalar',
          reason: 'verified_sql_cell',
        });
        await state.progress?.('stage', {
          stage: 'answer_provider',
          status: 'completed',
          message: 'Response ready',
        });
        return {
          answer,
          evidenceReferences: [],
          sources: [],
          persistenceSources: prepared.sources,
          citationValidation: 'no-evidence' as const,
          verificationStatus: 'unverified' as const,
          outcome: 'success' as const,
          llmCalls: state.llmCalls,
        };
      }
    }
    // Exhaustive SQL lists do not need a model to copy every cell. Keep the
    // original privacy-protected result and restore only selected fields locally.
    if (
      state.route === 'workspace' &&
      plan.operation === 'respond' &&
      plan.allRows &&
      plan.evidenceAssessment?.status === 'sufficient' &&
      state.toolResults.length > 1 &&
      !incomplete
    ) {
      const merged = renderMultiEvidence({
        entries: state.toolResults,
        protectedResults: prepared.promptResults,
        evidenceIds: plan.evidenceAssessment.evidenceIds,
        fields: plan.allRows.fields,
        presentation: presentationFor(state.message),
        principal: state.principal,
        restore: (value) => deps.privacy.restoreForAnswer(value),
      });
      reportDiagnostic({
        event: 'agent_renderer',
        requestId: state.requestId,
        mode: merged ? 'deterministic_multi_table' : 'multi_table_unavailable',
        rows: merged?.rows ?? 0,
      });
      await state.progress?.('stage', {
        stage: 'answer_provider',
        status: 'completed',
        message: 'Response ready',
      });
      return {
        answer:
          merged?.answer ??
          'The requested complete tables could not be verified under the current evidence constraints.',
        evidenceReferences: [],
        sources: [],
        persistenceSources: prepared.sources,
        citationValidation: 'no-evidence' as const,
        verificationStatus: 'unverified' as const,
        outcome: merged ? ('success' as const) : ('empty' as const),
        llmCalls: state.llmCalls,
      };
    }
    const canRenderCompleteRows =
      state.route === 'workspace' &&
      plan.operation === 'respond' &&
      plan.allRows &&
      plan.evidenceAssessment?.status === 'sufficient' &&
      plan.evidenceAssessment.evidenceIds.length === 1 &&
      state.toolResults.length === 1 &&
      prepared.promptResults.length === 1 &&
      !incomplete;
    if (canRenderCompleteRows) {
      const entry = state.toolResults[0];
      const item = prepared.promptResults[0];
      let renderRejection: string | undefined;
      const answer = renderCompleteRows({
        raw: entry.result,
        protectedResult: item?.result,
        fields: plan.allRows?.fields ?? [],
        presentation: presentationFor(state.message),
        allowIntentionalTopN: entry.execution?.evidence.reason === 'intentional_top_n',
        authorized:
          entry.name === 'sql_analytics' &&
          item?.toolId === 'sql_analytics' &&
          entry.scope?.tenantId === state.principal.tenantId &&
          entry.scope?.userId === state.principal.userId &&
          entry.execution?.status === 'completed' &&
          entry.execution.evidence.authorization === 'authorized' &&
          entry.execution.evidence.completeness === 'complete',
        restore: (value) => deps.privacy.restoreForAnswer(value),
        onReject: (reason) => {
          renderRejection = reason;
        },
      });
      if (answer !== undefined) {
        const count = (entry.result as { rowCount: number }).rowCount;
        reportDiagnostic({
          event: 'agent_renderer',
          requestId: state.requestId,
          mode: 'deterministic_table',
          reason: 'complete_authorized_rows',
          rows: count,
        });
        reportDiagnostic({
          event: 'agent_answer_completeness',
          requestId: state.requestId,
          requested: true,
          verifiable: true,
          requiredRows: count,
          missingRows: 0,
          mode: 'deterministic_table',
        });
        await state.progress?.('stage', {
          stage: 'answer_provider',
          status: 'completed',
          message: 'Response ready',
        });
        return {
          answer,
          evidenceReferences: [],
          sources: [],
          persistenceSources: prepared.sources,
          citationValidation: 'no-evidence' as const,
          verificationStatus: 'unverified' as const,
          outcome: 'success' as const,
          llmCalls: state.llmCalls,
        };
      }
      reportDiagnostic({
        event: 'agent_renderer',
        requestId: state.requestId,
        mode: 'structured_llm',
        reason: renderRejection ?? 'complete_row_rendering_unavailable',
      });
    } else {
      reportDiagnostic({
        event: 'agent_renderer',
        requestId: state.requestId,
        mode: 'structured_llm',
        reason: plan.allRows ? 'complete_row_contract_not_met' : 'model_answer_selected',
      });
    }
    // Bound the serialized evidence, not individual strings or opaque references.
    const evidenceBudget = Math.max(1, Math.floor((state.runtime.answer.maxContextChars ?? 16_000) * 0.6));
    const boundedResults: typeof prepared.promptResults = [];
    let evidenceOmitted = false;
    for (const item of prepared.promptResults) {
      if (JSON.stringify([...boundedResults, item]).length <= evidenceBudget) boundedResults.push(item);
      else {
        evidenceOmitted = true;
        // Keep a bounded prefix of already privacy-protected tabular evidence.
        // Never fall back to the raw tool payload or invent missing rows.
        const data = item?.result;
        if (data && typeof data === 'object' && Array.isArray(data.rows)) {
          const rows: unknown[] = [];
          const candidate = {
            ...item,
            result: {
              ...data,
              rows,
              contextTruncated: true,
              contextRowsIncluded: 0,
              contextRowsOmitted: data.rows.length,
            },
          };
          for (const row of data.rows) {
            rows.push(row);
            candidate.result.contextRowsIncluded = rows.length;
            candidate.result.contextRowsOmitted = data.rows.length - rows.length;
            if (JSON.stringify([...boundedResults, candidate]).length > evidenceBudget) {
              rows.pop();
              candidate.result.contextRowsIncluded = rows.length;
              candidate.result.contextRowsOmitted = data.rows.length - rows.length;
              break;
            }
          }
          if (rows.length && JSON.stringify([...boundedResults, candidate]).length <= evidenceBudget) {
            boundedResults.push(candidate);
          }
        }
      }
    }
    // Bind individual protected SQL cells to request-local addresses. The model
    // selects a field, not an interchangeable opaque numeric marker.
    const cellBindings = new Map<string, string>();
    // Diagnostics only: compare protected tokens locally, never log their values.
    const summarizeRows = (data: any) => {
      const rows: unknown[] = Array.isArray(data?.rows) ? data.rows : [];
      const columns = new Map<string, Map<string, number>>();
      let protectedCells = 0,
        redactedCells = 0,
        nullCells = 0;
      for (const row of rows) {
        if (!row || typeof row !== 'object' || Array.isArray(row)) continue;
        for (const [field, value] of Object.entries(row)) {
          if (value === null) {
            nullCells++;
            continue;
          }
          if (typeof value !== 'string' && typeof value !== 'number') continue;
          if (typeof value === 'string' && /\[REDACTED/.test(value)) {
            redactedCells++;
            continue;
          }
          if (typeof value === 'string' && /⟦VALUE:|⟪ICN_|\[FR_/.test(value)) protectedCells++;
          const counts = columns.get(field) ?? new Map<string, number>();
          const key = JSON.stringify([typeof value, value]);
          counts.set(key, (counts.get(key) ?? 0) + 1);
          columns.set(field, counts);
        }
      }
      return {
        rows: rows.length,
        protectedCells,
        redactedCells,
        nullCells,
        repeatedTokenGroups: [...columns.values()].reduce(
          (sum, counts) => sum + [...counts.values()].filter((n) => n > 1).length,
          0,
        ),
        structurePresent: Boolean(data?.resultStructure && typeof data.resultStructure === 'object'),
        contextTruncated: data?.contextTruncated === true,
      };
    };
    const boundResults = boundedResults.map((item) => {
      if (!item || item.toolId !== 'sql_analytics' || !Array.isArray(item.result?.rows)) return item;
      const rows = item.result.rows.map((row: unknown, rowIndex: number) => {
        if (!row || typeof row !== 'object' || Array.isArray(row)) return row;
        return Object.fromEntries(
          Object.entries(row).map(([field, value], columnIndex) => {
            if (
              value === null ||
              typeof value === 'object' ||
              typeof value === 'boolean' ||
              (typeof value === 'string' && /\[REDACTED/.test(value))
            )
              return [field, value];
            if (typeof value !== 'string' && typeof value !== 'number') return [field, value];
            const id = `ICNCELL_${item.evidenceId}_${rowIndex + 1}_${columnIndex + 1}_END`;
            cellBindings.set(id, String(value));
            return [field, id];
          }),
        );
      });
      return { ...item, result: { ...item.result, rows } };
    });
    const useBindings = JSON.stringify(boundResults).length <= evidenceBudget;
    if (!useBindings) cellBindings.clear();
    deps.privacy.allowValues([...cellBindings.keys()]);
    const cellPattern = /ICNCELL_[A-Za-z0-9_]+?_END/g;
    const coverageRequested = state.route === 'workspace' && !clarification && Boolean(plan.allRows);
    const coverageItem =
      boundResults.length === 1 && boundResults[0]?.toolId === 'sql_analytics' ? boundResults[0] : undefined;
    const coverageRows: string[][] =
      coverageRequested &&
      useBindings &&
      !evidenceOmitted &&
      !incomplete &&
      coverageItem &&
      !coverageItem.result?.contextTruncated &&
      Array.isArray(coverageItem.result?.rows)
        ? coverageItem.result.rows.map((row: Record<string, unknown>) =>
            (plan.allRows?.fields ?? []).map((field) =>
              typeof row?.[field] === 'string' && cellBindings.has(row[field] as string)
                ? (row[field] as string)
                : '',
            ),
          )
        : [];
    const coverageReady =
      coverageRows.length > 0 && coverageRows.every((row) => row.length > 0 && row.every(Boolean));
    const protectedResults = JSON.stringify(useBindings ? boundResults : boundedResults);
    reportDiagnostic({
      event: 'agent_answer_evidence_diagnostic',
      requestId: state.requestId,
      evidenceBudget,
      evidenceChars: protectedResults.length,
      evidenceOmitted,
      useBindings,
      bindingCount: cellBindings.size,
      input: state.toolResults
        .filter((item) => item.name === 'sql_analytics')
        .map((item) => ({
          cached: !item.execution,
          ...summarizeRows(item.result),
        })),
      protected: prepared.promptResults
        .filter((item) => item?.toolId === 'sql_analytics')
        .map((item) => summarizeRows(item?.result)),
      included: boundedResults
        .filter((item) => item?.toolId === 'sql_analytics')
        .map((item) => summarizeRows(item?.result)),
    });
    const sourceIds = [...new Set(prepared.references.map(({ evidenceId }) => evidenceId))].filter((id) =>
      boundedResults.some(
        (item: any) =>
          item?.evidenceId === id ||
          item?.result?.hits?.some((hit: any) => hit.evidenceId === id) ||
          item?.result?.records?.some((record: any) => record.evidenceId === id),
      ),
    );
    deps.privacy.allowValues([
      ...sourceIds,
      ...boundedResults.flatMap((item: any) => [item.evidenceId, item.toolId]),
    ]);
    const referencePattern =
      /⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]*⟧|\[FR_[^\]]+\]|⟪ICN_(?:MASKED_VALUE|TRUSTED_METADATA)_[^⟫]*⟫/g;
    const allowedReferences = new Set(protectedResults.match(referencePattern) ?? []);
    const history = JSON.stringify(
      boundedConversationContext(
        state.route === 'workspace' && !clarification
          ? state.history.filter((turn) => turn.role === 'user')
          : state.history,
        8,
        3000,
      ),
    );
    const capabilities = state.catalog.map(({ id, description }) => ({ id, description }));
    const prompt = clarification
      ? `Return an empty sourceIds array. Ask one concise clarification question in the latest user's language. Request only missing or invalid information. Use the conversation and current request to avoid repeating supplied values. Do not answer the underlying task or include workspace facts.\nRequest: ${state.message}\nConversation: ${history}\nPlanner clarification: ${plan.reply ?? ''}\nMissing fields: ${JSON.stringify(state.pendingToolCall?.missingFields ?? plan.missingFields ?? [])}`
      : state.route === 'conversation'
        ? `Return an empty sourceIds array. Answer naturally in the user's language. Use relevant conversation history. For ICN AI capability questions, use only the listed registered capabilities.\nRequest: ${state.message}\nConversation: ${history}\nPreferences: ${JSON.stringify(state.memories)}\nCapabilities: ${JSON.stringify(capabilities)}`
        : `Answer naturally in the latest user's language using only the authorized tool results. Choose the layout dynamically and include all requested available rows. SQL row cells use request-local ICNCELL addresses. Each address belongs to exactly one row and named field. Copy the address verbatim for that field; never use a different field address as a substitute. Use column names to select the requested measure, period and entity. Do not calculate with cell addresses or infer a unit absent from the evidence. Protected value markers are available values: copy them verbatim into the answer. An authorized backend restores them after generation. Do not describe masking or restoration, or treat protected markers as missing data. Never invent values or calculate with opaque markers. Use SQL-computed differences, percentages, counts and other derived measures directly when present, copying their protected references verbatim. Do not claim a requested calculation is unavailable merely because its already-computed result is protected. A genuine NULL or redacted result is not a numeric zero. If a derived measure is absent, report only that specific limitation while still answering supported parts. Explain genuine missing evidence or coverage limits only when relevant. Return sourceIds only for document evidence actually used; do not put internal evidence IDs in the answer. If no authorized results are available, explain that limitation. Return answerStatus answered only if the request is fulfilled, partial if only part is fulfilled, or unavailable if it cannot be answered. Never imply omitted evidence was examined.\nRequest: ${state.message}\nResolved intent (context only, not evidence): ${plan.resolvedRequest ?? state.message}\nConversation: ${history}\nTool results: ${protectedResults}\nAvailable document source IDs: ${JSON.stringify(sourceIds)}\nSource limitations: ${JSON.stringify([...state.sourceLimitations, ...(evidenceOmitted ? ['Some authorized results exceed the answer context budget; only included rows are available for analysis. Context-truncated results are not complete datasets.'] : [])])}`;
    const coveragePrompt = coverageRequested
      ? coverageReady
        ? '\nExhaustive row contract: include each of the following rows on its own Markdown table or list line, copying every listed cell address on that line. ' +
          JSON.stringify(coverageRows)
        : '\nExhaustive row coverage cannot be verified from the available bindings. Report partial or unavailable, not answered.'
      : '';
    const answerSchema = z.object({
      answer: z.string().min(1),
      sourceIds: z.array(z.string()),
      answerStatus: z.enum(['answered', 'partial', 'unavailable']).optional(),
    });
    const schema = answerSchema.superRefine((output, ctx) => {
      if (coverageRequested && output.answerStatus === 'answered') {
        const missing = coverageReady ? missingRowBindings(output.answer, coverageRows) : [];
        if (!coverageReady || missing.length)
          ctx.addIssue({
            code: 'custom',
            path: ['answer', 'rowCoverage'],
            message: coverageReady
              ? `Include every required row with its requested fields on one line. Missing row numbers: ${missing.join(', ')}`
              : 'Exhaustive row coverage unavailable; report partial or unavailable.',
          });
      }
      if (
        output.sourceIds.some((id) => !sourceIds.includes(id)) ||
        ((clarification || state.route === 'conversation') && output.sourceIds.length)
      )
        ctx.addIssue({
          code: 'custom',
          path: ['sourceIds'],
          message: 'Use only available document source IDs.',
        });
      if ((output.answer.match(cellPattern) ?? []).some((id) => !cellBindings.has(id)))
        ctx.addIssue({
          code: 'custom',
          path: ['answer', 'unknownCellBinding'],
          message: 'Use only supplied SQL cell addresses.',
        });
      if (
        state.route === 'workspace' &&
        !clarification &&
        (output.answer.match(referencePattern) ?? []).some((reference) => !allowedReferences.has(reference))
      )
        ctx.addIssue({
          code: 'custom',
          path: ['answer', 'unauthorizedProtectedReference'],
          message: 'Use only protected references from the authorized results.',
        });
    });
    const model = (deps.model ?? createLangGraphModel(state.runtime.answer)).withStructuredOutput(
      answerSchema,
      {
        ...(structuredOutputMethod(state.runtime.answer)
          ? { method: structuredOutputMethod(state.runtime.answer) }
          : {}),
        strict: false,
        includeRaw: true,
      },
    );
    const startedAt = performance.now();
    const result = await invokeStructuredOutput({
      node: 'answer',
      schemaName: 'answerSchema',
      schema,
      runtime: state.runtime.answer,
      requestId: state.requestId,
      messages: [new SystemMessage(ANSWER_SYSTEM_PROMPT), new HumanMessage(prompt + coveragePrompt)],
      beforeAttempt: state.consumeLlmCall,
      invoke: (messages) =>
        deps.privacy.invoke(model, messages, { signal: state.signal }, 'answer', state.runtime.answer),
    });
    await deps.onUsage?.({
      requestId: state.requestId,
      role: 'ANSWER',
      usage: normalizeUsage((result.raw as any)?.raw?.usage_metadata),
      latencyMs: performance.now() - startedAt,
      status: 'success',
    });
    reportDiagnostic({
      event: 'agent_answer_completeness',
      requestId: state.requestId,
      requested: coverageRequested,
      verifiable: coverageReady,
      requiredRows: coverageRows.length,
      missingRows: coverageReady ? missingRowBindings(result.parsed.answer, coverageRows).length : null,
    });
    // Resolve only addresses from the bounded, privacy-protected evidence.
    const boundAnswer = result.parsed.answer.replace(cellPattern, (id) => cellBindings.get(id) ?? id);
    const answer = deps.privacy.restoreForAnswer(boundAnswer);
    reportDiagnostic({
      event: 'agent_answer_binding_diagnostic',
      requestId: state.requestId,
      answerStatus: result.parsed.answerStatus ?? 'not_reported',
      cellReferencesUsed: (result.parsed.answer.match(cellPattern) ?? []).length,
      protectedReferencesUsed: (boundAnswer.match(referencePattern) ?? []).length,
      evidenceStatus: plan.evidenceAssessment?.status ?? 'not_assessed',
    });
    // Never publish internal protocol markers, even if the provider invents one.
    if (/⟪ICN_(?:MASKED_VALUE|TRUSTED_METADATA)_|⟦VALUE:|\[FR_|ICNCELL_/.test(answer))
      throw new Error('ANSWER_UNRESOLVED_PROTECTED_REFERENCE');
    const selectedIds = [...new Set(result.parsed.sourceIds)];
    const sources = [
      ...new Map(
        prepared.references
          .filter(({ evidenceId }) => selectedIds.includes(evidenceId))
          .map(({ source }) => [source.citationId, source]),
      ).values(),
    ];
    // Preserve the existing API/persistence contract for actual document citations only.
    const evidenceReferences = sources.length
      ? [
          {
            claimIndex: 0,
            evidenceIds: selectedIds,
            citationIds: sources.map(({ citationId }) => citationId),
            sources,
          },
        ]
      : [];
    if (clarification)
      await state.progress?.('clarification_required', {
        question: answer,
        missingFields: state.pendingToolCall?.missingFields ?? plan.missingFields ?? [],
      });
    await state.progress?.('stage', {
      stage: 'answer_provider',
      status: 'completed',
      message: 'Response ready',
    });
    if (clarification)
      return {
        answer,
        evidenceReferences: [],
        sources: [],
        persistenceSources: [],
        citationValidation: 'no-evidence' as const,
        verificationStatus: 'not_required' as const,
        outcome: 'clarification' as const,
        llmCalls: state.llmCalls + result.attempts,
      };
    return {
      answer,
      evidenceReferences,
      sources,
      persistenceSources: prepared.sources,
      citationValidation: sources.length ? ('valid' as const) : ('no-evidence' as const),
      verificationStatus:
        state.route === 'workspace' && boundedResults.length
          ? ('unverified' as const)
          : ('not_required' as const),
      outcome:
        (state.route === 'conversation' ||
          (boundedResults.length > 0 && (result.parsed.answerStatus === 'answered' ||
            (result.parsed.answerStatus === 'partial' && plan.evidenceAssessment?.status === 'sufficient')))) &&
        !incomplete &&
        !evidenceOmitted
          ? ('success' as const)
          : ('empty' as const),
      ...(incomplete || evidenceOmitted ? { terminationReason: 'evidence_incomplete' } : {}),
      llmCalls: state.llmCalls + result.attempts,
    };
  };
}
