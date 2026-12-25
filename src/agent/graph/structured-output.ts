import type { RuntimeModelSnapshot } from '../../llm-admin/runtime-model.js';
import type { z } from 'zod';
import { AgentRequestFailure } from './provider-errors.js';
import { SystemMessage } from '@langchain/core/messages';

function diagnostic(value: unknown) {
  const output = value && typeof value === 'object' ? value as Record<string, unknown> : undefined;
  const parsed = output?.parsed;
  const raw = output?.raw && typeof output.raw === 'object' ? output.raw as Record<string, unknown> : undefined;
  const content = raw?.content;
  return {
    outputType: value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value,
    parsedType: parsed === null ? 'null' : Array.isArray(parsed) ? 'array' : typeof parsed,
    parsedKeys: parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? Object.keys(parsed).filter((key) => /^[A-Za-z][A-Za-z0-9_]{0,39}$/.test(key)).slice(0, 16)
      : [],
    rawContentLength: typeof content === 'string' ? content.length : null,
    rawContentType: typeof content,
  };
}

// Fixed developer-authored guidance only; never forward arbitrary validation messages or values.
const recoveryGuidance: Readonly<Record<string, string>> = Object.freeze({
  entity_fields_invalid: 'Use every current entity batch ID exactly once. Copy requested field names verbatim from the supplied fields arrays including all dimension prefixes. Do not invent labels.',
  entity_selection_invalid: 'For a SQL follow-up select the relevant prior evidenceId and rows using entitySelection and contextRelevant true. Use none for an independent population. Clarify missing or ambiguous subjects without selecting tools.',
  local_measure_invalid: 'Select localMeasure only for workspace respond with sufficient evidence, exactly one eligible matching evidence ID, and no allRows. Otherwise retrieve authorized evidence or omit localMeasure.',
  scope_required: 'For initial workspace operations other than clarify, provide scopeResolution and a complete nonempty resolvedRequest.',
  scope_dimensions_invalid: 'Use unique dimension names. Removed dimensions must not remain active and require relation change.',
  changed_scope_requires_retrieval: 'For changed scope without current results or a valid localMeasure, select authorized retrieval rather than respond.',
  missing_scope_requires_clarify: 'If essential information is missing, select clarify with nonempty missingFields and a concise reply, omitting toolId, args, steps, query, localMeasure and allRows. If no essential information is missing, omit missingFields and select the appropriate operation.',
  followup_scope_required: 'Provide a self-contained resolvedRequest preserving applicable inherited scope.',
  clarify_has_execution_fields: 'For clarify omit toolId, args, steps, query, localMeasure and allRows; include reply and nonempty missingFields.',
  clarify_reply_required: 'For clarify provide a concise nonempty reply asking the essential unresolved question and nonempty missingFields.',
  clarify_missing_fields_required: 'For clarify include missingFields with one or more essential unresolved choices and a concise reply. If no essential choice is unresolved, select the appropriate non-clarify operation and omit missingFields.',
  pending_disposition_required: 'Classify the pending clarification as resume or new_request according to the latest user intent.',
  resume_request_required: 'When resuming a pending intent with tools, provide the complete resolvedRequest.',
  scope_continuity_invalid: 'Preserve unchanged prior scope dimensions and values; declare explicit changes and removals. Use new only for unrelated requests.',
  assessment_not_sufficient: 'Do not respond with workspace facts without sufficient evidence. Select an authorized retrieval action or clarify essential ambiguity.',
  assessment_empty: 'No evidence was selected. Retrieve relevant evidence using an authorized tool; do not invent evidence IDs.',
  assessment_ineligible: 'Selected evidence is not eligible. Retrieve relevant authorized evidence; do not reuse rejected IDs.',
  assessment_wrong_turn: 'Use current T evidence when current results exist; otherwise only eligible P evidence for a related request.',
  assessment_new_scope: 'This is a new unrelated scope. Select an authorized retrieval action with the new resolvedRequest; omit localMeasure and prior evidence IDs.',
  assessment_context_unrelated: 'Previous evidence cannot answer an unrelated request. Select an authorized retrieval action for the current scope.',
  evidence_recovery_required: 'Evidence is incomplete. Select an authorized retrieval action if one can address the gap; otherwise set recoveryAction to partial or stop. Do not claim sufficient evidence.',
});
function recoveryDetails(issue: z.ZodIssue) {
  const code = issue.code === 'custom' ? issue.params?.recoveryCode : undefined;
  return typeof code === 'string' && Object.hasOwn(recoveryGuidance, code)
    ? { recoveryCode: code, recoveryGuidance: recoveryGuidance[code] } : {};
}

function validationIssues(error: z.ZodError) {
  return error.issues.slice(0, 12).map((issue) => ({
    path: issue.path.map((part) => typeof part === 'number' ? '[]' : typeof part === 'string' && /^[A-Za-z][A-Za-z0-9_]{0,39}$/.test(part) ? part : '*').join('.'),
    code: issue.code,
    ...recoveryDetails(issue),
    ...(issue.code === 'invalid_value' && 'values' in issue && Array.isArray(issue.values)
      ? { expectedValues: issue.values.filter((value): value is string => typeof value === 'string').slice(0, 16) }
      : {}),
  }));
}

function parserFailure(error: unknown) {
  const value = error && typeof error === 'object' ? error as Record<string, unknown> : {};
  return ['OutputParserException', 'ZodError'].includes(String(value.name)) || value.code === 'OUTPUT_PARSING_FAILURE';
}

/** Retry only schema/parser failures within a bounded attempt budget, using the same configured model and masked invocation path. */
export async function invokeStructuredOutput<T>(options: {
  node: 'router' | 'planner' | 'answer';
  schemaName: string;
  schema: z.ZodType<T>;
  runtime: RuntimeModelSnapshot;
  requestId: string;
  invoke: (messages: unknown[]) => Promise<unknown>;
  messages: unknown[];
  beforeAttempt?: () => void;
}): Promise<{ parsed: T; raw: unknown; attempts: number }> {
  let messages = options.messages;
  // Only planning decisions get an additional bounded schema repair.
  const maxAttempts = options.schemaName === 'planSchema' && options.node !== 'answer' ? 3 : 2;
  const accumulatedIssues = new Map<string, ReturnType<typeof validationIssues>[number]>();
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    options.beforeAttempt?.();
    let output: unknown;
    try {
      output = await options.invoke(messages);
    } catch (error) {
      log(options, attempt, parserFailure(error) ? 'parser_error' : 'invocation_error', {
        errorName: error instanceof Error && /^[A-Za-z][A-Za-z0-9_]{0,60}$/.test(error.name) ? error.name : 'Error',
        errorCode: error && typeof error === 'object' && typeof (error as Record<string, unknown>).code === 'string'
          && /^[A-Z0-9_]{1,60}$/.test(String((error as Record<string, unknown>).code))
          ? String((error as Record<string, unknown>).code)
          : null,
        ...diagnostic(undefined),
      });
      if (attempt < maxAttempts && parserFailure(error)) {
        messages = [...messages, new SystemMessage(`Your previous response did not match ${options.schemaName}. Return a corrected response matching the required structured schema. Do not add explanations.`)];
        continue;
      }
      throw error;
    }
    const candidate = (output as { parsed?: unknown } | null)?.parsed ?? output;
    const result = options.schema.safeParse(candidate);
    if (result.success) return { parsed: result.data, raw: output, attempts: attempt };
    const issues = validationIssues(result.error);
    log(options, attempt, 'validation_error', { validationIssues: issues, ...diagnostic(output) });
    if (attempt === maxAttempts) throw new AgentRequestFailure('INVALID_MODEL_OUTPUT', { requestId: options.requestId });
    for (const issue of issues) accumulatedIssues.set(JSON.stringify(issue), issue);
    messages = [...options.messages, new SystemMessage(`Your previous response failed validation for ${options.schemaName}. Current and earlier validation issues: ${JSON.stringify([...accumulatedIssues.values()].slice(-24))}. Correct all applicable issues together. Return a complete corrected response matching the required structured schema. Do not add explanations.`)];
  }
  throw new AgentRequestFailure('INVALID_MODEL_OUTPUT', { requestId: options.requestId });
}

function log(options: Pick<Parameters<typeof invokeStructuredOutput>[0], 'node' | 'schemaName' | 'runtime' | 'requestId'>, attempt: number, failure: string, details: Record<string, unknown>) {
  console.error(JSON.stringify({
    event: 'langgraph_structured_output_invalid',
    node: options.node,
    requestId: options.requestId,
    provider: options.runtime.provider,
    model: options.runtime.model,
    expectedSchema: options.schemaName,
    attempt,
    failure,
    ...details,
  }));
}
