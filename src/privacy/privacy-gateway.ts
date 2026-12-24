import { randomUUID } from 'node:crypto';
import { createVault, redact, restore, scan, type Vault } from 'flare-redact';
import { modelEndpoint, type RuntimeModelSnapshot } from '../llm-admin/runtime-model.js';
import {
  PRIVACY_ACTION,
  PRIVACY_CLASSIFICATION,
  PRIVACY_CLASSIFICATIONS,
  PRIVACY_ERRORS,
  PRIVACY_PROVIDER_TRUST_CATEGORY,
} from './privacy.constants.js';
import {
  EMPTY_PRIVACY_POLICY_CONFIG,
  resolvePrivacyDecision,
  resolveProviderTrust,
} from './privacy-policies.js';
import type { PrivacyClassification, PrivacyPolicyConfig, PrivacyProviderTrust } from './privacy.types.js';

type Schema = {
  type?: string | string[];
  format?: string;
  properties?: Record<string, Schema>;
  items?: Schema;
  additionalProperties?: Schema | boolean;
  ['x-sitepilot-security']?: string;
  ['x-sensitivity']?: string;
};
type ModelRunnable<T> = { invoke(input: unknown, options?: unknown): Promise<T> };
export type LocalPersonnelReference = { reference: string; id: string };
const identityReferencePattern = /⟦VALUE:STRING:[0-9a-f-]{36}⟧/g;
const foldIdentityWord = (value: string) => value.toLowerCase().replace(/ı/g, 'i').normalize('NFD').replace(/\p{M}/gu, '');
const wordsOfIdentity = (value: string) => [...value.matchAll(/[\p{L}\p{M}]+(?:[-][\p{L}\p{M}]+)*/gu)];


function personMentions(value: string) {
  let normalized = '';
  const sourceOffsets: Array<{ start: number; end: number }> = [];
  let offset = 0;
  let wordStart = true;
  for (const character of value) {
    const end = offset + character.length;
    const folded = wordStart ? character.toLocaleUpperCase('tr') : character.toLocaleLowerCase('tr');
    normalized += folded;
    for (let index = 0; index < folded.length; index++) sourceOffsets.push({ start: offset, end });
    wordStart = !/[\p{L}\p{M}]/u.test(character);
    offset = end;
  }
  const findings = [
    ...scan(value, { preset: 'llm', enable: ['high_entropy'], includeValues: true }).map(item => ({ item, normalized: false })),
    ...scan(normalized, { preset: 'llm', enable: ['high_entropy'], includeValues: true }).map(item => ({ item, normalized: true })),
  ].filter(({ item }) => item.detector === 'private_person' && typeof item.start === 'number' && typeof item.end === 'number' &&
    Number.isInteger(item.start) && Number.isInteger(item.end) && item.end > item.start);
  const mentions = findings.map(({ item, normalized: wasNormalized }) => {
    const findingStart = typeof item.start === 'number' ? item.start : 0;
    const findingEnd = typeof item.end === 'number' ? item.end : findingStart;
    let normalizedStart = findingStart;
    if (wasNormalized && item.value?.trim().split(/\s+/u).length === 1) {
      for (let count = 0; count < 2; count++) {
        const previous = normalized.slice(0, normalizedStart).match(/([\p{L}\p{M}]+)[ \t]+$/u);
        if (!previous || previous.index === undefined) break;
        const candidate = normalized.slice(previous.index, findingEnd);
        const recognized = scan(candidate, { preset: 'llm', enable: ['high_entropy'], includeValues: true })
          .some(match => match.detector === 'private_person' && match.start === 0 && match.end === candidate.length);
        if (!recognized) break;
        normalizedStart = previous.index;
      }
    }
    const offsets = wasNormalized && normalizedStart >= 0 && findingEnd > normalizedStart
      ? sourceOffsets.slice(normalizedStart, findingEnd) : [];
    const start = offsets.length ? offsets[0]!.start : Math.max(0, Math.min(value.length, findingStart));
    const end = offsets.length ? offsets.at(-1)!.end : Math.max(start, Math.min(value.length, findingEnd));
    return value.slice(start, end);
  }).filter(Boolean);
  return [...new Set(mentions)];
}

export function createPrivacyGateway(
  policyConfig: PrivacyPolicyConfig = EMPTY_PRIVACY_POLICY_CONFIG,
  tenantId?: string,
) {
  const vaults = new Map<string, Set<Vault>>();
  let vaultState = new WeakMap<Vault, {
    mappings: Map<string, string>;
    references: Map<string, string>;
    scannedEntries: number;
  }>();
  const referencesByValue = new Map<string, string>();
  // This request-only vault never places a database ID in a model reference.
  // Distinct employees with the same display name must have distinct tokens.
  const personnelReferences = new Map<string, { name: string; id?: string }>();
  const personnelReferenceByKey = new Map<string, string>();
  const personnelNames = new Map<string, Set<string>>();
  let maxPersonnelNameWords = 0;
  const protocolValues = new Set<string>();
  const approvedSchemaKeys = new Set<string>();
  const numericPlaceholders = new Set<string>();
  const typedReferences = new Map<string, string>();
  let maskTextVault: Vault | undefined;
  let allowlistCache: string[] | undefined;
  const metrics = {
    requestId: undefined as string | undefined,
    executionStage: 'initialization',
    providerTrust: PRIVACY_PROVIDER_TRUST_CATEGORY.EXTERNAL as PrivacyProviderTrust,
    classifications: {} as Record<string, number>,
    maskedValueCount: 0,
    restoredValueCount: 0,
    redactedValueCount: 0,
    evidenceMaskingMs: 0,
    promptProtectionMs: 0,
    restorationMs: 0,
    unresolvedReferenceCount: 0,
    unresolvedRequestReferenceCount: 0,
    blockedRequestCount: 0,
    policyDecision: PRIVACY_ACTION.MASK as string,
    evidenceCounts: { total: 0, documents: 0, registeredTools: 0, structured: 0 },
  };
  const blockRequest = (): never => {
    metrics.blockedRequestCount++;
    throw new Error(PRIVACY_ERRORS.REQUEST_BLOCKED);
  };
  const safelyRedact = <T>(value: T, vault: Vault): T => {
    try {
      return vault.redact(value);
    } catch {
      throw new Error('PRIVACY_MASKING_FAILED');
    }
  };
  const startedAt = performance.now();
  let destination: RuntimeModelSnapshot | undefined;
  const addVault = (purpose: string, vault: Vault) => {
    if (!vault.size) return new Map<string, string>();
    const purposes = vaults.get(purpose) ?? new Set<Vault>();
    purposes.add(vault);
    vaults.set(purpose, purposes);
    const state = vaultState.get(vault) ?? {
      mappings: new Map<string, string>(),
      references: new Map<string, string>(),
      scannedEntries: 0,
    };
    const entries = vault.entries().slice(state.scannedEntries);
    if (!entries.length) {
      vaultState.set(vault, state);
      return new Map(state.references);
    }
    const secrets = new Set(
      scan(
        entries.map(([, original]) => original),
        { preset: 'llm', enable: ['high_entropy'], includeValues: true },
      )
        .filter((finding) => finding.risk === 'critical')
        .map((finding) => finding.value)
        .filter((value): value is string => Boolean(value)),
    );
    let retainedEntries = 0;
    for (const [placeholder, original] of entries) {
      if (!secrets.has(original)) {
        state.mappings.set(placeholder, original);
        const type = numericPlaceholders.has(placeholder)
          ? 'NUMBER'
          : /^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)?$/.test(original)
            ? 'DATE'
            : 'STRING';
        const key = `${type}:${original}`;
        let reference = referencesByValue.get(key);
        if (!reference) {
          reference = `⟦VALUE:${type}:${randomUUID()}⟧`;
          referencesByValue.set(key, reference);
        }
        state.references.set(placeholder, reference);
        state.mappings.set(reference, original);
        if (type === 'NUMBER') numericPlaceholders.add(reference);
        retainedEntries++;
      }
    }
    state.scannedEntries += entries.length;
    vaultState.set(vault, state);
    allowlistCache = undefined;
    metrics.maskedValueCount += retainedEntries;
    return new Map(state.references);
  };
  const normalizeReferences = (value: unknown, references: Map<string, string>): unknown => {
    if (typeof value === 'string') {
      let normalized = value;
      for (const [placeholder, reference] of references)
        normalized = normalized.replaceAll(placeholder, reference);
      return normalized;
    }
    if (Array.isArray(value)) return value.map((item) => normalizeReferences(item, references));
    if (value && typeof value === 'object')
      return Object.fromEntries(Object.entries(value).map(([key, item]) => [
        normalizeReferences(key, references) as string,
        normalizeReferences(item, references),
      ]));
    return value;
  };
  const retainMaskedValue = (value: string, type: 'NUMBER' | 'DATE' | 'STRING') => {
    const key = `${type}:${value}`;
    let reference = referencesByValue.get(key);
    if (!reference) {
      reference = `⟦VALUE:${type}:${randomUUID()}⟧`;
      referencesByValue.set(key, reference);
    }
    typedReferences.set(reference, value);
    allowlistCache = undefined;
    if (type === 'NUMBER') numericPlaceholders.add(reference);
    metrics.maskedValueCount++;
    return reference;
  };
  const isKnownMaskedReference = (value: string) =>
    typedReferences.has(value) || [...vaults.values()].some((purposes) =>
      [...purposes].some((vault) => {
        const state = vaultState.get(vault);
        return Boolean(state?.mappings.has(value) || [...(state?.references.values() ?? [])].includes(value));
      }),
    );
  const removeUnresolvedReferences = (value: unknown, preserveIdentities = false): unknown => {
    if (typeof value === 'string')
      return value.replace(/⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]*⟧|\[FR_[^\]]+\]/g, reference => preserveIdentities && personnelReferences.has(reference) ? reference : '[REDACTED]');
    if (Array.isArray(value)) return value.map(item => removeUnresolvedReferences(item, preserveIdentities));
    if (value && typeof value === 'object')
      return Object.fromEntries(Object.entries(value).map(([key, item]) => [removeUnresolvedReferences(key, preserveIdentities) as string, removeUnresolvedReferences(item, preserveIdentities)]));
    return value;
  };
  const restoreFrom = (value: unknown, purposes: string[], preserveIdentities = false) => {
    const startedAt = performance.now();
    try {
    const sourceText = JSON.stringify(value);
    const mappings = new Map(
      purposes.flatMap((purpose) =>
        [...(vaults.get(purpose) ?? [])].flatMap((vault) => [...(vaultState.get(vault)?.mappings ?? [])]),
      ),
    );
    for (const [reference, original] of typedReferences) mappings.set(reference, original);
    if (preserveIdentities) for (const reference of personnelReferences.keys()) mappings.delete(reference);
    const restoredValues = restore(value, mappings);
    const restoredText = JSON.stringify(restoredValues);
    const remainingReferences = (restoredText?.match(/⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]*⟧|\[FR_[^\]]+\]/gi) ?? []).filter(reference => !preserveIdentities || !personnelReferences.has(reference));
    if (remainingReferences.length) {
      const requestReferences = new Set([
        ...typedReferences.keys(),
        ...[...vaults.values()].flatMap((purposeSet) => [...purposeSet].flatMap((vault) =>
          [...(vaultState.get(vault)?.references.values() ?? [])])),
      ]);
      const unresolvedRequestReferences = remainingReferences.filter((reference) => requestReferences.has(reference));
      metrics.unresolvedReferenceCount += remainingReferences.length;
      metrics.unresolvedRequestReferenceCount += unresolvedRequestReferences.length;
      if (unresolvedRequestReferences.length) throw new Error('INVALID_PRIVACY_REFERENCE');
    }
    const restored = removeUnresolvedReferences(restoredValues, preserveIdentities);
    const cleanedText = JSON.stringify(restored);
    if (sourceText !== cleanedText) metrics.restoredValueCount++;
    return restored;
    } finally {
      metrics.restorationMs += performance.now() - startedAt;
    }
  };
  const allowlist = (extra: Iterable<string> = []) => {
    const base = allowlistCache ??= [
      ...new Set([
        ...protocolValues,
        ...typedReferences.keys(),
        ...[...vaults.values()].flatMap((purposes) =>
          [...purposes].flatMap((vault) => [...(vaultState.get(vault)?.references.values() ?? [])]),
        ),
      ]),
    ];
    const additional = [...extra];
    return additional.length ? [...new Set([...base, ...additional])] : base;
  };
  const policyTerms = policyConfig.rules
    .filter((rule) => rule.enabled && rule.action === PRIVACY_ACTION.MASK)
    .flatMap((rule) => rule.terms ?? []);
  const terms = [...new Set([...policyConfig.sensitiveTerms, ...policyTerms])];
  const trust = (): PrivacyProviderTrust =>
    destination
      ? resolveProviderTrust(destination.provider, modelEndpoint(destination.provider, destination.ollamaUrl))
      : 'EXTERNAL';
  const classification = (value?: string): PrivacyClassification => {
    const normalized = value?.toUpperCase();
    if (normalized === 'CONTEXT') return PRIVACY_CLASSIFICATION.INTERNAL;
    return normalized && (PRIVACY_CLASSIFICATIONS as readonly string[]).includes(normalized)
      ? (normalized as PrivacyClassification)
      : 'UNKNOWN';
  };
  const maskText = (
    value: string,
    context: {
      classification?: string;
      source?: string;
      fieldPath?: string;
      documentClassification?: string;
      exact?: boolean;
      unstructured?: boolean;
    } = {},
  ) => {
    const trustCategory = trust();
    metrics.providerTrust = trustCategory;
    const classified = classification(context.classification ?? context.documentClassification);
    metrics.classifications[classified] = (metrics.classifications[classified] ?? 0) + 1;
    const decision = resolvePrivacyDecision(
      classified,
      {
        source: context.source,
        ...(context.documentClassification !== undefined
          ? { documentClassification: classification(context.documentClassification) }
          : {}),
        fieldPath: context.fieldPath,
        providerTrust: trustCategory,
        tenantId,
      },
      policyConfig.rules,
      value,
    );
    const effectiveAction = decision.action;
    metrics.policyDecision = effectiveAction;
    if (effectiveAction === PRIVACY_ACTION.BLOCK) {
      blockRequest();
    }
    if (effectiveAction === PRIVACY_ACTION.MASK && policyConfig.maskingEnabled === false) {
      metrics.redactedValueCount++;
      return '[REDACTED]';
    }
    if (effectiveAction === PRIVACY_ACTION.ALLOW) return value;
    if (effectiveAction === PRIVACY_ACTION.REDACT) {
      metrics.redactedValueCount++;
      const matches = decision.matchingTerms;
      return matches.length ? redact(value, { terms: matches, mask: '[REDACTED]' }) : '[REDACTED]';
    }
    if (
      context.unstructured &&
      context.source === 'document' &&
      trustCategory === PRIVACY_PROVIDER_TRUST_CATEGORY.EXTERNAL &&
      scan(value, {
        only: ['custom_term'],
        terms: [...policyConfig.sensitiveTerms, ...decision.matchingTerms],
      }).some((finding) => finding.start === 0 && finding.end === value.length)
    ) {
      blockRequest();
    }
    if (context.exact || decision.matchingTerms.length) {
      const vault = createVault({
        preset: 'llm',
        enable: ['high_entropy'],
        allow: allowlist(),
        terms: [...terms, ...decision.matchingTerms, ...(context.exact ? [value] : [])],
      });
      const masked = safelyRedact(value, vault);
      return normalizeReferences(masked, addVault('evidence', vault)) as string;
    }
    maskTextVault ??= createVault({
      preset: 'llm',
      enable: ['high_entropy'],
      redactKeys: true,
      allow: allowlist(),
      terms,
    });
    const masked = safelyRedact(value, maskTextVault);
    return normalizeReferences(masked, addVault('prompt', maskTextVault)) as string;
  };
  const identityAllowed = (name: string) => {
    const providerTrust = trust();
    let redacted = false;
    for (const context of [{ source: 'registered-tool', fieldPath: 'rows.identity' }, { source: 'prompt' }]) {
      const decision = resolvePrivacyDecision(PRIVACY_CLASSIFICATION.PERSONAL,
        { ...context, providerTrust, tenantId }, policyConfig.rules, name);
      if (decision.action === PRIVACY_ACTION.BLOCK) blockRequest();
      if (decision.action === PRIVACY_ACTION.REDACT) redacted = true;
    }
    return !redacted && policyConfig.maskingEnabled !== false;
  };
  const redactIdentity = () => {
    metrics.redactedValueCount++;
    return '[REDACTED]';
  };

  return {
    setRequestId(requestId: string) {
      metrics.requestId = requestId;
    },
    setExecutionStage(stage: string) {
      metrics.executionStage = stage.slice(0, 80);
    },
    recordEvidenceCounts(counts: { total: number; documents: number; registeredTools: number; structured: number }) {
      metrics.evidenceCounts = { ...counts };
    },
    allowValues(values: string[]) {
      values.filter(Boolean).forEach((value) => protocolValues.add(value));
      allowlistCache = undefined;
      maskTextVault = undefined;
    },
    setDestination(snapshot: RuntimeModelSnapshot) {
      destination = snapshot;
      metrics.providerTrust = resolveProviderTrust(snapshot.provider, modelEndpoint(snapshot.provider, snapshot.ollamaUrl));
    },
    mask: (
      value: string,
      context: {
        classification?: string;
        source?: string;
        fieldPath?: string;
        documentClassification?: string;
        unstructured?: boolean;
      } = {},
    ) =>
      maskText(value, {
        ...context,
        exact:
          !context.unstructured &&
          classification(context.classification ?? context.documentClassification) !==
            PRIVACY_CLASSIFICATION.UNKNOWN,
      }),
    registerPersonnelNames(names: readonly string[]) {
      for (const name of names) {
        const words = wordsOfIdentity(name).map(word => foldIdentityWord(word[0]));
        if (!words.length) continue;
        const entries = personnelNames.get(words[0]!) ?? new Set<string>();
        entries.add(words.join(' '));
        personnelNames.set(words[0]!, entries);
        maxPersonnelNameWords = Math.max(maxPersonnelNameWords, words.length);
      }
    },
    protectIdentity(value: string, personnelId?: string): string {
      if (!value) return value;
      const known = personnelReferences.get(value);
      if (known) return identityAllowed(known.name) ? value : redactIdentity();
      if (value === '[REDACTED]' || value === '[REDACTED_SECRET]') return value;
      if (!identityAllowed(value)) return redactIdentity();
      if (scan(value, { preset: 'llm', enable: ['high_entropy'] }).some(finding => finding.risk === 'critical'))
        return redactIdentity();
      const key = personnelId ? `id:${personnelId}` : `name:${foldIdentityWord(value).replace(/\s+/g, ' ').trim()}`;
      const prior = personnelReferenceByKey.get(key);
      if (prior) return prior;
      const reference = `⟦VALUE:STRING:${randomUUID()}⟧`;
      personnelReferences.set(reference, { name: value, id: personnelId });
      personnelReferenceByKey.set(key, reference);
      typedReferences.set(reference, value);
      allowlistCache = undefined;
      metrics.maskedValueCount++;
      return reference;
    },
    getPersonnelReference(reference: string) {
      const entry = personnelReferences.get(reference);
      return entry && identityAllowed(entry.name) ? { ...entry } : undefined;
    },
    bindPersonnelReference(reference: string, id: string) {
      const entry = personnelReferences.get(reference);
      if (!entry || !identityAllowed(entry.name) || (entry.id && entry.id !== id))
        throw new Error('PRIVACY_IDENTITY_PROTECTION_FAILED');
      entry.id = id;
      personnelReferenceByKey.set(`id:${id}`, reference);
    },
    exportPersonnelReferences(value: unknown): LocalPersonnelReference[] {
      const present = new Set((JSON.stringify(value) ?? '').match(identityReferencePattern) ?? []);
      return [...present].flatMap(reference => {
        const id = personnelReferences.get(reference)?.id;
        return id ? [{ reference, id }] : [];
      }).slice(0, 100);
    },
    protectIdentityText(value: string): string {
      // Match known names with Unicode word boundaries and folded spelling before
      // the heuristic detector. This also covers names outside its dictionaries.
      const protectPart = (part: string) => {
        const tokens = wordsOfIdentity(part);
        const matches: Array<{ start: number; end: number }> = [];
        for (let index = 0; index < tokens.length; index++) {
          const first = tokens[index]!;
          const candidates = personnelNames.get(foldIdentityWord(first[0]));
          if (!candidates) continue;
          let longest = 0;
          let phrase = '';
          for (let size = 1; size <= maxPersonnelNameWords && index + size <= tokens.length; size++) {
            const token = tokens[index + size - 1]!;
            const previous = tokens[index + size - 2];
            if (size > 1 && !/^[\s.'’]+$/u.test(part.slice(previous!.index! + previous![0].length, token.index))) break;
            phrase += (size > 1 ? ' ' : '') + foldIdentityWord(token[0]);
            if (candidates.has(phrase)) longest = size;
          }
          if (!longest) continue;
          const last = tokens[index + longest - 1]!;
          matches.push({ start: first.index!, end: last.index! + last[0].length });
          index += longest - 1;
        }
        let result = part;
        for (const { start, end } of matches.reverse())
          result = result.slice(0, start) + this.protectIdentity(part.slice(start, end)) + result.slice(end);
        // Retain heuristic protection for names not in the authorized directory.
        // Run the detector only on non-reference segments.
        result = result.split(/(⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]*⟧)/g).map(segment => {
          if (segment.startsWith('⟦VALUE:')) return segment;
          for (const mention of personMentions(segment).sort((a, b) => b.length - a.length)) {
            const reference = this.protectIdentity(mention);
            if (reference === mention) throw new Error('PRIVACY_IDENTITY_PROTECTION_FAILED');
            segment = segment.replaceAll(mention, reference);
          }
          return segment;
        }).join('');
        return result;
      };
      // Never apply name detection inside opaque reference syntax.
      return value.split(/(⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]*⟧)/g).map(part =>
        part.startsWith('⟦VALUE:') ? part : protectPart(part)).join('');
    },
    // Local computation is independent of reversible masking and tenant presence.
    // Existing evidence authorization and effective privacy restrictions still apply.
    authorizeLocalDerivation(
      fields: readonly string[],
      derivedPath: string,
      values: readonly unknown[] = [],
      derivedValue?: number,
    ): true | 'local_policy_term_match' | 'local_policy_field_denied' | 'local_policy_output_denied' | 'local_policy_invalid_path' {
      const pair = /^derived\.(difference|percentage)\.([A-Za-z][A-Za-z0-9_]{0,63})\.([A-Za-z][A-Za-z0-9_]{0,63})$/.exec(derivedPath);
      const scalar = /^derived\.(sum|avg|min|max|count|distinct_count)\.([A-Za-z][A-Za-z0-9_]{0,63})$/.exec(derivedPath);
      const table = /^derived\.(top|bottom|ranking|extreme_ties|filter|group)\.([A-Za-z][A-Za-z0-9_]{0,63})(?:\.([A-Za-z][A-Za-z0-9_]{0,63}))?$/.exec(derivedPath);
      if (table) {
        const names = table[1] === 'group' ? [table[2], table[3]] : [table[2]];
        if ((table[1] === 'group') !== Boolean(table[3]) || names.some(n => !n) || new Set(names).size !== names.length || !fields.length || fields.length > 100 * names.length || fields.length % names.length || values.length !== fields.length || !fields.every((p,i) => p === `rows[${Math.floor(i/names.length)}].${names[i%names.length]}`)) return 'local_policy_invalid_path';
      } else if (pair) {
        if (pair[2] === pair[3] || fields.length !== 2 || fields[0] !== `rows[0].${pair[2]}` || fields[1] !== `rows[0].${pair[3]}`) return 'local_policy_invalid_path';
      } else if (scalar) {
        if (!fields.length || fields.length > 100 || !fields.every((path, index) => path === `rows[${index}].${scalar[2]}`)) return 'local_policy_invalid_path';
      } else return 'local_policy_invalid_path';
      if (values.length && values.length !== fields.length) return 'local_policy_invalid_path';
      const paths = ['', 'rows', ...fields.map(path => path.slice(0, path.indexOf('.'))), ...fields, derivedPath];
      const valueFor = (fieldPath: string): string | undefined => {
        if (fieldPath === derivedPath) return derivedValue === undefined ? undefined : String(derivedValue);
        const index = fields.indexOf(fieldPath);
        const value = index < 0 ? undefined : values[index];
        return value === undefined || value === null ? undefined : String(value);
      };
      const counting = scalar?.[1] === 'count' || scalar?.[1] === 'distinct_count';
      if (counting && values.length !== fields.length) return 'local_policy_invalid_path';
      const decision = (fieldPath: string, providerTrust: PrivacyProviderTrust, classified: PrivacyClassification = PRIVACY_CLASSIFICATION.AGGREGATE) =>
        resolvePrivacyDecision(classified,
          { source: 'registered-tool', fieldPath, providerTrust, tenantId }, policyConfig.rules, valueFor(fieldPath));
      const globalTermMatch = [...values, ...(derivedValue === undefined ? [] : [derivedValue])].some(value => value !== undefined && value !== null &&
        policyConfig.sensitiveTerms.length > 0 &&
        scan(String(value), { only: ['custom_term'], terms: policyConfig.sensitiveTerms }).length > 0);
      if (globalTermMatch || paths.some(path => {
        const local = decision(path, PRIVACY_PROVIDER_TRUST_CATEGORY.LOCAL);
        return local.matchingTerms.length > 0 && local.action !== PRIVACY_ACTION.ALLOW;
      })) return 'local_policy_term_match';
      for (const path of paths.slice(0, -1)) {
        // Count operands can be INTERNAL or AGGREGATE. Require both policies
        // to permit derivation rather than treating an internal label as aggregate.
        for (const classified of (counting || table) ? [PRIVACY_CLASSIFICATION.AGGREGATE, PRIVACY_CLASSIFICATION.INTERNAL] : [PRIVACY_CLASSIFICATION.AGGREGATE]) {
          const local = decision(path, PRIVACY_PROVIDER_TRUST_CATEGORY.LOCAL, classified).action;
          const effective = decision(path, trust(), classified).action;
          if (local !== PRIVACY_ACTION.ALLOW || (effective !== PRIVACY_ACTION.ALLOW && effective !== PRIVACY_ACTION.MASK))
            return 'local_policy_field_denied';
        }
      }
      if (table) {
        for (const [i, field] of fields.entries()) {
          for (const fieldPath of ['', 'rows', field.split('.')[0], field]) {
            for (const classified of [PRIVACY_CLASSIFICATION.AGGREGATE, PRIVACY_CLASSIFICATION.INTERNAL]) {
              for (const providerTrust of [PRIVACY_PROVIDER_TRUST_CATEGORY.LOCAL, trust()]) {
                const d = resolvePrivacyDecision(classified, { source: 'registered-tool', fieldPath, providerTrust, tenantId }, policyConfig.rules, String(values[i]));
                if (d.action !== PRIVACY_ACTION.ALLOW && (providerTrust === PRIVACY_PROVIDER_TRUST_CATEGORY.LOCAL || d.action !== PRIVACY_ACTION.MASK)) return 'local_policy_field_denied';
              }
            }
          }
        }
      }
      const localOutput = decision(derivedPath, PRIVACY_PROVIDER_TRUST_CATEGORY.LOCAL).action;
      const effectiveOutput = decision(derivedPath, trust()).action;
      return localOutput === PRIVACY_ACTION.ALLOW && (effectiveOutput === PRIVACY_ACTION.ALLOW || effectiveOutput === PRIVACY_ACTION.MASK)
        ? true
        : 'local_policy_output_denied';
    },
    protectDerivedMeasure(value: number, fields: readonly string[], derivedPath: string, values: readonly unknown[] = []): string | undefined {
      if (!Number.isFinite(value) || this.authorizeLocalDerivation(fields, derivedPath, values, value) !== true) return undefined;
      // Derived values are always opaque to the model, even under an ALLOW rule.
      return retainMaskedValue(String(value), 'NUMBER');
    },
    protectEvidence(
      value: unknown,
      schema: unknown,
      context: { source?: string; documentClassification?: string; classification?: string } = {},
    ): string {
      const startedAt = performance.now();
      try {
      const visit = (
        item: unknown,
        contract?: Schema,
        inherited?: PrivacyClassification,
        path = '',
        inheritedExplicit = false,
      ): unknown => {
        const ownClassification = contract?.['x-sitepilot-security'] ?? contract?.['x-sensitivity'];
        const classified = ownClassification
          ? classification(ownClassification)
          : (inherited ?? classification(context.classification ?? context.documentClassification));
        const explicitlyClassified = ownClassification !== undefined || inheritedExplicit;
        const fieldContext = {
          source: context.source ?? 'structured',
          ...(context.documentClassification !== undefined
            ? { documentClassification: classification(context.documentClassification) }
            : {}),
          fieldPath: path,
          providerTrust: trust(),
          tenantId,
        };
        const decision = resolvePrivacyDecision(
          classified,
          fieldContext,
          policyConfig.rules,
          typeof item === 'string' ? personnelReferences.get(item)?.name ?? item : undefined,
        );
        const action = decision.action;
        metrics.providerTrust = fieldContext.providerTrust;
        metrics.classifications[classified] = (metrics.classifications[classified] ?? 0) + 1;
        metrics.policyDecision = action;
        if (action === PRIVACY_ACTION.BLOCK) {
          blockRequest();
        }
        if (classified === PRIVACY_CLASSIFICATION.SECRET || action === PRIVACY_ACTION.REDACT) {
          metrics.redactedValueCount++;
          return classified === PRIVACY_CLASSIFICATION.SECRET ? '[REDACTED_SECRET]' : '[REDACTED]';
        }
        if (action === PRIVACY_ACTION.MASK && policyConfig.maskingEnabled === false &&
          (typeof item === 'string' || typeof item === 'number')) {
          metrics.redactedValueCount++;
          return '[REDACTED]';
        }
        if (typeof item === 'string' && isKnownMaskedReference(item)) {
          const personnel = personnelReferences.get(item);
          return personnel && !identityAllowed(personnel.name) ? redactIdentity() : item;
        }
        if (action === PRIVACY_ACTION.ALLOW) {
          if (typeof item !== 'object' || item === null) return item;
        }
        if (action === PRIVACY_ACTION.MASK && (typeof item === 'string' || typeof item === 'number')) {
          if (protocolValues.has(String(item))) return item;
          const type = contract?.type;
          const numericContract = type === 'number' || type === 'integer' ||
            (Array.isArray(type) && type.some((entry) => entry === 'number' || entry === 'integer'));
          const numericValue = typeof item === 'number' || (numericContract && typeof item === 'string' &&
            item.trim() !== '' && Number.isFinite(Number(item)));
          if (explicitlyClassified || decision.fieldSpecific || typeof item === 'number') {
            const dateValue = contract?.format === 'date-time' && typeof item === 'string' &&
              Number.isFinite(Date.parse(item));
            if (!numericValue && !dateValue && typeof item === 'string' && scan(item, {
              preset: 'llm', enable: ['high_entropy'], includeValues: true,
            }).some((finding) => finding.risk === 'critical')) {
              metrics.redactedValueCount++;
              return '[REDACTED_SECRET]';
            }
            return retainMaskedValue(String(item), numericValue ? 'NUMBER' : dateValue ? 'DATE' : 'STRING');
          }
          return maskText(String(item), {
            classification: classified,
            source: context.source ?? 'structured',
            fieldPath: path,
            documentClassification: context.documentClassification,
          });
        }
        if (Array.isArray(item))
          return item.map((child, index) =>
            visit(child, contract?.items, classified, `${path}[${index}]`, explicitlyClassified),
          );
        if (item && typeof item === 'object') {
          const props = contract?.properties ?? {};
          return Object.fromEntries(
            Object.entries(item).map(([key, child]) => {
              // Schema membership alone is not authorization: SQL aliases may be model-generated.
              const keyPath = path ? `${path}.${key}` : key;
              const metadataContext = { ...fieldContext, source: 'schema-metadata', fieldPath: keyPath };
              const approval = resolvePrivacyDecision(PRIVACY_CLASSIFICATION.INTERNAL,
                metadataContext, policyConfig.rules, key);
              if (context.source === 'registered-tool' && Object.hasOwn(props, key) &&
                  /^[A-Za-z][A-Za-z0-9_]{0,63}$/.test(key) &&
                  approval.action !== PRIVACY_ACTION.BLOCK &&
                  approval.action !== PRIVACY_ACTION.REDACT &&
                  !policyConfig.rules.some(rule => rule.enabled && rule.source === 'schema-metadata' &&
                    rule.action === PRIVACY_ACTION.MASK &&
                    (!rule.fieldPath || rule.fieldPath === keyPath) &&
                    (!rule.tenantId || rule.tenantId === tenantId) &&
                    (!rule.providerTrust || rule.providerTrust === fieldContext.providerTrust)) &&
                  !scan(key, { preset: 'llm', terms }).some(finding => finding.detector !== 'high_entropy') &&
                  !scan(key, { only: ['custom_term'], terms }).length) {
                approvedSchemaKeys.add(key);
              }
              return [key,
              visit(
                child,
                props[key] ??
                  (typeof contract?.additionalProperties === 'object'
                    ? contract.additionalProperties
                    : undefined),
                classified,
                path ? `${path}.${key}` : key,
                explicitlyClassified,
              ),
            ]; }),
          );
        }
        return item;
      };
      const prepared = visit(value, schema as Schema);
      return JSON.stringify(prepared);
      } finally {
        metrics.evidenceMaskingMs += performance.now() - startedAt;
      }
    },
    async invoke<T>(
      model: ModelRunnable<T>,
      input: unknown,
      options: unknown,
      purpose: string,
      snapshot: RuntimeModelSnapshot,
      trustedMetadata?: { schema: string; capabilities: string; metricUnits: string; businessContext: string },
    ): Promise<T> {
      const privacyStartedAt = performance.now();
      destination = snapshot;
      const providerTrust = resolveProviderTrust(snapshot.provider, modelEndpoint(snapshot.provider, snapshot.ollamaUrl));
      metrics.providerTrust = providerTrust;
      const decision = resolvePrivacyDecision(
        PRIVACY_CLASSIFICATION.INTERNAL,
        {
          source: 'prompt',
          providerTrust,
          tenantId,
        },
        policyConfig.rules,
      );
      metrics.classifications[PRIVACY_CLASSIFICATION.INTERNAL] =
        (metrics.classifications[PRIVACY_CLASSIFICATION.INTERNAL] ?? 0) + 1;
      metrics.policyDecision = decision.action;
      if (decision.action === PRIVACY_ACTION.BLOCK) {
        blockRequest();
      }
      if (trustedMetadata && purpose !== 'planner') throw new Error('TRUSTED_METADATA_PURPOSE_NOT_ALLOWED');
      const invocationTerms = new Set(terms);
      const referenceMarkers = new Map<string, string>();
      const markerReferences = new Map<string, string>();
      const inputText = JSON.stringify(input) ?? '';
      const metadataMarkers = new Map<string, string>();
      const markerMetadata = new Map<string, string>();
      const preserveTrustedMetadata = (value: string) => {
        let result = value;
        const approvedMetadata = trustedMetadata ? Object.values(trustedMetadata) : [];
        for (const metadata of [...new Set(approvedMetadata)].filter(Boolean).sort((a, b) => b.length - a.length)) {
          if (!result.includes(metadata)) continue;
          let marker = metadataMarkers.get(metadata);
          if (!marker) {
            let index = metadataMarkers.size + 1;
            do { marker = `⟪ICN_TRUSTED_METADATA_${index++}⟫`; } while (inputText.includes(marker) || result.includes(marker));
            metadataMarkers.set(metadata, marker);
            markerMetadata.set(marker, metadata);
          }
          result = result.replaceAll(metadata, marker);
        }
        return result;
      };
      const protectReferences = (value: string) => value.replace(/⟦VALUE:(?:STRING|NUMBER|DATE):[^⟧]+⟧/g, (reference) => {
        const personnel = personnelReferences.get(reference);
        if (personnel && !identityAllowed(personnel.name)) return redactIdentity();
        if (!isKnownMaskedReference(reference)) return reference;
        let marker = referenceMarkers.get(reference);
        if (!marker) {
          let index = referenceMarkers.size + 1;
          do { marker = `⟪ICN_MASKED_VALUE_${index++}⟫`; } while (inputText.includes(marker));
          referenceMarkers.set(reference, marker);
          markerReferences.set(marker, reference);
          protocolValues.add(marker);
        }
        return marker;
      });
      const prepare = (value: unknown): unknown => {
        if (typeof value === 'string') {
          const metadataProtected = this.protectIdentityText(preserveTrustedMetadata(value));
          const textDecision = resolvePrivacyDecision(
            PRIVACY_CLASSIFICATION.INTERNAL,
            {
              source: 'prompt',
              providerTrust,
              tenantId,
            },
            policyConfig.rules,
            metadataProtected,
          );
          if (textDecision.action === PRIVACY_ACTION.BLOCK) {
            blockRequest();
          }
          let protectedValue = protectReferences(metadataProtected);
          // Only JSON property positions, never free text or JSON values.
          // Evaluate the original prompt policy before introducing markers.
          if (['answer', 'planner', 'router'].includes(purpose) && decision.action !== PRIVACY_ACTION.REDACT &&
              textDecision.action !== PRIVACY_ACTION.REDACT && policyConfig.maskingEnabled) {
            protectedValue = protectedValue.replace(/"([A-Za-z][A-Za-z0-9_]{0,63})"(?=\s*:)/g, (match, key: string) => {
              if (!approvedSchemaKeys.has(key) || typedReferences.has(key) ||
                  [...typedReferences.values()].includes(key)) return match;
              let index = markerMetadata.size + 1;
              let marker: string;
              // Short, low-entropy placeholders avoid the detector flagging its own
              // metadata markers. Never reuse a token present in the original input.
              do {
                if (index > 10000) return match;
                marker = `zzm${index++}zz`;
              }
              while (inputText.includes(marker) || markerMetadata.has(marker) ||
                scan(marker, { preset: 'llm', enable: ['high_entropy'], terms: [...invocationTerms] }).length);
              markerMetadata.set(marker, key);
              return `"${marker}"`;
            });
          }
          if (textDecision.action === PRIVACY_ACTION.REDACT && textDecision.matchingTerms.length) {
            metrics.redactedValueCount++;
            return protectReferences(redact(metadataProtected, { terms: textDecision.matchingTerms, mask: '[REDACTED]' }));
          }
          textDecision.matchingTerms.forEach((term) => invocationTerms.add(term));
          return protectedValue;
        }
        if (Array.isArray(value)) return value.map(prepare);
        if (value && typeof value === 'object')
          return Object.assign(
            Object.create(Object.getPrototypeOf(value)),
            ...Object.entries(value).map(([key, item]) => ({ [protectReferences(this.protectIdentityText(key))]: prepare(item) })),
          );
        return value;
      };
      const prepared = prepare(input);
      const vault = createVault({
        preset: 'llm',
        enable: ['high_entropy'],
        redactKeys: true,
        allow: allowlist(markerMetadata.keys()),
        terms: [...invocationTerms],
      });
      const safe = safelyRedact(prepared, vault);
      const normalized = normalizeReferences(safe, addVault(purpose, vault));
      const restoreMetadataMarkers = (value: unknown): unknown => {
        if (typeof value === 'string') {
          let restored = value;
          for (const [marker, metadata] of markerMetadata) restored = restored.replaceAll(marker, metadata);
          return restored;
        }
        if (Array.isArray(value)) return value.map(restoreMetadataMarkers);
        if (value && typeof value === 'object')
          return Object.assign(Object.create(Object.getPrototypeOf(value)), ...Object.entries(value).map(([key, item]) => ({
            [restoreMetadataMarkers(key) as string]: restoreMetadataMarkers(item),
          })));
        return value;
      };
      metrics.promptProtectionMs += performance.now() - privacyStartedAt;
      const response = await model.invoke(restoreMetadataMarkers(normalized), options);
      const restoreMarkers = (value: unknown): unknown => {
        if (typeof value === 'string') {
          let restored = value;
          for (const [marker, reference] of markerReferences) restored = restored.replaceAll(marker, reference);
          return restored;
        }
        if (Array.isArray(value)) return value.map(restoreMarkers);
        if (value && typeof value === 'object')
          return Object.assign(Object.create(Object.getPrototypeOf(value)), ...Object.entries(value).map(([key, item]) => ({
            [restoreMarkers(key) as string]: restoreMarkers(item),
          })));
        return value;
      };
      return restoreMarkers(response) as T;
    },
    restoreForTool(value: unknown, schema?: unknown, preservePersonnelReferences = false): unknown {
      const mappings = new Map(
        ['planner', 'evidence', 'prompt'].flatMap((purpose) =>
          [...(vaults.get(purpose) ?? [])].flatMap((vault) => [...(vaultState.get(vault)?.mappings ?? [])]),
        ),
      );
      for (const [reference, original] of typedReferences) mappings.set(reference, original);
      const restoreTypes = (item: unknown, contract?: Schema): unknown => {
        const type = contract?.type;
        const numeric = type === 'number' || type === 'integer' ||
          (Array.isArray(type) && type.some((entry) => entry === 'number' || entry === 'integer'));
        if (numeric && typeof item === 'string' && numericPlaceholders.has(item)) {
          const original = mappings.get(item);
          if (original !== undefined && Number.isFinite(Number(original))) return Number(original);
        }
        if (Array.isArray(item)) return item.map((child) => restoreTypes(child, contract?.items));
        if (item && typeof item === 'object') {
          const props = contract?.properties ?? {};
          return Object.fromEntries(Object.entries(item).map(([key, child]) => [
            key,
            restoreTypes(child, props[key] ?? (typeof contract?.additionalProperties === 'object' ? contract.additionalProperties : undefined)),
          ]));
        }
        return item;
      };
      return restoreFrom(restoreTypes(value, schema as Schema), ['planner', 'evidence', 'prompt'], preservePersonnelReferences);
    },
    restoreForAnswer<T>(value: T): T {
      if (policyConfig.unmaskingEnabled === false) return removeUnresolvedReferences(value) as T;
      return restoreFrom(value, ['answer', 'clarification', 'planner', 'router', 'evidence', 'prompt']) as T;
    },
    snapshotMetrics() {
      return {
        ...metrics,
        classifications: { ...metrics.classifications },
        durationMs: Math.round(performance.now() - startedAt),
      };
    },
    reset() {
      vaults.clear();
      protocolValues.clear();
      approvedSchemaKeys.clear();
      numericPlaceholders.clear();
      typedReferences.clear();
      referencesByValue.clear();
      personnelReferences.clear();
      personnelReferenceByKey.clear();
      personnelNames.clear();
      maxPersonnelNameWords = 0;
      vaultState = new WeakMap();
      maskTextVault = undefined;
      allowlistCache = undefined;
    },
  };
}

export type PrivacyGateway = ReturnType<typeof createPrivacyGateway>;
