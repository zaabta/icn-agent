<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **agent** (2935 symbols, 7347 relationships, 238 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/agent/context` | Codebase overview, check index freshness |
| `gitnexus://repo/agent/clusters` | All functional areas |
| `gitnexus://repo/agent/processes` | All execution flows |
| `gitnexus://repo/agent/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->

## TypeScript domain organization

- Keep fixed domain identifiers in their owning feature's `*.constants.ts`; derive types from `as const` values in `*.types.ts` instead of repeating unions.
- Keep feature schemas in `*.schema.ts`. Use existing Prisma/generated or schema-derived types as the source of truth; leave runtime-configurable settings and database-backed policies dynamic.
- Add feature `index.ts` files only for intentional public exports. Use explicit type-only exports/imports, direct sibling imports inside implementations, and avoid circular dependencies.
- Preserve serialized values, API contracts, and runtime behavior when organizing constants and types. Refactor incrementally; do not create a global directory for unrelated feature values or extract incidental strings/numbers.

## Development principles

- Keep one source of truth for domain values and policy decisions.
- Organize code by feature and keep responsibilities separate.
- Prefer typed constants with derived types and schemas.
- Add `index.ts` exports only for intentional public APIs.
- Prefer declarative, configuration-driven logic over hardcoding.
- Reuse installed libraries before writing custom equivalents.
- Remove duplicated conditions and keep essential security checks explicit.
- Choose the simplest complete implementation; avoid speculative abstractions.

## Backend feature boundaries

- Shared privacy policy and masking code lives in `src/privacy/`.
- Agent orchestration belongs in `src/agent/graph/`, tool execution and registration in `src/agent/tools/`, and conversation memory/context in `src/agent/conversation/`.
- Keep agent controllers, module wiring, and request service at `src/agent/`; import feature internals directly and add barrels only for intentional public APIs.

## Engineering Quality and Controlled Implementation

### Root Cause First

- Identify the root cause before modifying code.
- Trace the complete execution flow, not only the failing function.
- Distinguish architectural defects from implementation defects.
- Fix the underlying mechanism rather than individual symptoms.
- Never introduce a special case merely to make one reported example work.
- Do not use temporary workarounds as permanent solutions.

### Architecture Preservation

- Understand the existing architecture before proposing changes.
- Reuse existing services, contracts, schemas, and execution pipelines.
- Extend the responsible component instead of creating a parallel implementation.
- Maintain a single source of truth for every responsibility.
- Do not introduce unnecessary abstraction layers, wrappers, adapters, or services.
- Do not introduce new libraries or infrastructure without explicit approval.
- If an architectural change is necessary, explain its justification and obtain approval before implementing it.

### Controlled Patch Workflow

Work in small, independently verifiable patches.

Each patch must have one clearly defined engineering objective.

Before editing:

1. Inspect the actual implementation.
2. Perform GitNexus impact analysis.
3. Identify the root cause.
4. Identify existing reusable components.
5. Define the affected files and expected behavior.
6. Identify security and regression risks.

During implementation:

1. Modify only the files necessary for the objective.
2. Preserve unrelated behavior and existing contracts.
3. Preserve user modifications already present in the working tree.
4. Avoid unrelated formatting, renaming, and refactoring.
5. Add tests that reproduce the original problem.
6. Implement the smallest complete architectural solution.

After implementation:

1. Review the complete git diff.
2. Remove unnecessary or duplicated changes.
3. Run the relevant regression and security tests.
4. Run the backend build.
5. Run GitNexus change analysis.
6. Report actual results and limitations.
7. Stop at the patch boundary.

Do not automatically proceed to another roadmap item.

### Generic Semantic Agent Rules

The system must remain a generic semantic agent rather than a collection of question-specific handlers.

- Business definitions belong in semantic metadata.
- Analytical intent must be resolved dynamically.
- SQL must be generated or compiled from validated semantic plans.
- Do not introduce question-specific regex routing.
- Do not introduce question-specific analytical SQL.
- Do not hardcode user questions or expected answers.
- Do not create separate analytical agents for individual business modules.
- Do not duplicate semantic planning, identity resolution, evidence processing, or answer generation.

Deterministic identity lookup, SQL compilation, validation, and result rendering are permitted and encouraged.

### Security Invariants

Never weaken existing security boundaries to make a feature work.

Preserve:

- Authentication and authorization.
- Tenant isolation.
- SQL validation.
- Database access restrictions.
- Privacy classification.
- Data masking and restoration.
- Audit logging.
- Protected identity handling.

Sensitive identity data must remain local unless explicitly authorized by the existing privacy policy.

Security failures must fail closed. Never bypass a rejected query through an alternative execution path.

### Regression Prevention

- Existing passing tests must continue passing.
- New tests must validate behavior, not merely implementation details.
- Do not modify test expectations simply to make an implementation pass.
- Do not remove failing tests.
- Do not disable validation or error handling.
- Test multiple equivalent question formulations.
- Test negative cases, ambiguous requests, missing data, and unauthorized access.
- Verify actual database behavior when changing SQL execution semantics.

Passing unit tests alone do not prove successful integration.

### Code Quality Review

Before completing a patch, review the implementation for:

- Duplicate responsibilities.
- Hardcoded business logic.
- Unnecessary complexity.
- Dead code.
- Excessive conditions and fallback paths.
- Unnecessary LLM calls.
- Redundant database queries.
- Context loss.
- Security regressions.
- Unbounded execution or data retrieval.

Do not introduce additional complexity without a demonstrated requirement.

### Definition of Done

A patch is complete only when:

- The root cause is addressed.
- The implementation respects the existing architecture.
- The requested behavior is implemented.
- Relevant regression tests pass.
- Security boundaries remain intact.
- The backend build passes.
- The complete diff has been reviewed.
- Remaining limitations are explicitly documented.

Never claim completion based on assumptions.

### Required Delivery Report

For every patch, report:

- Root cause.
- Chosen architectural solution.
- Modified files and reasons.
- Existing components reused.
- Security impact.
- Tests executed and actual results.
- Build status.
- Remaining limitations.

Do not commit, push, deploy, or begin the next patch without explicit user approval.