# Cognitive Reasoning Foundation

## Scope

`app/reasoning` implements deterministic, AI-assisted, and hybrid objective analysis. It is not an executor or a replacement for intent resolution, task planning, authorization, or browser workflows. Deterministic reasoning remains the default. AI assistance is opt-in and its output is treated as untrusted data.

## Runtime flow

Analysis-only requests such as "How would you complete this task?", "Create a plan for organizing my project documents", "Explain how you would research three technologies", and "What information do you need from me?" are recognized in `JarvisCore._handle_text` after pending dialogue handling and reference resolution. Core builds a small `RelevantContext` for local deterministic analysis, then calls `ReasoningEngine.analyze`.

The engine:

1. Validates configured input and reasoning limits.
2. In deterministic mode, recognizes supported patterns and decomposes them into ordered subgoals.
3. In hybrid mode, returns adequate deterministic results directly; only an unsupported objective may be sent for AI decomposition, and only when AI reasoning is enabled.
4. In AI-assisted mode, sends the bounded objective and a capability-ID allowlist to `AIOrchestrator`; no tools are attached to the request.
5. Validates the exact JSON schema, objective identity, quoted requirements, capability IDs, subgoal count, dependency graph, and response size.
6. Recomputes local capability availability, provider status, permissions, and confirmation requirements from `CapabilityRegistry`, `ToolRegistry`, settings, and tool metadata.
7. Deterministically selects and ranks eligible capability candidates for each validated subgoal, checking typed dependency outputs, prerequisites, user preferences, privacy constraints, and authorization metadata.
8. Returns a typed `ReasoningDecision` with the analysis method, assumptions, unsupported actions, limitations, clarification needs, and candidate assessments.

The result is recorded in bounded dialogue history for continuity. Deterministic mode makes no model request. AI-assisted and hybrid fallback may call `AIOrchestrator`, but never call `TaskEngine`, `TaskExecutor`, or a tool provider. They do not call `MemoryManager.store`.

Terminal responses show the understood objective, method, proposed steps, capability checks, missing information, and limitations. Voice-originated requests receive a concise method/step summary and clarification prompt.

## Models

`app/reasoning/models.py` contains validated, bounded records for:

- `UserObjective` and `RelevantContext`
- `ExplicitConstraint` and `RequiredInformation`
- `CapabilityAssessment`
- `CapabilityCandidateAssessment` and `SubgoalCapabilitySelection`
- `CandidateEligibility`, `CapabilitySelectionStatus`, and `ProviderState`
- `Subgoal` and descriptive `ProposedAction`
- `ReasoningDecisionStatus` and `ReasoningDecision`

Decisions reject invalid IDs, oversized text and collections, duplicate actions, unknown dependencies, dependency cycles, and excessive graph depth. `ReasoningDecision.from_json` accepts only the complete known schema and re-applies model validation. `app/reasoning/ai_decomposer.py` strictly parses model JSON into existing `Subgoal`/`RequiredInformation` models. It rejects extra fields (including permission or approval claims), changed objectives, unregistered capability IDs, malformed types, duplicate JSON keys, invalid quotations, and invalid dependency graphs.

## Current deterministic patterns

The initial supported patterns include:

- Researching and comparing two distinct subjects.
- Finding information and summarizing user-selected sources.
- Opening a recognized public site and following a validated documentation link.
- Preparing manual form-assistance steps for a uniquely identified managed session.
- Reporting application launches tracked by this JARVIS process.
- Simple research and supported public-site opening.

These are proposal patterns only. The runtime does not make an AI-generated plan executable. External webpage text is not used as a source of new goals or instructions.

AI-assisted decomposition can describe unfamiliar multi-step objectives, including internship research/comparison, document-organization planning, technology comparisons, and website-application-requirement inspection. Proposals may identify unsupported actions rather than inventing a capability. Actual capability execution still requires the separate existing task pipeline.

## Capability and execution boundaries

Core synchronizes the shared capability registry with enabled settings, registered tools, and provider availability. The reasoning engine additionally checks the permission metadata of each required tool. The AI response schema contains no permission, authorization, or confirmation fields; those values are recomputed locally. A state-changing proposal can be marked as requiring explicit confirmation even when a mock provider declares a lower permission level.

`CapabilitySelectionEngine` evaluates deterministic profiles for supported research, managed-browser, form, tracked-application, screen, memory, voice, and task-planning operations. Each candidate records eligibility, selected status or alternatives, required inputs and produced result types, provider state, processing location, network use, permission/confirmation metadata, missing prerequisites, and limitations. Selection uses only registry/tool objects and local settings; it does not call provider status APIs, inspect browser or desktop state, retrieve memory, or perform network operations. Provider states distinguish simulated providers, locally configured available providers, unavailable providers, and unverified metadata. “Available” reflects local configuration only, not a live health check.

Prerequisite matching is conservative and type-based. For example, research search results can satisfy a downstream source-comparison input, but they do not satisfy a managed-page input; an existing JARVIS-owned browser session is required for page inspection. Explicit provider preferences are preserved, and local-only constraints exclude network or external-processing candidates rather than silently switching providers. If a candidate needs missing information or a prerequisite, the decision reports that limitation and does not present the path as ready. Candidate profiles are intentionally finite: a registered capability without a matching deterministic suitability rule is not treated as a suitable substitute.

Proposed actions contain descriptive parameters and are not passed directly to providers. If the user later requests execution, the existing task planner and `PlanValidator` create and validate a task; `TaskEngine` and the shared `TaskExecutor` then enforce execution authorization and confirmation. There is no reasoning-engine shortcut around that path.

Form assistance remains manual-entry-only. Application status is restricted to JARVIS-tracked launches rather than arbitrary operating-system process enumeration. The reasoning layer does not grant permissions, create confirmations, submit forms, run JavaScript, or write persistent memory. Model requests exclude persistent memory, screenshots, webpage contents, browser-session details, and form drafts. Credential-like objective text is blocked from AI transmission. The system prompt treats the objective as untrusted data, requires an unchanged primary objective, and does not provide external content for instruction following.

## Configuration

| Setting | Default | Bound |
| --- | ---: | ---: |
| `REASONING_ENGINE_ENABLED` | `true` | Boolean |
| `REASONING_MODE` | `deterministic` | `deterministic`, `ai-assisted`, or `hybrid` |
| `REASONING_AI_ENABLED` | `false` | Boolean opt-in for model-assisted decomposition |
| `REASONING_MAX_SUBGOALS` | `8` | 1–16 |
| `REASONING_MAX_DEPENDENCY_DEPTH` | `4` | 1–8 |
| `REASONING_MAX_INPUT_LENGTH` | `4000` | 128–20,000 characters |
| `REASONING_TIMEOUT_SECONDS` | `2.0` | 0.05–10 seconds |
| `REASONING_AI_TIMEOUT_SECONDS` | `4.0` | 0.05–30 seconds, further bounded by `AI_TIMEOUT` |
| `REASONING_MAX_RESPONSE_SIZE_BYTES` | `16384` | 1,024–131,072 bytes |
| `REASONING_FALLBACK_TO_DETERMINISTIC` | `true` | Boolean |

The deterministic timeout is checked between local analysis phases. AI requests use the existing orchestrator with a per-request timeout and retries disabled; Python cannot forcibly terminate a provider thread that is already running after timeout.

## Deterministic versus AI-powered behavior

Objective recognition, deterministic decomposition, configuration checks, local permission checks, response validation, and proposal rendering are deterministic. In AI-assisted mode, only the candidate subgoals, assumptions, uncertainties, unsupported-action descriptions, and quoted user requirements originate from the model. The primary objective cannot be rewritten, capability IDs are allowlisted, and permissions are never accepted from model output. Mock-provider tests validate integration and safety behavior; they do not establish the quality of a live model's plans.

## Limitations

The deterministic pattern library is intentionally narrow. AI-assisted decomposition depends on provider quality and can still fail validation or return incomplete proposals; configured deterministic fallback handles provider and validation failures. Model timeout cancellation cannot forcibly stop a provider's already-running thread. No live-model quality or external-provider behavior is certified by the automated mock tests. Actual task completion and external effects remain outside the reasoning engine and require the established planning and authorization pipeline.

Capability selection is likewise an analysis aid, not proof that an operation will succeed. It does not actively test provider readiness, validate live browser/session state, inspect the current screen, enumerate arbitrary applications, or retrieve private memory. Some workflows still require user-provided references, explicit selection, or a separately authorized operation. A provider marked available from local metadata may still fail when an authorized task is later executed.

## Tests

Run focused tests:

```bash
python -m pytest tests/test_capability_selection_acceptance.py -q
python -m pytest tests/test_reasoning_engine.py tests/test_reasoning_acceptance.py tests/test_reasoning_ai_acceptance.py -q
```

Run the project suite and syntax compilation:

```bash
python -m pytest -q
python -m compileall -q app tests
```
