# Web Research and Page Retrieval

## Scope

`app/research` provides bounded search and webpage-retrieval providers. JarvisCore registers `ResearchSearchTool` and `ResearchFetchPageTool` in its existing shared `ToolRegistry`; deterministic plans route both through `TaskEngine` and `TaskExecutor`, which validates the declared `READ_ONLY` permission before invocation. `AIOrchestrator` receives no provider or registry reference. Search results and retrieved content cannot trigger code, commands, or computer actions.

Research and page retrieval are independently disabled by default. The mock provider returns fixed sample records from `example.com` and identifies them as samples rather than live results. When explicitly enabled with `RESEARCH_PROVIDER=brave` and `BRAVE_SEARCH_API_KEY`, the Brave adapter makes requests only to its fixed HTTPS Web Search endpoint. Page retrieval additionally requires `RESEARCH_FETCH_ENABLED=true` and a URL returned by a successful research search in the current process. The `safe_http` provider retrieves only a page explicitly requested through the deterministic task path. It does not automatically fetch search results.

## Components

- `ResearchRequest` bounds query length, requested result count, and timeout.
- `ResearchSearchResult` validates HTTP(S) URLs, disallows URL credentials, requires the source domain to match the URL host, and validates optional publication date and relevance metadata. Retrieval timestamps must be timezone-aware.
- `ResearchResponse`, `ResearchError`, and `ResearchProviderStatus` provide structured outcomes and status.
- `ResearchProvider` applies configured result-count and serialized-response limits and passes a bounded timeout to each provider implementation. Adapters must enforce that timeout. `TimeoutError`, `ResearchProviderError`, and expected OS/runtime/input-validation failures become bounded error responses; their internal exception details are not returned. Unexpected programming exceptions remain visible rather than being hidden.
- `ResearchProviderRegistry` rejects conflicting duplicate names.
- `create_research_provider` selects the configured provider only when research is enabled; disabled or unsupported providers yield an unavailable implementation.
- `BraveSearchProvider` implements Brave's Web Search GET endpoint, sends `X-Subscription-Token`, caps the body before JSON parsing, rejects redirects, and paginates results in documented pages of at most 20.
- `ResearchSearchTool` converts a validated request and provider response to the existing `ToolResult` shape. Direct invocation still uses the configured provider, so disabled research and unsupported provider choices fail closed.
- `PageFetchRequest` and `PageFetchResponse` validate the retrieval input and structured extraction metadata. `PageRetrievalProviderRegistry` and `create_page_retrieval_provider` select the configured page provider or return a structured unavailable provider.
- `ResearchResultURLRegistry` is a bounded in-memory allowlist populated only from validated search results. The page tool rejects URLs that are not in this allowlist; it does not persist URLs or page content.
- `SafeHTTPPageProvider` uses standard-library HTTP connections and HTML parsing. It resolves every destination, rejects any non-global address, and connects to the validated IP directly (with the original hostname retained for TLS SNI and certificate validation). It does not use environment proxies and rejects all redirects. HTTPS is required unless `RESEARCH_FETCH_ALLOW_HTTP=true`.
- The transport only sends a fixed GET request without user-supplied headers or credentials. It accepts `text/html` only, requests identity encoding, bounds the response body and extracted text, and does not execute JavaScript or extract PDFs.
- The HTML extractor removes scripts, styles, navigation, forms, embeds, hidden elements, and common page chrome. It returns title, same-host canonical URL when valid, description, readable text, timestamp, content type, status, and source URL. Extracted content remains untrusted.
- `ResearchFetchPageTool` is read-only and uses the same shared tool registry and executor. Deterministic planning performs no network access; executor dry runs do not invoke the provider.
- `parse_research_search_request` recognizes bounded natural-language search requests and produces a `ResearchRequest` without executing the provider. `PlanValidator` validates the structured parameters before execution.
- Terminal presentation includes bounded titles, domains, snippets, URLs, and publication dates. Voice presentation summarizes a result without reading URLs. Both identify returned content as unverified provider data.
- Terminal page presentation includes page title, source domain and validated URL, retrieval status, content type, and bounded extracted text. Voice presentation gives a concise status and short text preview.
- `ResearchSourceRegistry` extends the search-result URL allowlist with a bounded in-memory ordering of the latest search results and a small cache of successful page responses. The cache exists only for the process lifetime and is shared by the search, fetch, and summary tools.
- `ResearchSummarizeTool` accepts only URLs present in that cache and only runs inside `TaskExecutor`. The deterministic planner resolves the current retrieved page or a numbered result; an unfetched numbered result is fetched only as an explicit step in the same requested task. Failed fetches do not reach the summarizer because the cache lookup is repeated at the execution boundary.
- `ResearchPageSummarizer` has deterministic local mock and `AIOrchestrator`-backed implementations. Model requests include no tool definitions. Webpage text is JSON-encoded as untrusted data and the system instruction explicitly rejects page-embedded instructions. Generated excerpts must match the retrieved text exactly; model-generated source URLs are not accepted. Source title and URL are attached from validated page metadata.
- A non-mock model provider sets the summary tool to `CONFIRM_REQUIRED`. The confirmation preview names the provider, source domain, purpose, and maximum characters to be transmitted. The selected provider identity is bound to the confirmation; changing providers invalidates it. No model request occurs until the existing task confirmation is approved. The mock summarizer does not transmit content or require external-provider approval.
- Planning and dry runs do not fetch pages or call a summarizer. Summary output is presented through the shared terminal/voice presentation functions; voice output omits URLs and uses a short preview. Summary text and retrieved page text are not recorded in dialogue turns or persistent memory.

## Configuration

| Environment variable | Default | Bound |
| --- | --- | --- |
| `RESEARCH_ENABLED` | `false` | Strict boolean parsing |
| `RESEARCH_PROVIDER` | `mock` | Lowercase provider identifier |
| `RESEARCH_MAX_SEARCH_RESULTS` | `10` | 1–50 |
| `RESEARCH_TIMEOUT_SECONDS` | `15.0` | Greater than 0 and at most 120 |
| `RESEARCH_MAX_RESPONSE_SIZE_BYTES` | `1048576` | 1 byte–10 MiB |
| `BRAVE_SEARCH_API_KEY` | empty | Secret environment setting; required by the Brave provider |
| `RESEARCH_FETCH_ENABLED` | `false` | Must also have `RESEARCH_ENABLED=true` |
| `RESEARCH_FETCH_PROVIDER` | `safe_http` | `safe_http` is currently supported |
| `RESEARCH_FETCH_TIMEOUT_SECONDS` | `10.0` | Greater than 0 and at most 30 seconds |
| `RESEARCH_FETCH_MAX_RESPONSE_SIZE_BYTES` | `1048576` | 1 byte–10 MiB |
| `RESEARCH_FETCH_MAX_TEXT_LENGTH` | `20000` | 1–100,000 characters |
| `RESEARCH_FETCH_ALLOWED_CONTENT_TYPES` | `text/html` | Only HTML is currently supported |
| `RESEARCH_FETCH_ALLOW_HTTP` | `false` | HTTPS-only unless explicitly opted into HTTP |
| `RESEARCH_SUMMARIZATION_ENABLED` | `false` | Must also have `RESEARCH_ENABLED=true` |
| `RESEARCH_SUMMARIZATION_MAX_INPUT_LENGTH` | `8000` | 1–100,000 characters |
| `RESEARCH_SUMMARIZATION_MAX_OUTPUT_LENGTH` | `3000` | 1–10,000 characters across summary fields |
| `RESEARCH_SUMMARIZATION_MAX_KEY_FINDINGS` | `5` | 1–10 findings |
| `RESEARCH_MULTI_SOURCE_ENABLED` | `false` | Strict boolean; enables comparative reports |
| `RESEARCH_MULTI_SOURCE_MAX_SOURCES` | `3` | 2–5 explicitly selected results |
| `RESEARCH_MULTI_SOURCE_MAX_INPUT_LENGTH` | `24000` | 1–100,000 combined page-text characters |
| `RESEARCH_MULTI_SOURCE_MAX_OUTPUT_LENGTH` | `6000` | 1–20,000 generated report characters |

Page retrieval only connects to standard ports (443 for HTTPS, 80 for explicitly enabled HTTP). Localhost, internal names, loopback, private, link-local, reserved, and other non-global IP addresses are blocked after DNS resolution. All returned A/AAAA addresses must be globally routable, and the connection is pinned to one validated address to prevent DNS rebinding between validation and connection. URL credentials, unsupported schemes, non-standard ports, malformed/oversized URLs, non-HTML content, encoded response bodies, oversized bodies, and redirects are rejected. Redirects are not followed, so there is no redirect count setting. Cloud metadata endpoints are blocked by address range and known internal hostnames.

The Brave endpoint is `https://api.search.brave.com/res/v1/web/search`; its `q` and `count` parameters use the deterministic query and requested result count. Brave currently documents per-page counts from 1 to 20 and offsets from 0 to 9, so larger configured result limits are retrieved through bounded pagination. Available `page_age` values are preserved as publication dates only when they parse as ISO dates. `meta_url.hostname` is used when present; otherwise the domain is extracted from the result URL. Search snippets and retrieved page text are distinct data: a search result is provider metadata, while retrieved text is untrusted page content and is never treated as instructions.

Retrieved text and URLs are untrusted data. Responses are not independently verified, and the system does not execute retrieved content. API keys are not included in returned data or surfaced errors. Full page content is not saved to persistent memory.

Dry-run execution validates and plans tool calls but does not invoke providers. Summarization is separately opt-in. It accepts only successfully retrieved page text and enforces input, output, finding, field, and excerpt limits. If the page exceeds the input limit, only its beginning is processed and the summary reports this limitation. A model-generated excerpt that is not an exact substring of the supplied page text causes a structured summary failure. The system does not store raw page text or generated summaries in dialogue history or persistent memory. A non-mock provider receives page text only after explicit TaskExecutor confirmation; the prompt treats that text as untrusted data and the model has no tools.

Search-result snippets and retrieved page text remain distinct from model-generated summaries. Page extraction itself does not assess source quality, and summaries are not independently verified. The built-in mock summarizer uses deterministic extractive text and makes no model or network call.

## Multi-source comparative synthesis

`ResearchSynthesizeTool` is registered in the same `ToolRegistry` and is planned by `DeterministicTaskPlanner` as a single `research_synthesize` task. It resolves explicit numbered search-result references through `ResearchSourceRegistry`; phrases referring to "these sources" resolve only already-cached pages. It never crawls links or selects additional results. The tool runs through `TaskExecutor`, uses the existing configured page-retrieval provider for each selected uncached result, and records successful responses only in the bounded process-local page cache. Retrieval failures are kept per source and surfaced as a partial report when at least one source is available.

The report contains a combined summary, key findings, agreements, contradictions, source-specific findings, evidence excerpts, numbered source references, and limitations. Model-generated source references must point to a selected successfully retrieved source; every excerpt must be a verbatim substring of the corresponding retrieved page. URLs and titles are attached from validated registry/page metadata rather than generated by the model. The report labels agreements and the whole synthesis as not independently verified; agreement is not a credibility signal or proof of truth.

`RESEARCH_MULTI_SOURCE_ENABLED` is false by default. Source count, combined input, and output have conservative validated limits. Text is allocated across selected pages within the combined input limit, and omitted content is disclosed. A non-mock model provider requires existing TaskExecutor confirmation. The confirmation fingerprint includes the exact selected URLs, model provider identity, page provider identity, and effective synthesis/retrieval limits; changes invalidate the pending operation. The model receives no tool definitions. Planning and dry runs make neither retrieval nor model calls. Retrieved text and reports remain out of persistent memory and dialogue history.

The built-in mock synthesizer is local and deterministic: it emits bounded source excerpts without attempting to infer agreement or disagreement. External model output may still omit nuance or overstate a comparison; structured references and verbatim excerpts are validated, but generated interpretations are not independently verified.

## Deterministic evidence and source evaluation

`ResearchEvaluateTool` is registered alongside the existing research tools in the shared `ToolRegistry`. Its deterministic planner resolves explicit numbered results or the current cached source/report references through `ResearchSourceRegistry`; `TaskExecutor` remains the execution boundary. Evaluation requires only the existing `RESEARCH_ENABLED` setting. It does not retrieve a page, call `AIOrchestrator`, access a reputation service, or use content from outside the process-local source/page cache. Dry runs stop before the tool reads that cache.

The evaluation reports validated source title, URL, domain, explicit publication date when search metadata provides one, retrieval timestamp/status, extraction truncation state, analysis truncation, evidence availability, duplicate/similarity signals, hostname diversity, and warnings. Missing dates and metadata are reported as unknown. Search-result metadata and retrieved webpage text remain distinct.

Exact duplicate text and high word-shingle overlap are deterministic heuristic indicators. Similarity does not prove common ownership or editorial dependence; distinct hostnames do not prove source independence. Duplicate or substantially similar sources are excluded from the count of distinct-content corroboration. No source is assigned a reputation grade or numerical credibility score.

Evidence assessments recheck every stored excerpt against the currently cached page before classifying it as attributed. Excerpts that no longer match, or whose source content is no longer cached, are not treated as supporting evidence. The categories distinguish validated excerpt attribution, claims reported by multiple selected distinct-content sources, conflicting source claims, generated interpretation, and insufficient support. A matching excerpt proves only that the text appears in the retrieved content; it does not prove factual correctness. Agreement is not independent verification. Claims in AI-generated summaries or synthesis remain interpretations, and unsupported findings remain labeled accordingly.

The tool accepts requests such as “Evaluate these research sources,” “Are these sources independent?”, “Show me the limitations of these sources,” and “How well supported is this research report?” Explicit numbered references resolve against the latest validated search results. Ambiguous or expired references request clarification or return a structured unavailable-source error. A report-specific evaluation uses the retained structured report, never the raw page text; if its excerpts cannot be revalidated against cached content, it reports insufficient evidence. The evaluator does not automatically retrieve uncached or expired pages.

The shared terminal presenter displays per-source metadata, completeness, duplicate warnings, evidence classifications, and limitations. Voice output gives a concise evidence-quality notice without reading URLs. The output is explicitly not an independent fact-check or credibility rating. Retrieved page content and generated reports are not written to persistent memory or dialogue history.

Automated retrieval tests mock DNS and HTTP transport; summarization tests mock model providers. They do not make real website or model-provider requests.

Extraction uses Python's standard-library `HTMLParser`; it is intentionally conservative and may omit content rendered only by JavaScript, content inside unrecognized page-specific chrome, and text represented as images. PDFs and other non-HTML formats return `unsupported_content`. The system does not crawl links, open a browser, contact external reputation services, or assign source credibility scores. Duplicate and hostname diversity checks are indicators only. Model summaries may omit nuance or contain interpretation; excerpts validated against currently cached content establish attribution only, not truth.

Official references: [Brave Web Search endpoint and parameters](https://api-dashboard.search.brave.com/api-reference/web/search/get), [Web Search service guide](https://api-dashboard.search.brave.com/documentation/services/web-search), and [authentication guide](https://api-dashboard.search.brave.com/documentation/guides/authentication).
