# Changelog

## Unreleased

- Added Harbor 0.25 support with reusable agent/provider configuration.
- Added artifact and whole-trial retention, archive, and restore to Harbor.
- Cached Harbor agent installations, including URSA, for Apptainer/Singularity.
- Added automatic HTTP/HTTPS allowlist proxying with optional host-side SOCKS5 for isolated Apptainer/Singularity runs.
- Added `URSA_HARBOR_BUILDER` to select the Harbor Dockerfile builder.
- Extended SOCKS proxying to all Harbor prebuild stages, with readiness waits for builds and runtime containers.
- Added verified download staging and package mirror settings for restricted Harbor builds.
- Honor runtime-specific temporary directories for Harbor writable overlays.
- Fixed proxy shutdown stalls, local service routing, and shared HTTP client state.
- Made invalid experience filenames and other tool inputs recoverable by agents.

## v0.18.1

Changes since `v0.18.0`:

### Model and agent reliability

- Fixed ChatAgent requests in shared TUI histories so every request is led by
  ChatAgent's current system prompt rather than inheriting another agent's prompt
  or running without one; persisted history remains unchanged (#425).
- Improved direct Anthropic compatibility by translating configured
  `max_completion_tokens` to `max_tokens` in both CLI and dashboard model
  initialization (#428).
- Added capability-gated native JSON-schema output for supported Anthropic
  models with conservative schemas, while preserving explicit method choices and
  the existing behavior for non-Anthropic, unknown, and custom-hosted models
  (#428).
- Restored DeepReview progress events by ensuring LangGraph can inject
  `RunnableConfig`, and made asynchronous agent shutdown cancel and await the
  store batch worker instead of leaving pending tasks behind (#428).
- Corrected the default image-generation model following deprecation of the
  previous default; callers can continue to override it (#429).

### Dashboard and environment runs

- Reconciled dashboard sessions with terminal or missing runs after a restart,
  preventing sessions from remaining stuck as running, replaying stale logs, or
  blocking cancellation and deletion (#428).
- Expanded the escape-first dashboard Markdown renderer with pipe tables,
  ordered and unordered nested lists, correct same-level list-type transitions,
  and horizontally scrollable wide tables (#428).
- Recorded each environment's effective workspace in run manifests and displayed
  that authoritative path in the run UI; existing dashboard runs can recover
  configured and default workspaces from their saved environment YAML (#435).
- Made Hypothesis Symposium and Hypothesis Orchestrator downstream agents share
  the hypothesizer's effective workspace instead of independently selecting a
  default workspace (#435).
- Replaced the session-list Refresh action with a New session action that opens
  the blank-session composer (#437).

### Acquisition and history features

- Added optional arXiv candidate reranking using local lexical scoring,
  embeddings, or an LLM, with separate fetch and result limits, abstract-aware
  ranking, automatic TUI embedding wiring, and fallback to arXiv ordering when
  reranking fails (#402).
- Improved arXiv query construction by applying field qualifiers to every term
  and preserving quoted phrases, reducing loosely matched results (#402).
- Added `ursa history --name <agent>` to export the message history of a named
  session as JSON, with optional group selection and accompanying documentation
  (#431).

### Maintenance and release infrastructure

- Added Linux CI branch coverage for `ursa` and `ursa_dashboard`, terminal/XML/HTML
  reports, artifact and Codecov uploads, and informational rather than blocking
  Codecov status checks (#424, #430).
- Updated Foundation Model tool typing and added the correctly spelled
  `max_concurrency` argument while retaining the former `max_concurency` spelling
  with a deprecation warning (#428).
- Improved experience-tool instructions to encourage linked, Wiki-style stored
  knowledge and clarified experience editing guidance (#432).
- Simplified release documentation deployment so stable version tags directly
  update the Mike `latest` alias without creating or force-updating a separate
  Git `latest` tag, and removed the elevated workflow permissions that process
  required (#436).

## v0.18.0

Changes since `v0.17.3`:

### New workflows and agent composition

- Added composable agent nodes and persistent composite-agent lifecycle support,
  including shared storage setup, async invocation, checkpoint isolation, and
  documentation for embedding agents inside larger LangGraph workflows (#209).
- Added the Think-Plan-Execute workflow and refactored Planning-Execution into a
  persistent composite agent, with reusable planning/execution and simulation-use
  workflow APIs (#209).
- Added two hypothesis research workflows: a static Hypothesis Symposium with
  specialist-per-hypothesis investigation, peer review, revision, synthesis, and
  live visualization; and a dynamic Hypothesis Orchestrator that creates and
  reuses persistent investigator agents at runtime (#209).
- Added shared workflow configuration for web and persisted RAG tools, stable
  investigator identities, read-only peer-workspace access during review, and
  dashboard entries for the hypothesis workflows (#209).

### Dashboard and onboarding

- Redesigned the dashboard around a cleaner session composer, sidebar, settings
  experience, workspace selection, environment-run visualization, responsive
  layouts, and guided welcome/onboarding tasks (#342).
- Added a secure editor for the normal URSA user config, inference-provider and
  model discovery, explicit configuration precedence, connection tests, and
  keyring-backed credential management. Dashboard model defaults now update the
  same config used by the TUI while preserving unrelated settings (#342).
- Expanded environment-run displays with clearer topology, delegation, phase,
  status, log, and artifact presentation, including live symposium progress
  (#342).
- Simplified the dashboard agent registry to emphasize the general chat,
  execution, composite planning, and hypothesis workflows instead of exposing
  internal/specialist and demo agents as equivalent top-level choices
  (#342, #419, #420).
- Fixed duplicate running-command cards in the TUI (#405).

### Cross-provider model switching and conversation persistence

- Added provider-portable message-history conversion for model switches: foreign
  reasoning/signature metadata is removed, visible text and tool calls are
  preserved, unsafe tool-call IDs are normalized, and OpenAI, Anthropic, Google,
  and compatible gateway histories can be replayed safely (#404).
- Added automatic fallback from the OpenAI Responses API to Chat Completions for
  partially compatible endpoints, with sticky endpoint/model routing,
  Responses-only parameter cleanup, reasoning-effort mapping, and portable image
  handling for tool results (#404).
- Prevented reasoning signatures, response metadata, and base64 images from being
  stringified into summarization prompts; fixed history-overwrite handling after
  sanitization and compaction (#404).
- Unnamed TUI sessions now use temporary persistent agents, so history survives
  model switches and is shared consistently across agent types; temporary agents
  are cleaned up on normal exit and `ursa delete-agent --name 'pattern*'` supports
  wildcard cleanup after interrupted sessions (#404).
- Removed duplicated cross-agent handoff text when both agents already share the
  persisted message history, prevented stale cached messages from resurrecting
  summarized history, and made error rendering safe from Textual markup parsing
  (#404).
- Agent instances now generate unique default thread IDs instead of sharing one
  global constant, with persistence tests updated accordingly (#335, #401).

### Agent and environment reliability

- Bounded ExecutionAgent review/executor ping-pong at three rejected reviews
  without intervening tool execution; the agent now reports incomplete work
  honestly, resets the bound after tool progress or a new invocation, and updates
  compacted recap history through the correct messages channel (#414).
- Made recap instructions call-local while retaining recap responses, and added
  explicit phase-ending instructions to symposium work, review, revision, and
  synthesis prompts so stale review/recap restrictions do not leak into later
  phases (#414).
- Fixed named environment members inheriting LangGraph's default recursion limit
  of 25: absent an explicit caller override, member graphs now retain URSA's own
  configured recursion limit (#418).
- Improved simulator, planner, hypothesizer, LAMMPS, and composite workflow
  behavior and tests as part of the agent-composition work (#209).

### Skills, filesystem boundaries, and sandboxing

- Added Agent Skills support: URSA discovers validated `SKILL.md` files from
  `<cwd>/.ursa/skills` and `URSA_SKILLS_PATH`, adds a skill catalog to the chat
  system prompt, and documents skill locations for agent use (#392).
- Added workspace containment to `read_file`, with explicit
  `URSA_ALLOW_UNSAFE_READS` opt-out, while permitting resolved skill roots;
  multiple platform-separated skill paths, symlinked roots, and local skill
  directories now use one shared discovery/authorization implementation
  (#395, #409, #410, #413).
- Applied the same containment rules to image reads and the existing write-code
  boundary to downloads, rejecting relative traversal, absolute outside paths,
  and symlink escapes unless the corresponding unsafe override is enabled
  (#413).
- Added command sandbox backends using bubblewrap on Linux and sandbox-exec on
  macOS, with configurable network access and extra writable paths; unsupported
  or unavailable sandbox setups now provide clearer opt-out guidance (#403).
- Made command timeouts configurable through `URSA_COMMAND_TIMEOUT_SECONDS` and
  kill the complete unsandboxed/macOS process group on timeout so child processes
  do not continue consuming resources (#396, #413).
- Made sandbox command output tolerate invalid UTF-8 using replacement decoding,
  returned tool failures to agents instead of aborting their graph runs, and
  prevented failed experience-file reads from being overwritten on append
  (#411).

### Startup, setup, and installation

- Reduced CLI/TUI startup time by roughly 10x through deferred imports and agent
  initialization, lightweight optional-extra detection, lazy MCP/tool loading,
  and streamlined runtime/configuration setup (#406).
- Improved MCP boundaries and optional dependency handling, added a one-shot CLI
  path, and unlocked configured keyring credentials once before TUI startup
  (#406).
- Improved the setup wizard so newly entered provider credentials automatically
  select secure keyring storage, and made provider health probes use URSA's
  truststore-aware HTTP clients (#417).
- Fixed the Windows installer, strengthened both shell and PowerShell installers,
  and added CI coverage that executes the installers; corrected related install
  commands and documentation (#394, #415, #416).

### Documentation, security, and maintenance

- Added documentation for agent-node composition, Planning-Execution workflows,
  workflow APIs, skills, sandbox configuration, command timeouts, and updated
  examples that load the normal user configuration stack (#209, #397, #403,
  #410).
- Expanded `SECURITY.md` with vulnerability-reporting guidance (#398).
- Added `packaging` as an explicit runtime dependency and continued Windows and
  optional-dependency test hardening (#406).

## v0.17.3

Changes since `v0.17.2`:

### Installation, setup, and diagnostics

- Added pipe-friendly `install.sh` and `install.ps1` installers that bootstrap
  `uv`, install `ursa-ai`, and launch a railroaded `ursa self setup` Textual
  wizard for validated inference providers, model selection, keyring-backed
  secrets, and connection-tested optional MCP servers (#379).
- Added `ursa self doctor`, an extensible health-check command covering
  configuration, inference providers, LLM and embedding models, secrets, and
  MCP servers, with install-integrity checks and no concurrent keyring
  prompts (#378).
- Added a file-backed keyring fallback so secrets stay available when no OS
  credential store is present, using locked JSON storage for safe concurrent
  access (#377).

### Context management and agent reliability

- Context summarization now triggers at 70% of each model's actual context
  window instead of a fixed token count, resolved from local model metadata
  without endpoint requests; `tokens_before_summarize` remains as the
  fallback when the model limit is unknown (#389).
- Fixed summarization crashing with an `AttributeError` for agents without a
  `tool_llm` (such as BasicChatAgent and PromptingAgent) once a conversation
  crossed the summarization threshold; `tool_llm` is still preferred when an
  agent has one (#295, #376).
- Fixed history sanitization dropping the leading system prompt from a
  conversation's first request when no model reply exists yet (#373).
- Updated execution and planning prompts for current models and capabilities
  (#390).

### Agents and examples

- Promoted the SimulatorAgent out of the experimental folder into the main
  agents package (#381).
- Added an optional SerpBase Google Search engine for the WebSearchAgent via
  the `SERPBASE_API_KEY` environment variable, with transparent fallback to
  DuckDuckGo when the key is unset or the API call fails, and restored the
  required `_id` and `_citation` methods (#323).
- Fixed the Simulation Agent import used by the JOSS examples (#354, #366).
- Corrected shear constants and alloy composition in the LAMMPS elastic
  template example (#367).

### Platform and test reliability

- Fixed URSA crashing when captured stdout or stderr contains non-UTF-8
  characters (#384).
- Reworked flaky TUI tests with semantic synchronization and split the
  slash-picker interaction coverage (#362); added a regression test for the
  Ollama port issue (#361).

### Documentation, licensing, and community

- Documented file access, command screening, and timeout behavior for
  sandboxed command execution (#359, #370).
- Corrected the ExecutionAgent workspace documentation and example (#353,
  #368).
- Updated the community guidelines and installation documentation (#358,
  #369).
- Added CI checking that documentation links work, and restored the missing
  `risk_buydown` example data files (#365).
- Added the copyright notice to the LICENSE (#363, #371).
- Aligned the pyproject author list with the JOSS paper (#382).

## v0.17.2

Changes since `v0.17.1`:

### New environment: Agent Elo

- Added Agent Elo, URSA's evolutionary competition environment: multiple agents
  work independently on the same task, are randomly paired each generation, and
  compete head-to-head; an LLM judge compares completed and timed-out competitors
  against the task's evaluation criteria to pick a winner or a draw, and Elo
  ratings track the standings (#321).
- Losing competitors leave the active population while survivors produce
  descendants that inherit their parent's files and persistent state, so
  solutions are developed and refined over successive generations (#321).
- Added validated `AgentEloConfig` configuration covering population size,
  unique member names, automatically managed member workspaces, and persistent
  agent identities, along with a runnable example project under
  `examples/environments/agent_elo` and documentation in
  `docs/environments/agent-elo.md` (#321).
- Dashboard environment runs now support Agent Elo end to end, including run
  management, the run UI, and worker wiring (#321).

### Configuration and security

- Fixed and hardened layered configuration merging: higher-priority layers no
  longer clobber or incorrectly promote lower-priority defaults, optional models
  can be completed across layers, and invalid or secret-valued overrides from
  higher-priority sources are rejected instead of silently inherited (#352).
- Switching a model between the `base_url` and `inference_provider` endpoint
  styles now cleanly supersedes the other style without turning the internal
  null into an explicit model override, and merged configurations no longer
  alias mutable inputs (#352).
- The default group can now have an endpoint allowlist: previously the default
  group always permitted every endpoint; it now follows a persisted group policy
  when one is configured and remains unrestricted when none is, with the
  configured policy validated like any other group's (#350).
- `ursa groups update` now supports persisting a policy for the otherwise
  implicit default group by creating its directories on demand (#350).

## v0.17.1

Changes since `v0.17.0`:

### Agents and tool reliability

- Hardened message-history preparation and summarization for broader provider
  compatibility: URSA now removes invalid mid-history system messages, orphaned
  tool results, and crashed-step prompt tails before model calls; keeps the
  system prompt first; and summarizes older tool-call transcripts as plain text
  instead of sending provider-invalid tool-call slices (#339).
- Fixed unregistered typed state declarations for Materials Project, RAG, and
  recall agents so state registration warnings/errors reflect real issues
  instead of agent implementation mismatches (#341).
- Added an async implementation for persisted RAG tools, skipped empty RAG
  progress bars, and installed a thread-only `tqdm` lock in the TUI path to avoid
  Textual stderr/resource-tracker `bad value(s) in fds_to_keep` failures and
  follow-on deadlocks during RAG use (#330, #337).
- Made `URSA_SAFETY_LEVEL=none` and `URSA_SAFETY_LEVEL=yolo` bypass the command
  safety LLM check entirely; the previous permissive prompt behavior is now the
  `trusted` safety level (#343).
- Closed async SQLite resources more completely by joining their worker threads,
  preventing lingering non-daemon threads from blocking shutdown (#339).

### Dashboard

- Returned HTTP 400 responses for invalid named-agent inputs and added matching
  browser-side validation/alerts for creating, saving, copying, and deleting
  named agents (#322).
- Added dashboard `--use-web` / `URSA_DASHBOARD_USE_WEB` support so
  dashboard-created agents, including Deep Review, can opt in to web, arXiv, and
  OSTI tools consistently with the CLI (#334).
- Fixed dashboard environment credential handling so safe secret references such
  as `api_key: {env: ...}` are accepted while literal API keys remain rejected in
  persisted or worker configuration (#327, #346).
- Initialized dashboard worker OpenAI chat and embedding clients with URSA's
  explicit HTTPX/truststore clients to avoid connection errors seen by some
  users on OpenAI endpoints (#346).

### Configuration, TUI, and inference providers

- Corrected chat and embedding model parsing so only known provider prefixes are
  split from `provider:model` strings, colon-containing model names are
  preserved, and users get clearer provider-inference errors with supported
  provider hints (#337).
- Fixed layered configuration merging for model settings, including sparse
  overrides, nested model objects, and the precedence between `base_url` and
  `inference_provider` (#337).
- Improved inference-provider validation errors by listing known models for a
  provider and separating endpoint/credential guidance from the underlying
  validation failure (#337).
- Fixed TUI prompt scrolling after multi-line edits and formatted total token
  counts with thousands separators (#337).

### Image handling and provider compatibility

- Converted SVG files passed to `read_image_tool` into PNG image payloads while
  preserving the original filename as a separate text block (#329).
- Stopped placing local workspace paths in `ImageContentBlock.file_id`, which is
  reserved for provider-side file references and could break providers such as
  Gemini that prioritize `file_id` over embedded image bytes (#340).

### Dependencies, documentation, and maintenance

- Capped `aiosqlite` below 0.22 pending upstream compatibility (#344),
  relaxed `langchain-mcp-adapters` to the 0.2 series, allowed `justext` 3.0.1
  through the 3.x series, and updated `uv.lock` accordingly.
- Updated docs and examples for dashboard web-tool opt-in and fixed several
  documentation typos (#333, #334).
- Updated the Ruff workflow to run the current lint-check target (#337).

## v0.17.0

Changes since `v0.16.4`:

### Terminal UI (TUI)

- Replaced the Rich REPL with a new Textual terminal application, split into
  focused modules with per-event "cards" for source code, command output,
  files, diffs, plans, tools, search, and agent/artifact activity. Added an
  expandable exception card, an explicit `exit` command, theming, a growing
  multi-line prompt, runtime hardening, and randomized startup tips with
  platform-aware keymaps (#315).
- Surfaced persistent named-agent sessions and agent routing directly in the
  TUI, and marked each user turn in the scrollback so prompts stay visible
  between agent output blocks (#311, #315).
- Hardened TUI teardown so a Mount dispatch racing app shutdown can no longer
  crash the app, and stabilized the associated timing tests (#324).

### Configuration and inference providers

- Added layered CLI configuration with XDG-based overrides and reusable,
  provider-aware inference-provider definitions, so models can be declared once
  and shared across agents and environments (#314).
- Added external secret references resolved from the OS credential store,
  including support for injecting secrets into MCP request headers (#314).
- Expanded the `print_config` command and hardened configuration resolution and
  source merging, with correct XDG config paths on Windows (#314).

### CLI

- Added an `ursa self` command to inspect and manage a `uv tool` installation,
  with `status`, `update` (preserving the install recipe), and `modify`
  (extras, extra packages, exact version, or Git ref) subcommands (#325).
- Added the running URSA version to the startup banner (#307).
- Reported missing/invalid API keys and model-initialization errors cleanly,
  without a traceback, for OpenAI and non-OpenAI endpoints (#302).

### Agents

- Made the acquisition agents concurrent (async search, materialization, and
  cached-item loading) and registered their typed graph state; added a
  `build_config` helper and `SourceTask`/`ProcessedSource` structures (#314,
  #315).
- Added an `UnregisteredAgentStateWarning` that flags `BaseAgent` subclasses
  declaring a typed state they never register (#297).
- Landed context summaries as framed human-role messages so a summarized
  history never ends on an assistant summary, keeping message sequences
  provider-valid (#309).
- Kept deep-review role/phase prompts out of the persisted message channel,
  ensured each debate phase leads with its own role prompt, and propagated
  phase model failures immediately instead of swallowing them (#308).
- Fixed `print_visited_sites` to return only the visited-sites update, so
  deep-review outputs report exactly one entry per real iteration (#313).
- Added cross-agent regression coverage pinning provider-valid message
  sequences across agents (#297).

### Observability

- Repaired the OpenTelemetry OTLP/HTTP export path (Tier 1 of #259): each export
  builds a private, per-call tracer provider (shut down in-call) that never
  touches the global provider, emits a real-time root span plus one GenAI
  semantic-convention child span per LLM call, and returns a structured,
  truthfully reported result. Endpoint resolution follows a documented
  precedence (parameter, field, then `OTEL_EXPORTER_OTLP_*` env vars); headers
  accept a mapping or an env-style string; a missing `otel` extra now warns with
  an install hint; and the inert `otel_metrics` constructor argument is
  deprecated (#305).
- Captured reasoning and cached-token counts from all usage carriers
  (langchain `usage_metadata` details, raw OpenAI Responses/Anthropic shapes,
  service-tier-prefixed keys) without double-counting (#316).
- Recorded error samples when `on_llm_error` has no matching start, so failed
  LLM calls are no longer silently dropped from the per-LLM metrics (#293).
- Emitted arXiv and web search progress events asynchronously via `aemit`
  (#320).

### Dashboard

- Gave the dashboard chat visible failure feedback so pre-run send errors name
  the real problem instead of silently orphaning the user's message (#301,
  #306).

### Documentation and maintenance

- Reorganized and expanded the getting-started, configuration (files/env,
  models, secrets, MCP), CLI/TUI, and reference (OTel, CLI) documentation; added
  a filterable example catalog with per-example READMEs and runnable project
  scaffolding; and added versioned-docs build hooks (#314, #315, #318, #320).
- Migrated packaged TUI stylesheets into the distribution, bumped `rich`,
  `langchain-mcp-adapters`, `textual`, and `keyring` dependencies, narrowed the
  `otel` extra to the OTLP/HTTP exporter, and added `hypothesis` to the dev
  group (#314, #315, #305).

## v0.16.4

Changes since `v0.16.3`:

### Agents and CLI

- Expanded the LAMMPS agent with user-supplied potentials, input templates and
  structure data, GPU launch support, potential-selection-only mode, automatic
  result summarization, improved repair history, and structured progress events
  (#277).
- Added richer default CLI logging with MIME-aware rendering for source code,
  command output, diffs, plans, and tool/agent progress. Fixed artifact
  rendering for named agents (#278, #288).
- Fixed PlanningAgent state and message accumulation, and simplified its
  review/revision flow to avoid invalid model message sequences (#285, #286).
- Added `--config` support to `ursa mcp-server` (#275).

### Dashboard

- Added secure API-key management using the operating-system credential store,
  while retaining environment-variable and keyless configuration options
  (#275).
- Added dashboard launching, monitoring, continuation, and cancellation of agent
  teams and symposia (#280).
- New sessions now require an explicit persistent or temporary workspace instead
  of receiving a hidden default workspace; legacy session workspaces remain
  recoverable (#282).
- Refined dashboard layout, controls, settings, and model-provider handling
  (#275, #276).

### Persistence

- Unnamed CLI sessions are now ephemeral and no longer create checkpoint
  databases. Named sessions remain persistent, with a migration warning for
  legacy workspace checkpoints (#279, #287).
- Persistent-agent SQLite databases now prune obsolete checkpoint history after
  successful runs, substantially reducing long-running storage growth (#286).

### Documentation and maintenance

- Reorganized and expanded the agent, logging, API, environment, persistence,
  installation, and tutorial documentation (#278).
- Added versioned documentation publishing and updated MCP server guidance
  (#281).
