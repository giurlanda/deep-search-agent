"""Factory for the deep search agent.

:func:`create_deep_search_agent` wires together the multi-agent deep-search
architecture on top of ``deepagents``:

- **Orchestrator** = the main deep agent, instructed to decompose the query,
  delegate to sub-agents, and synthesize a cited answer.
- **Specialized sub-agents** = ``perspective-agent`` (multi-angle topic
  exploration before decomposition, enabled by default), ``search-agent``
  (SearxNG + optional extra search tools), ``fetch-agent`` (trafilatura +
  pypdf), and ``fact-check-agent``; callers can add more via ``subagents``.
- **Shared scratchpad** = deepagents' filesystem (pluggable ``backend``),
  where every sub-agent writes ``/findings/<source-slug>.md`` files with
  provenance.
- **Planning** = ``TodoListMiddleware``, re-attached to the orchestrator and to
  every built-in sub-agent (``deepagents`` dropped it from its default stack in
  0.7.0) so the ``write_todos`` tool the orchestrator prompt plans with exists;
  opt out with ``enable_todo_planning=False``.
- **Evaluator/critic loop** = ``DeepSearchRubricMiddleware`` (a thin subclass
  of deepagents' beta ``RubricMiddleware`` that grades the final answer in
  full), which grades the final answer against a rubric and re-runs the
  orchestrator up to ``max_research_cycles`` times; the default deep-search
  rubric is auto-injected unless the caller provides one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.agents.middleware import TodoListMiddleware

from deep_search_agent.metrics import (
    _OrchestratorMetricsMiddleware,
    _SubagentMetricsMiddleware,
)
from deep_search_agent.middleware import (
    DeepSearchRubricMiddleware,
    DefaultRubricMiddleware,
    SearchBudgetResetMiddleware,
)
from deep_search_agent.prompts import (
    DEEP_SEARCH_RUBRIC,
    ORCHESTRATOR_PROMPT_TEMPLATE,
    PERSPECTIVE_DECOMPOSE_HINT,
    PERSPECTIVE_STEP_BLOCK,
    TODO_PLANNING_HINT,
)
from deep_search_agent.subagents import (
    FACT_CHECK_AGENT_NAME,
    FETCH_AGENT_NAME,
    PERSPECTIVE_AGENT_NAME,
    SEARCH_AGENT_NAME,
    build_fact_check_subagent,
    build_fetch_subagent,
    build_perspective_subagent,
    build_search_subagent,
)
from deep_search_agent.tools import create_fetch_url_tool, create_searxng_search_tool
from deep_search_agent.tools.search import DEFAULT_SEARXNG_BASE_URL, SearchBudget

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from deepagents.backends.protocol import BackendProtocol
    from deepagents.middleware.rubric import RubricEvaluation
    from langchain.agents.middleware.types import AgentMiddleware
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import SystemMessage
    from langchain_core.tools import BaseTool
    from langgraph.graph.state import CompiledStateGraph

    from deep_search_agent.metrics import SessionMetrics


def _validate_positive(name: str, value: int) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive integer."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)


def _validate_positive_number(name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        msg = f"{name} must be a positive number, got {value!r}"
        raise ValueError(msg)


def _needs_todo_middleware(
    *, enabled: bool, existing: Sequence[AgentMiddleware]
) -> bool:
    """Whether our own ``TodoListMiddleware`` still has to be injected.

    ``deepagents`` merges caller-supplied middleware into its stack by
    ``.name``, so two entries whose names differ — ours and a caller's
    ``TodoListMiddleware`` subclass — would both survive and bind ``write_todos``
    twice. Matching on the class instead of the name catches subclasses too.

    Args:
        enabled: Value of ``enable_todo_planning``.
        existing: Caller-supplied middleware for the stack being built.

    Returns:
        ``True`` when planning is enabled and ``existing`` carries no
        ``TodoListMiddleware`` of its own.
    """
    return enabled and not any(isinstance(mw, TodoListMiddleware) for mw in existing)


def create_deep_search_agent(
    *,
    model: str | BaseChatModel,
    max_research_cycles: int = 3,
    max_query_variants: int = 3,
    max_search_results_per_query: int = 5,
    max_urls_to_scrape_per_cycle: int = 3,
    searxng_base_url: str = DEFAULT_SEARXNG_BASE_URL,
    searxng_engines: Sequence[str] | None = None,
    searxng_rate_limit: float | None = None,
    searxng_budget: int | None = None,
    request_timeout: float = 15.0,
    max_content_chars_per_page: int = 20_000,
    enable_js_render_fallback: bool = False,
    js_render_timeout: float = 30.0,
    search_tools: Sequence[BaseTool] | None = None,
    enable_perspectives: bool = True,
    enable_todo_planning: bool = True,
    rubric: str | None = None,
    auto_rubric: bool = True,
    on_evaluation: Callable[[RubricEvaluation], None] | None = None,
    system_prompt: str | SystemMessage | None = None,
    middleware: Sequence[AgentMiddleware] = (),
    subagents_middleware: Sequence[AgentMiddleware] = (),
    subagents: Sequence[Any] | None = None,
    backend: BackendProtocol | None = None,
    metrics: SessionMetrics | None = None,
    **create_deep_agent_kwargs: Any,
) -> CompiledStateGraph:
    """Create a deep-search agent (orchestrator + specialized sub-agents).

    The returned agent decomposes the user's query into sub-questions,
    delegates them to isolated sub-agents (web search, content fetching,
    fact checking), accumulates sourced findings on the shared filesystem
    backend, and synthesizes a cited answer. An LLM-as-a-judge loop
    (deepagents' beta ``RubricMiddleware``) grades the answer against a
    rubric and triggers additional research cycles until the rubric is
    satisfied or ``max_research_cycles`` is reached.

    Args:
        model: Model for the orchestrator and, unless overridden per
            sub-agent, for the sub-agents too. The rubric grader inherits
            this same model. Required — either a provider string (e.g.
            ``"anthropic:claude-sonnet-4-6"``) or a ``BaseChatModel``.
        max_research_cycles: Maximum refinement cycles of the evaluator
            loop (``RubricMiddleware.max_iterations``). Also quoted in the
            orchestrator's instructions as its iteration budget.
        max_query_variants: Number of distinct query reformulations the
            search agent issues in parallel per sub-question (synonyms,
            broader/narrower terms, English variants, different angle) to
            widen recall before deduplicating results. Quoted in the search
            agent's instructions.
        max_search_results_per_query: Result budget per search query,
            enforced by the SearxNG tool and quoted in the search agent's
            instructions.
        max_urls_to_scrape_per_cycle: URL-fetch budget per research cycle,
            quoted in the orchestrator's instructions.
        searxng_base_url: Root URL of the SearxNG instance used by the
            built-in search tool.
        searxng_engines: Optional SearxNG engine allowlist
            (e.g. ``["duckduckgo", "wikipedia"]``).
        searxng_rate_limit: Minimum number of seconds between two SearxNG
            requests. Sub-agents may run searches concurrently through
            deepagents' thread pool, so this is enforced by a thread-safe
            min-interval limiter shared by the built-in search tool. When a
            request would have to wait longer than ``request_timeout`` for a
            free slot, the tool returns an ``ERROR: ...`` string instead of
            performing it. ``None`` (default) disables rate limiting.
        searxng_budget: Maximum number of SearxNG search operations allowed in
            a single research cycle. Once exhausted, the search tool returns an
            ``ERROR: ...`` string telling the model no budget is left; the
            counter is reset at each research-cycle boundary of the evaluator
            loop. ``None`` (default) means unlimited.
        request_timeout: HTTP timeout (seconds) for both the search and the
            fetch tools.
        max_content_chars_per_page: Truncation limit for content extracted
            by the fetch tool.
        enable_js_render_fallback: When ``True``, a page whose static HTML
            yields no extractable content is re-fetched by the fetch tool
            through a headless Chromium (Playwright) and extracted again,
            recovering JavaScript-only pages and bot walls that would otherwise
            be lost as sources. Requires the ``js-render`` extra plus installed
            Playwright browsers (``pip install deep-search-agent[js-render]``
            and ``playwright install chromium``); when either is missing the
            fetch tool returns an ``ERROR: ...`` string rather than raising.
            ``False`` (default) keeps the library browser-free.
        js_render_timeout: Seconds the headless renderer waits for a page to
            settle. Distinct from ``request_timeout`` because rendering is much
            slower than a plain HTTP request. Ignored unless
            ``enable_js_render_fallback`` is ``True``.
        search_tools: Extra search tools (e.g. a Tavily tool or an internal
            RAG retrieval tool) made available to ``search-agent`` and
            ``fact-check-agent`` alongside the built-in SearxNG tool.
        enable_perspectives: When ``True`` (default), adds ``perspective-agent``
            to the built-in sub-agents and instructs the orchestrator to
            delegate to it before decomposing the query, so research explores
            the topic from 3-6 distinct angles (analysis axes, stakeholder
            viewpoints, dimensions of the problem) instead of a single flat
            list of sub-questions. Set to ``False`` for simple queries where a
            single-axis decomposition is sufficient, to skip the extra
            delegation cycle and its token cost.
        enable_todo_planning: When ``True`` (default), a
            :class:`~langchain.agents.middleware.TodoListMiddleware` is attached
            to the orchestrator and to every built-in sub-agent, restoring the
            ``write_todos`` planning tool. ``deepagents`` dropped it from its
            default stack in 0.7.0, but the orchestrator prompt is built around
            it: it tracks the sub-questions the research is decomposed into and
            the refinement work added in later cycles. Set to ``False`` to adopt
            ``deepagents``' leaner stack — the planning tool and its prompt
            disappear (roughly 1.5k tokens per agent), and the orchestrator is
            instructed to decompose without it. A ``TodoListMiddleware`` supplied
            by the caller through ``middleware`` or ``subagents_middleware``
            always wins, and is never duplicated.
        rubric: Custom grading rubric (newline-delimited checklist).
            Defaults to :data:`~deep_search_agent.prompts.DEEP_SEARCH_RUBRIC`.
        auto_rubric: When ``True`` (default), the rubric is auto-injected
            into the invocation state so the evaluation loop works out of
            the box. When ``False``, the loop only activates if the caller
            passes a ``rubric`` key in the invocation state.
        on_evaluation: Optional callback invoked with each
            :class:`~deepagents.middleware.rubric.RubricEvaluation` after the
            grader scores a research cycle, e.g. to log the per-criterion
            verdicts or stream progress to a UI. Exceptions it raises are
            logged and suppressed by the underlying ``RubricMiddleware``, so it
            must not be used to enforce control flow. ``None`` (default)
            registers no callback.
        system_prompt: Override for the orchestrator system prompt. Defaults
            to the built-in deep-search orchestrator prompt parametrized
            with the cycle/URL budgets.
        middleware: Extra middleware appended after the rubric middleware.
        subagents_middleware: Extra middleware injected into each built-in
            sub-agent (``perspective-agent`` when enabled, ``search-agent``,
            ``fetch-agent``, ``fact-check-agent``), e.g. for logging or rate
            limiting. Sub-agents passed via ``subagents`` are caller-owned and
            left untouched.
        subagents: Extra sub-agents (e.g. a RAG retrieval agent over an
            internal knowledge base) added alongside the built-in
            ``search-agent``, ``fetch-agent``, ``fact-check-agent``, and
            (when enabled) ``perspective-agent``.
        backend: Filesystem backend shared by the orchestrator and every
            sub-agent, so that ``/findings/<source-slug>.md`` files written by
            a sub-agent flow back to the orchestrator on the same virtual
            filesystem. When omitted, a single :class:`~deepagents.backends.StateBackend`
            instance is created and shared; when provided, that exact instance
            is propagated to ``create_deep_agent``. Must be a backend instance:
            ``deepagents`` 0.7 removed support for backend factory callables.
        metrics: Optional :class:`~deep_search_agent.metrics.SessionMetrics`
            collector. When provided, observation-only middleware are injected
            into the orchestrator and each built-in sub-agent to record, over the
            whole session, per-cycle and global tool-call counts, sub-agent
            invocation counts and execution times (avg/min/max), and the overall
            execution time. The caller owns the instance and reads the results
            from it after the run (metrics accumulate until
            :meth:`SessionMetrics.reset`). ``None`` (default) disables metrics.
        **create_deep_agent_kwargs: Any remaining ``create_deep_agent``
            parameter (``tools``, ``checkpointer``, ``store``, ``skills``,
            ``interrupt_on``, ...), passed through unchanged.

    Returns:
        The compiled deep agent graph, ready for ``invoke`` / ``astream``.

    Raises:
        ValueError: If ``model`` is missing, an integer budget parameter is
            not a positive integer, ``searxng_rate_limit`` or (when the
            fallback is enabled) ``js_render_timeout`` is not a positive
            number, or a reserved sub-agent name is reused.
    """
    if model is None:
        msg = (
            "create_deep_search_agent requires an explicit `model`: the "
            "rubric grader inherits it and deepagents' implicit default "
            "model is deprecated."
        )
        raise ValueError(msg)
    _validate_positive("max_research_cycles", max_research_cycles)
    _validate_positive("max_query_variants", max_query_variants)
    _validate_positive("max_search_results_per_query", max_search_results_per_query)
    _validate_positive("max_urls_to_scrape_per_cycle", max_urls_to_scrape_per_cycle)
    if searxng_rate_limit is not None:
        _validate_positive_number("searxng_rate_limit", searxng_rate_limit)
    if enable_js_render_fallback:
        _validate_positive_number("js_render_timeout", js_render_timeout)
    if searxng_budget is not None:
        _validate_positive("searxng_budget", searxng_budget)

    # Resolve the shared backend up front so the orchestrator and the
    # sub-agents provably operate on the same virtual filesystem: default to a
    # single StateBackend when the caller does not supply one, otherwise
    # propagate the caller's instance unchanged.
    effective_backend = backend if backend is not None else StateBackend()

    # --- Tools for the sub-agents -----------------------------------------
    # The budget lives in the tool closure so it is shared across the
    # (possibly concurrent) sub-agents that call the search tool; a middleware
    # resets it at each research-cycle boundary (see below).
    search_budget = SearchBudget(searxng_budget) if searxng_budget is not None else None
    searxng_tool = create_searxng_search_tool(
        base_url=searxng_base_url,
        engines=searxng_engines,
        timeout=request_timeout,
        max_results=max_search_results_per_query,
        min_request_interval=searxng_rate_limit,
        budget=search_budget,
    )
    all_search_tools: list[BaseTool] = [searxng_tool, *(search_tools or [])]
    fetch_tool = create_fetch_url_tool(
        timeout=request_timeout,
        max_content_chars=max_content_chars_per_page,
        enable_js_render_fallback=enable_js_render_fallback,
        js_render_timeout=js_render_timeout,
    )

    # --- Sub-agents --------------------------------------------------------
    # When metrics are collected, each built-in sub-agent also carries its own
    # metrics middleware (added after the caller's ``subagents_middleware``) so
    # invocations, timings, and tool calls are attributed to the right agent.
    # ``TodoListMiddleware`` goes first, where ``deepagents`` used to place it in
    # its own base stack, so the caller's middleware still runs after it.
    def _subagent_middleware(name: str) -> Sequence[AgentMiddleware]:
        base: list[AgentMiddleware] = []
        if _needs_todo_middleware(
            enabled=enable_todo_planning, existing=subagents_middleware
        ):
            base.append(TodoListMiddleware())
        base.extend(subagents_middleware)
        if metrics is not None:
            base.append(_SubagentMetricsMiddleware(metrics, name))
        return base

    built_in_subagents = []
    if enable_perspectives:
        built_in_subagents.append(
            build_perspective_subagent(
                all_search_tools,
                middleware=_subagent_middleware(PERSPECTIVE_AGENT_NAME),
            )
        )
    built_in_subagents.extend(
        [
            build_search_subagent(
                all_search_tools,
                max_query_variants=max_query_variants,
                max_search_results_per_query=max_search_results_per_query,
                middleware=_subagent_middleware(SEARCH_AGENT_NAME),
            ),
            build_fetch_subagent(
                fetch_tool, middleware=_subagent_middleware(FETCH_AGENT_NAME)
            ),
            build_fact_check_subagent(
                all_search_tools,
                fetch_tool,
                middleware=_subagent_middleware(FACT_CHECK_AGENT_NAME),
            ),
        ]
    )
    # perspective-agent is always reserved, even when enable_perspectives is
    # False, so a caller-supplied sub-agent can never collide with it and
    # toggling the flag never changes name-collision behavior.
    reserved_names = {
        SEARCH_AGENT_NAME,
        FETCH_AGENT_NAME,
        FACT_CHECK_AGENT_NAME,
        PERSPECTIVE_AGENT_NAME,
    }
    extra_subagents = list(subagents or [])
    for agent in extra_subagents:
        name = (
            agent["name"] if isinstance(agent, dict) else getattr(agent, "name", None)
        )
        if name in reserved_names:
            msg = f"subagent name {name!r} is reserved by deep_search_agent"
            raise ValueError(msg)

    # --- Evaluator/critic loop ----------------------------------------------
    effective_rubric = rubric if rubric is not None else DEEP_SEARCH_RUBRIC
    agent_middleware: list[AgentMiddleware] = []
    if metrics is not None:
        # Observation-only; placed first so its before_agent stamps the run
        # start before any other middleware runs. It never returns a jump_to,
        # so it does not interfere with the rubric loop's cycle boundaries.
        agent_middleware.append(_OrchestratorMetricsMiddleware(metrics))
    # Restores the ``write_todos`` tool the orchestrator prompt plans with;
    # ``deepagents`` stopped shipping it by default in 0.7.0. Safe after the
    # metrics middleware: it contributes no before_agent hook of its own.
    if _needs_todo_middleware(enabled=enable_todo_planning, existing=middleware):
        agent_middleware.append(TodoListMiddleware())
    if auto_rubric:
        # Must precede RubricMiddleware so the rubric is in state when the
        # grading loop initializes.
        agent_middleware.append(DefaultRubricMiddleware(effective_rubric))
    # DeepSearchRubricMiddleware (not the bare RubricMiddleware) so the grader
    # sees the orchestrator's final report untruncated — otherwise long cited
    # reports get cut at 4,000 chars and the grader flags a phantom
    # "incomplete/truncated" gap (issue #22).
    agent_middleware.append(
        DeepSearchRubricMiddleware(
            model=model,
            max_iterations=max_research_cycles,
            on_evaluation=on_evaluation,
        )
    )
    # Reset the per-cycle search budget at each research-cycle boundary. Placed
    # after RubricMiddleware so it participates in the same before/after_agent
    # phases that delimit a research cycle.
    if search_budget is not None:
        agent_middleware.append(SearchBudgetResetMiddleware(search_budget))
    agent_middleware.extend(middleware)

    # --- Orchestrator --------------------------------------------------------
    if system_prompt is None:
        system_prompt = ORCHESTRATOR_PROMPT_TEMPLATE.format(
            max_research_cycles=max_research_cycles,
            max_urls_to_scrape_per_cycle=max_urls_to_scrape_per_cycle,
            perspective_step=PERSPECTIVE_STEP_BLOCK if enable_perspectives else "",
            perspective_decompose_hint=(
                PERSPECTIVE_DECOMPOSE_HINT if enable_perspectives else ""
            ),
            todo_planning_hint=TODO_PLANNING_HINT if enable_todo_planning else "",
        )

    return create_deep_agent(
        model=model,
        system_prompt=system_prompt,
        middleware=agent_middleware,
        subagents=[*built_in_subagents, *extra_subagents],
        backend=effective_backend,
        **create_deep_agent_kwargs,
    )
