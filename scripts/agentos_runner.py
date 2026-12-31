#!/usr/bin/env python
"""Agentic OS bridge for TradingAgents.

Two sub-commands, both emitting JSON on stdout so the Agentic OS Next.js
backend can drive TradingAgents without touching its interactive CLI:

  catalog
      Print a single JSON object describing providers, their model
      catalogs (from the shared CLI model catalog), which provider API
      keys are present in the repo .env, and sensible defaults. Used to
      populate the tab's dropdowns.

  run --ticker NVDA --date 2024-05-10 [options]
      Run one analysis, streaming newline-delimited JSON (NDJSON) events
      as the multi-agent graph progresses:
        {"type":"status","stage":"start",...}
        {"type":"report","key":"market_report","label":...,"content":...}
        {"type":"result","signal":...,"decision":...,"reports":{...}}
        {"type":"error","message":...}

Everything the underlying framework or its dependencies print (yfinance
chatter, LangGraph noise, warnings) is redirected to stderr so stdout
stays pure NDJSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
import urllib.request
from pathlib import Path

# Repo root = parent of this scripts/ dir. Load the repo's .env so API keys
# and any TRADINGAGENTS_* overrides are available exactly as the CLI sees them.
REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except Exception:
        # dotenv is a dependency, but never let its absence break a run whose
        # keys are already exported in the environment.
        pass


# Provider key env-var names, mirroring .env.example. Used only to tell the UI
# which providers are ready to run (never to read or transmit the values).
PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "xai": "XAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "glm": "ZHIPU_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
    "groq": "GROQ_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}

# Providers surfaced in the tab's dropdown, in display order. Kept to the
# hosted providers with a real key check + a known model catalog; the long
# tail (azure/bedrock/ollama/openai_compatible) is reachable via .env for
# power users but omitted from the simple picker.
UI_PROVIDERS = [
    ("openai", "OpenAI"),
    ("anthropic", "Anthropic"),
    ("google", "Google Gemini"),
    ("xai", "xAI Grok"),
    ("deepseek", "DeepSeek"),
    ("openrouter", "OpenRouter"),
]

# Ordered pipeline stages the UI renders as a checklist. The first four are
# gated by analyst selection; the rest always run.
ANALYST_STAGES = [
    ("market_report", "Market Analyst", "market"),
    ("sentiment_report", "Social / Sentiment Analyst", "social"),
    ("news_report", "News Analyst", "news"),
    ("fundamentals_report", "Fundamentals Analyst", "fundamentals"),
]
DOWNSTREAM_STAGES = [
    ("investment_plan", "Research Team — Bull vs Bear → Manager"),
    ("trader_investment_plan", "Trader"),
    ("final_trade_decision", "Risk Team → Portfolio Manager (Final call)"),
]


def _emit(real_stdout, obj: dict) -> None:
    """Write one NDJSON event to the real stdout and flush immediately."""
    real_stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    real_stdout.flush()


def _metrics(ticker: str) -> dict:
    """Deterministic snapshot metrics straight from Yahoo Finance — no LLM.

    Every field is best-effort: a missing/failed lookup yields None rather than
    aborting, so the watchlist table degrades gracefully. Used to fill the
    Price / Δ% / P-E / FCF / Mkt-cap columns cheaply.
    """
    out = {
        "price": None, "prevClose": None, "changePct": None, "change5dPct": None,
        "pe": None, "forwardPe": None, "fcf": None, "marketCap": None,
        "week52High": None, "week52Low": None, "asOf": None,
    }
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        try:
            info = t.info or {}
        except Exception:
            info = {}
        hist = t.history(period="1mo")
        if len(hist):
            closes = hist["Close"].dropna()
            out["price"] = float(closes.iloc[-1])
            out["asOf"] = closes.index[-1].strftime("%Y-%m-%d")
            if len(closes) > 1:
                out["prevClose"] = float(closes.iloc[-2])
                out["changePct"] = (closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] * 100
            if len(closes) > 5:
                out["change5dPct"] = (closes.iloc[-1] - closes.iloc[-6]) / closes.iloc[-6] * 100
        out["pe"] = info.get("trailingPE")
        out["forwardPe"] = info.get("forwardPE")
        out["fcf"] = info.get("freeCashflow")
        out["marketCap"] = info.get("marketCap")
        out["week52High"] = info.get("fiftyTwoWeekHigh")
        out["week52Low"] = info.get("fiftyTwoWeekLow")
        if out["price"] is None and info.get("currentPrice"):
            out["price"] = info.get("currentPrice")
    except Exception:
        pass
    return out


def _extract_levels(graph, trader_plan: str, final_decision: str,
                    market_report: str = "", price=None, callbacks=None) -> dict:
    """One cheap quick-model call → structured trade levels + one-line thesis.

    Reads the already-generated technical report + trader plan + final decision
    (no new analysis) and returns {entry, exit, reentry, stop, thesis}. Written
    for someone who may already HOLD the stock, so it always tries to surface an
    exit (take-profit / resistance ABOVE price) and a stop (risk / support BELOW
    price) from the technical levels in the reports — even on a Hold, where the
    trader rarely labels them explicitly. Best-effort JSON parse; on any failure
    returns a dict of None so the table still renders.
    """
    blank = {"entry": None, "exit": None, "reentry": None, "stop": None, "thesis": None}
    try:
        from langchain_core.messages import HumanMessage

        price_line = f"Current price: {price}\n" if price is not None else ""
        prompt = (
            "Extract concrete price levels for someone who may already HOLD this "
            "stock. Read the reports below and return ONLY a JSON object with keys "
            "entry, exit, reentry, stop, thesis.\n"
            "- exit: a take-profit / resistance level ABOVE the current price where "
            "a holder would trim or sell (from stated resistance, prior highs, or an "
            "upper band).\n"
            "- stop: a risk level BELOW the current price where the thesis breaks "
            "(from stated support, a key moving average, or a prior low).\n"
            "- entry: a good buy/add level.  - reentry: a level to re-add after a pullback.\n"
            "- thesis: <=18 words.\n"
            "Derive exit and stop from the support/resistance/SMA levels stated in "
            "the reports even if the text did not label them 'exit' or 'stop'; use the "
            "current price to judge above vs below. Do NOT invent numbers with no basis "
            "in the reports — use \"n/a\" only when the reports truly give nothing. "
            "Prices as short strings or ranges.\n\n"
            f"{price_line}"
            f"TECHNICAL REPORT:\n{market_report[:5000]}\n\n"
            f"TRADER PLAN:\n{trader_plan[:5000]}\n\n"
            f"FINAL DECISION:\n{final_decision[:3500]}\n\nJSON:"
        )
        cfg = {"callbacks": callbacks} if callbacks else None
        resp = graph.quick_thinking_llm.invoke([HumanMessage(content=prompt)], config=cfg)
        text = getattr(resp, "content", "") or ""
        if isinstance(text, list):  # some providers return content parts
            text = " ".join(str(p) for p in text)
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(text[start : end + 1])
            for k in blank:
                if k in parsed and parsed[k] not in (None, ""):
                    blank[k] = str(parsed[k])
    except Exception:
        pass
    return blank


def _make_cost_tracker():
    """Build a LangChain callback that accumulates token usage per model across a
    run. Must subclass BaseCallbackHandler (LangChain's manager reads
    ``handler.raise_error`` and the ignore_* flags). Defined in a factory so the
    langchain import stays out of the catalog/metrics code paths. Thread-safe;
    captures input/output tokens + call counts keyed by the reported model name,
    so deep- and quick-model usage can be priced separately afterwards.
    """
    from langchain_core.callbacks import BaseCallbackHandler

    class _CostTracker(BaseCallbackHandler):
        def __init__(self) -> None:
            super().__init__()
            self._lock = threading.Lock()
            self.by_model: dict[str, dict] = {}

        def on_llm_end(self, response, **kwargs) -> None:
            try:
                gen = response.generations[0][0]
            except (IndexError, TypeError, AttributeError):
                return
            msg = getattr(gen, "message", None)
            um = getattr(msg, "usage_metadata", None) if msg is not None else None
            model = None
            if msg is not None:
                rm = getattr(msg, "response_metadata", None) or {}
                model = rm.get("model_name") or rm.get("model")
            if not model:
                lo = getattr(response, "llm_output", None) or {}
                model = lo.get("model_name") or lo.get("model")
            model = model or "unknown"
            if not um:
                return
            with self._lock:
                slot = self.by_model.setdefault(model, {"in": 0, "out": 0, "calls": 0})
                slot["in"] += int(um.get("input_tokens", 0) or 0)
                slot["out"] += int(um.get("output_tokens", 0) or 0)
                slot["calls"] += 1

    return _CostTracker()


_OPENROUTER_PRICING: dict | None = None


def _openrouter_pricing() -> dict:
    """{model_id: (usd_per_input_token, usd_per_output_token)} from OpenRouter's
    public catalogue — the universal price source (covers openai/*, anthropic/*,
    etc.). Fetched once; empty on failure so pricing degrades to tokens-only."""
    global _OPENROUTER_PRICING
    if _OPENROUTER_PRICING is not None:
        return _OPENROUTER_PRICING
    out: dict = {}
    try:
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/models", headers={"User-Agent": "agentos-runner"}
        )
        with urllib.request.urlopen(req, timeout=12) as r:
            data = json.loads(r.read().decode("utf-8")).get("data", [])
        for m in data:
            mid = m.get("id")
            pr = m.get("pricing") or {}
            try:
                pin, pout = float(pr.get("prompt", 0)), float(pr.get("completion", 0))
            except (TypeError, ValueError):
                continue
            if mid:
                out[mid] = (pin, pout)
    except Exception:
        pass
    _OPENROUTER_PRICING = out
    return out


def _resolve_price(model: str, provider: str, pricing: dict):
    """Find per-token (in, out) price for a model, trying provider-prefixed
    OpenRouter ids when the reported name is bare (e.g. 'gpt-5.6')."""
    if model in pricing:
        return pricing[model]
    cands = []
    if "/" not in model:
        cands += [f"{provider}/{model}", f"openai/{model}", f"anthropic/{model}",
                  f"google/{model}", f"x-ai/{model}", f"deepseek/{model}"]
    for c in cands:
        if c in pricing:
            return pricing[c]
    return None


def _price_usage(by_model: dict, provider: str) -> dict:
    """Turn per-model token counts into a cost summary. costUSD is None when any
    used model could not be priced (tokens are always reported)."""
    pricing = _openrouter_pricing()
    total_in = total_out = calls = 0
    cost = 0.0
    priced = True
    rows = []
    for model, u in by_model.items():
        price = _resolve_price(model, provider, pricing)
        mc = (u["in"] * price[0] + u["out"] * price[1]) if price else None
        if mc is None:
            priced = False
        else:
            cost += mc
        rows.append({"model": model, "inputTokens": u["in"], "outputTokens": u["out"],
                     "calls": u["calls"], "costUSD": round(mc, 4) if mc is not None else None})
        total_in += u["in"]; total_out += u["out"]; calls += u["calls"]
    return {
        "inputTokens": total_in, "outputTokens": total_out,
        "totalTokens": total_in + total_out, "calls": calls,
        "costUSD": round(cost, 4) if (priced and by_model) else None,
        "priced": priced and bool(by_model),
        "byModel": sorted(rows, key=lambda r: -(r["inputTokens"] + r["outputTokens"])),
    }


def cmd_ibkr() -> int:
    """Import held-position symbols from a running IB Gateway / TWS (data-in only).

    Tries the paper ports first, then live. Never places or modifies orders — it
    only reads positions. The TWS socket API does not expose saved TWS watchlists,
    so we import the symbols you actually hold. Prints JSON:
      {connected, port, account, tickers, error}
    Override host/port/clientId via IB_HOST / IB_PORT / IB_CLIENT_ID.
    """
    _load_env()
    host = os.environ.get("IB_HOST", "127.0.0.1")
    client_id = int(os.environ.get("IB_CLIENT_ID", "21"))
    env_port = os.environ.get("IB_PORT")
    # Paper first (4002 Gateway, 7497 TWS), then live (4001, 7496).
    ports = [int(env_port)] if env_port else [4002, 7497, 4001, 7496]

    result = {"connected": False, "port": None, "account": None, "tickers": [], "error": None}
    try:
        from ib_async import IB
    except Exception as exc:
        result["error"] = f"ib_async not installed in the TradingAgents venv: {exc}"
        sys.stdout.write(json.dumps(result))
        sys.stdout.flush()
        return 0

    ib = IB()
    last_err = None
    for port in ports:
        try:
            ib.connect(host, port, clientId=client_id, timeout=6, readonly=True)
        except Exception as exc:  # connection refused / timeout — try next port
            last_err = exc
            continue
        try:
            positions = ib.positions()
            symbols = []
            for p in positions:
                c = p.contract
                if getattr(p, "position", 0) and getattr(c, "secType", "") in ("STK", "ETF", "") and getattr(c, "symbol", None):
                    symbols.append(c.symbol.upper())
            accounts = ib.managedAccounts()
            result.update({
                "connected": True,
                "port": port,
                "account": accounts[0] if accounts else None,
                "tickers": sorted(set(symbols)),
            })
        finally:
            ib.disconnect()
        break

    if not result["connected"]:
        result["error"] = (
            "Couldn't reach IB Gateway/TWS on any API port (4002/7497/4001/7496). "
            "In IB Gateway or TWS: Configuration → API → Settings → enable "
            "\"ActiveX and Socket Clients\", add 127.0.0.1 to Trusted IPs, and note the "
            f"Socket port. Last error: {last_err}"
        )
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


def cmd_metrics_batch(tickers: list[str]) -> int:
    """Deterministic metrics for many tickers at once (threaded, no LLM).

    Powers the watchlist's "complete the data table first" phase + the free
    Refresh-prices button. Prints {"results": {ticker: metrics, ...}}.
    """
    _load_env()
    from concurrent.futures import ThreadPoolExecutor

    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for tk, data in zip(tickers, pool.map(_metrics, tickers)):
            results[tk] = data
    sys.stdout.write(json.dumps({"results": results}, ensure_ascii=False))
    sys.stdout.flush()
    return 0


def cmd_catalog() -> int:
    _load_env()
    from tradingagents.llm_clients.model_catalog import get_model_options

    providers = []
    models: dict[str, dict] = {}
    for key, label in UI_PROVIDERS:
        env_name = PROVIDER_KEY_ENV.get(key)

        # A provider "allows custom" when it offers no fixed catalog (OpenRouter,
        # fetched dynamically) or exposes a "Custom model ID" sentinel
        # (DeepSeek/Mistral/Groq/NVIDIA/…). The UI then shows a free-text field
        # so any model ID — e.g. "anthropic/claude-opus-4.8" on OpenRouter — is
        # reachable. The "custom" pseudo-option is stripped from the dropdowns.
        allows_custom = False

        def _clean(mode: str) -> list[dict]:
            nonlocal allows_custom
            try:
                opts = get_model_options(key, mode)
            except Exception:
                allows_custom = True
                return []
            out = []
            for lbl, val in opts:
                if val == "custom":
                    allows_custom = True
                    continue
                out.append({"label": lbl, "value": val})
            return out

        models[key] = {"quick": _clean("quick"), "deep": _clean("deep")}
        if not models[key]["quick"] and not models[key]["deep"]:
            allows_custom = True

        providers.append(
            {
                "key": key,
                "label": label,
                "keyEnv": env_name,
                "hasKey": bool(env_name and os.environ.get(env_name)),
                "allowsCustom": allows_custom,
            }
        )

    payload = {
        "providers": providers,
        "models": models,
        "analysts": [
            {"key": "market", "label": "Market"},
            {"key": "social", "label": "Social"},
            {"key": "news", "label": "News"},
            {"key": "fundamentals", "label": "Fundamentals"},
        ],
        "dataSources": [
            {"key": "yfinance", "label": "Yahoo Finance", "needsKey": False, "hasKey": True,
             "note": "Free, keyless, end-of-day (yesterday's close is the freshest)."},
            {"key": "alpha_vantage", "label": "Alpha Vantage", "needsKey": True,
             "hasKey": bool(os.environ.get("ALPHA_VANTAGE_API_KEY")),
             "note": "Needs ALPHA_VANTAGE_API_KEY. More reliable prices/fundamentals; free tier is rate-limited."},
        ],
        "defaults": {
            "provider": "openai",
            "analysts": ["market", "social", "news", "fundamentals"],
            "depth": 1,
            "assetType": "stock",
            "dataSource": "yfinance",
        },
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    # Keep a handle to the real stdout for NDJSON, then point sys.stdout at
    # stderr so any library that prints (yfinance, langgraph, pretty_print)
    # can't corrupt the event stream.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    def emit(obj: dict) -> None:
        _emit(real_stdout, obj)

    try:
        _load_env()

        analysts = [a.strip().lower() for a in args.analysts.split(",") if a.strip()]
        if not analysts:
            analysts = ["market", "social", "news", "fundamentals"]

        # Announce the plan so the UI can render the stage checklist before any
        # model call returns.
        planned = [
            {"key": k, "label": lbl}
            for (k, lbl, akey) in ANALYST_STAGES
            if akey in analysts
        ] + [{"key": k, "label": lbl} for (k, lbl) in DOWNSTREAM_STAGES]
        emit(
            {
                "type": "status",
                "stage": "start",
                "ticker": args.ticker,
                "date": args.date,
                "provider": args.provider,
                "deepModel": args.deep_model,
                "quickModel": args.quick_model,
                "dataSource": args.data_source,
                "analysts": analysts,
                "stages": planned,
            }
        )

        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        config = DEFAULT_CONFIG.copy()
        config["llm_provider"] = args.provider
        config["deep_think_llm"] = args.deep_model
        config["quick_think_llm"] = args.quick_model
        config["max_debate_rounds"] = max(1, int(args.depth))
        config["max_risk_discuss_rounds"] = max(1, int(args.depth))
        config["checkpoint_enabled"] = False
        if args.backend_url:
            config["backend_url"] = args.backend_url

        # Data source. yfinance is the keyless default. "alpha_vantage" routes the
        # price/indicator/fundamental/news categories to Alpha Vantage (macro stays
        # FRED, prediction markets stay Polymarket — the only vendors for those).
        # Copy the dict first: DEFAULT_CONFIG.copy() is shallow and shares this.
        if args.data_source == "alpha_vantage":
            # Fallback CHAIN, not a single vendor: Alpha Vantage first, then
            # yfinance. The AV free tier is heavily rate-limited (25 req/day,
            # 5/min); with only AV configured, a rate-limit raised
            # "No available vendor" and killed the whole run. Falling back to
            # keyless yfinance keeps the analysis alive when AV is throttled.
            config["data_vendors"] = {
                **config["data_vendors"],
                "core_stock_apis": "alpha_vantage,yfinance",
                "technical_indicators": "alpha_vantage,yfinance",
                "fundamental_data": "alpha_vantage,yfinance",
                "news_data": "alpha_vantage,yfinance",
            }
            if not os.environ.get("ALPHA_VANTAGE_API_KEY"):
                emit({
                    "type": "error",
                    "message": "Alpha Vantage selected but ALPHA_VANTAGE_API_KEY is not set in TradingAgents/.env.",
                })
                return 1

        # Deterministic snapshot metrics up front (no LLM) so the watchlist
        # table can show price/PE/etc. before the slow multi-agent run finishes.
        metrics_data = _metrics(args.ticker)
        emit({"type": "metrics", "ticker": args.ticker, "data": metrics_data})

        emit({"type": "status", "stage": "init", "message": "Initializing agents…"})

        graph = TradingAgentsGraph(
            selected_analysts=tuple(analysts), debug=False, config=config
        )

        # Build initial state exactly as the CLI does (resolve instrument identity
        # once so every agent anchors to the real company), then stream the graph.
        instrument_context = graph.resolve_instrument_context(
            args.ticker, args.asset_type
        )
        init_state = graph.propagator.create_initial_state(
            args.ticker,
            args.date,
            asset_type=args.asset_type,
            instrument_context=instrument_context,
        )
        # Track token usage across every LLM call so we can price the run.
        cost_tracker = _make_cost_tracker()
        stream_args = graph.propagator.get_graph_args(callbacks=[cost_tracker])

        emitted: dict[str, str] = {}

        def maybe_emit_report(state: dict, key: str, label: str) -> None:
            val = state.get(key)
            if isinstance(val, str) and val.strip() and emitted.get(key) != val:
                emitted[key] = val
                emit(
                    {
                        "type": "report",
                        "key": key,
                        "label": label,
                        "content": val,
                    }
                )

        all_stage_labels = [
            (k, lbl) for (k, lbl, _a) in ANALYST_STAGES
        ] + DOWNSTREAM_STAGES

        final_state: dict = {}
        for chunk in graph.graph.stream(init_state, **stream_args):
            final_state.update(chunk)

            for key, label in all_stage_labels:
                maybe_emit_report(chunk, key, label)

            # Debate / risk decisions arrive nested; surface the manager +
            # portfolio-manager judgements as they land.
            debate = chunk.get("investment_debate_state")
            if isinstance(debate, dict) and debate.get("judge_decision", "").strip():
                synthetic = {"investment_plan": debate["judge_decision"]}
                maybe_emit_report(
                    synthetic, "investment_plan", "Research Team — Bull vs Bear → Manager"
                )

        # process_signal turns the final decision prose into a 5-tier rating.
        decision = final_state.get("final_trade_decision", "")
        try:
            signal = graph.process_signal(decision) if decision else None
        except Exception:
            signal = None

        reports = {
            "market_report": final_state.get("market_report", ""),
            "sentiment_report": final_state.get("sentiment_report", ""),
            "news_report": final_state.get("news_report", ""),
            "fundamentals_report": final_state.get("fundamentals_report", ""),
            "investment_plan": final_state.get("investment_plan", ""),
            "trader_investment_plan": final_state.get("trader_investment_plan", ""),
            "final_trade_decision": decision,
        }

        # Optional: one cheap quick-model call to structure entry/exit/reentry
        # levels + a one-line thesis for the watchlist table's columns.
        levels = None
        if args.extract_levels:
            emit({"type": "status", "stage": "levels", "message": "Extracting trade levels…"})
            levels = _extract_levels(
                graph,
                final_state.get("trader_investment_plan", ""),
                decision,
                market_report=final_state.get("market_report", ""),
                price=metrics_data.get("price"),
                callbacks=[cost_tracker],
            )
            emit({"type": "levels", "ticker": args.ticker, "data": levels})

        # Price the whole run from the tracked token usage.
        usage = _price_usage(cost_tracker.by_model, args.provider)
        emit({"type": "cost", "ticker": args.ticker, "data": usage})

        # Persist the same markdown report tree the CLI writes, so runs are
        # inspectable on disk too.
        report_path = None
        try:
            report_path = str(graph.save_reports(final_state, args.ticker))
        except Exception:
            pass

        emit(
            {
                "type": "result",
                "ticker": args.ticker,
                "date": args.date,
                "signal": signal,
                "decision": decision,
                "reports": reports,
                "levels": levels,
                "usage": usage,
                "reportPath": report_path,
            }
        )
        return 0

    except Exception as exc:  # noqa: BLE001 — surface any failure to the UI
        emit(
            {
                "type": "error",
                "message": str(exc),
                "detail": traceback.format_exc(),
            }
        )
        return 1
    finally:
        sys.stdout = real_stdout


def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic OS bridge for TradingAgents")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("catalog", help="Print provider/model catalog + key availability as JSON")

    r = sub.add_parser("run", help="Run one analysis, streaming NDJSON events")
    r.add_argument("--ticker", required=True)
    r.add_argument("--date", required=True, help="YYYY-MM-DD trade date")
    r.add_argument(
        "--analysts",
        default="market,social,news,fundamentals",
        help="Comma-separated: market,social,news,fundamentals",
    )
    r.add_argument("--depth", default="1", help="Debate/risk rounds (1=fast, 3=deep)")
    r.add_argument("--provider", default="openai")
    r.add_argument("--deep-model", default="gpt-5.6")
    r.add_argument("--quick-model", default="gpt-5.6-luna")
    r.add_argument("--asset-type", default="stock", choices=["stock", "crypto"])
    r.add_argument("--data-source", default="yfinance", choices=["yfinance", "alpha_vantage"])
    r.add_argument("--extract-levels", action="store_true",
                   help="One extra quick-model call to structure entry/exit/reentry + thesis")
    r.add_argument("--backend-url", default=None)

    m = sub.add_parser("metrics", help="Print deterministic snapshot metrics for a ticker as JSON (no LLM)")
    m.add_argument("--ticker", required=True)

    mb = sub.add_parser("metrics-batch", help="Deterministic metrics for many tickers at once (no LLM)")
    mb.add_argument("--tickers", required=True, help="Comma-separated tickers")

    sub.add_parser("ibkr", help="Import held-position symbols from IB Gateway/TWS (read-only) as JSON")

    args = parser.parse_args()
    if args.command == "catalog":
        return cmd_catalog()
    if args.command == "run":
        return cmd_run(args)
    if args.command == "metrics":
        _load_env()
        sys.stdout.write(json.dumps({"ticker": args.ticker, "data": _metrics(args.ticker)}, ensure_ascii=False))
        sys.stdout.flush()
        return 0
    if args.command == "metrics-batch":
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        return cmd_metrics_batch(tickers)
    if args.command == "ibkr":
        return cmd_ibkr()
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
