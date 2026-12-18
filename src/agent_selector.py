"""LLM model-selection agent (free, local via Ollama).

The agent sees the leaderboard and runtimes through tools, picks one model per
segment under a compute budget, and explains why. We then check whether its
picks beat (a) always using one model and (b) the oracle best-per-segment.

Setup:  install Ollama (https://ollama.com), then  `ollama pull qwen2.5:7b`
"""
import json

import pandas as pd

SYSTEM = (
    "You are a demand-planning analyst. Use the tools to inspect forecast accuracy "
    "(WMAPE: lower is better; bias: closer to 0 is better) and model runtimes. "
    "Choose ONE model per segment. Prefer cheaper models unless a costlier model is "
    "clearly more accurate (more than 2 WMAPE points). "
    'Finish by replying with ONLY JSON: {"picks": {"<segment>": "<model>"}, '
    '"reasoning": {"<segment>": "<one sentence>"}}'
)


def run_selector(leaderboard: pd.DataFrame, runtimes: dict, model_name: str,
                 max_steps: int = 10) -> dict:  # small models (3b) repeat tool calls; 6 was too few
    import ollama

    segments = sorted(s for s in leaderboard["segment"].unique() if s != "ALL")

    def get_segments() -> str:
        return json.dumps(segments)

    def get_leaderboard(segment: str) -> str:
        part = leaderboard[leaderboard["segment"] == segment]
        return part[["model", "wmape", "bias", "n_series"]].round(4).to_json(orient="records")

    def get_runtimes() -> str:
        return json.dumps({k: round(v, 2) for k, v in runtimes.items()})

    tools_impl = {"get_segments": get_segments, "get_leaderboard": get_leaderboard,
                  "get_runtimes": get_runtimes}
    tools = [
        {"type": "function", "function": {"name": "get_segments",
         "description": "List product segments.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "get_leaderboard",
         "description": "Accuracy of every model on one segment.",
         "parameters": {"type": "object", "properties": {"segment": {"type": "string"}},
                        "required": ["segment"]}}},
        {"type": "function", "function": {"name": "get_runtimes",
         "description": "Seconds each model took per evaluation window.",
         "parameters": {"type": "object", "properties": {}}}},
    ]

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Pick the best model for each segment."}]
    for _ in range(max_steps):
        resp = ollama.chat(model=model_name, messages=messages, tools=tools,
                           options={"temperature": 0})
        msg = resp["message"]
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return _parse_json(msg.get("content", ""))
        for call in calls:
            fn = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            try:
                result = tools_impl[fn](**args) if fn in tools_impl else f"unknown tool {fn}"
            except TypeError as e:
                # Small models sometimes send wrong arguments. Tell the model instead of crashing.
                result = f"error: {e}. Check the tool's parameters and try again."
            messages.append({"role": "tool", "content": result, "tool_name": fn})
    return {"picks": {}, "reasoning": {}, "error": "max steps reached"}


def _parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return {"picks": {}, "reasoning": {}, "error": "could not parse", "raw": text}


def evaluate_picks(picks: dict, leaderboard: pd.DataFrame) -> pd.DataFrame:
    """Compare agent picks vs. single best model vs. oracle, per segment (weighted by series)."""
    lb = leaderboard[leaderboard["segment"] != "ALL"]
    overall = leaderboard[leaderboard["segment"] == "ALL"]
    best_single = overall.sort_values("wmape").iloc[0]["model"]

    rows = []
    for seg, part in lb.groupby("segment"):
        idx = part.set_index("model")
        oracle_model = part.sort_values("wmape").iloc[0]["model"]
        # If the agent picked nothing for a segment, show that honestly (don't fill in a model)
        agent_model = picks.get(seg, "NO_PICK")
        rows.append({
            "segment": seg, "n_series": int(part["n_series"].max()),
            "agent_model": agent_model,
            "agent_wmape": idx["wmape"].get(agent_model, float("nan")),
            "best_single_model": best_single, "best_single_wmape": idx["wmape"][best_single],
            "oracle_model": oracle_model, "oracle_wmape": idx["wmape"][oracle_model],
        })
    return pd.DataFrame(rows)
