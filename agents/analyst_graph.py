"""Pipeline 2: Analyst Q&A LangGraph (StateGraph).

Graph topology:
    router_agent -> tool_executor -> (conditional) alert_triage -> synthesizer -> END
                                  -> synthesizer -> END

Supports optional Gemini 2.5 Flash synthesis via GOOGLE_API_KEY, with automatic
deterministic grounded fallback so the public deployment never breaks.
"""

import json
import os
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents.tools import tool_get_alerts, tool_get_all_stats, tool_query_frames


class AnalystState(TypedDict):
    db_path: str
    source: str
    question: str
    api_key: Optional[str]
    intent: str
    target_object: Optional[str]
    target_zone: Optional[str]
    evidence: List[Dict[str, Any]]
    alerts: List[Dict[str, Any]]
    triage_notes: str
    answer: str
    engine_used: str
    trace: List[str]


KNOWN_OBJECTS = [
    ("truck", "Truck"),
    ("human", "Human"),
    ("person", "Human"),
    ("people", "Human"),
    ("loiter", "Human"),
    ("car", "Car"),
    ("van", "Van"),
    ("trailer", "Trailer"),
    ("bicycle", "Bicycle"),
    ("bike", "Bicycle"),
    ("motorbike", "Motorbike"),
    ("motorcycle", "Motorbike"),
    ("bus", "Bus"),
]

KNOWN_ZONES = [
    ("main gate", "Main Gate"),
    ("gate", "Main Gate"),
    ("garage", "Garage"),
    ("restricted", "Restricted Zone"),
    ("perimeter", "Perimeter"),
    ("service road", "Service Road"),
]


def router_agent(state: AnalystState) -> Dict[str, Any]:
    """Supervisor / Router Agent: classify intent and extract object/zone filters."""
    q = state["question"].lower().strip()
    trace = list(state.get("trace", []))

    target_obj = next((canon for kw, canon in KNOWN_OBJECTS if kw in q), None)
    target_zone = next((canon for kw, canon in KNOWN_ZONES if kw in q), None)

    if any(k in q for k in ["alert", "loiter", "midnight", "breach", "suspicious", "danger", "risk", "critical", "repeat", "f150", "twice"]):
        intent = "alert_check"
    elif any(k in q for k in ["altitude", "height", "high", "low", "telemetry", "battery", "drop"]):
        intent = "telemetry_query"
    elif target_obj or target_zone or any(k in q for k in ["show", "frame", "find", "when", "where"]):
        intent = "object_search"
    else:
        intent = "summary"

    parts = [f"intent={intent}"]
    if target_obj:
        parts.append(f"object={target_obj}")
    if target_zone:
        parts.append(f"zone={target_zone}")
    trace.append(f"Router Agent ({', '.join(parts)})")

    return {
        "intent": intent,
        "target_object": target_obj,
        "target_zone": target_zone,
        "trace": trace,
    }


def tool_executor_node(state: AnalystState) -> Dict[str, Any]:
    """Invoke read-only SQLite index tools based on routed intent."""
    trace = list(state.get("trace", []))
    db_path = state["db_path"]
    source = state["source"]
    intent = state["intent"]
    obj = state["target_object"]
    zone = state["target_zone"]

    alerts = tool_get_alerts(db_path, source, zone_filter=zone if intent == "alert_check" else None)
    evidence: List[Dict[str, Any]] = []

    if intent == "alert_check":
        evidence = tool_query_frames(db_path, source, object_filter=obj, zone_filter=zone, limit=8)
        trace.append(f"SQL Tool Executor [get_alerts({len(alerts)}), query_frames({len(evidence)})]")
    elif intent == "object_search":
        evidence = tool_query_frames(db_path, source, object_filter=obj, zone_filter=zone, limit=10)
        trace.append(f"SQL Tool Executor [query_frames(obj={obj}, zone={zone}) -> {len(evidence)} hits]")
    elif intent == "telemetry_query":
        stats = tool_get_all_stats(db_path, source)
        evidence = [{"telemetry_summary": stats}]
        trace.append(f"SQL Tool Executor [get_telemetry_stats(alt={stats['alt_min_m']}..{stats['alt_max_m']}m)]")
    else:
        stats = tool_get_all_stats(db_path, source)
        evidence = [{"patrol_summary": stats}]
        trace.append(f"SQL Tool Executor [get_patrol_stats({stats['keyframes']} keyframes)]")

    return {"evidence": evidence, "alerts": alerts, "trace": trace}


def should_triage(state: AnalystState) -> str:
    """Conditional edge: invoke Alert Triage Agent when incidents matter."""
    if state["intent"] == "alert_check" or (state["alerts"] and state["intent"] == "summary"):
        return "alert_triage"
    return "synthesizer"


def alert_triage_agent(state: AnalystState) -> Dict[str, Any]:
    """Prioritize alerts by severity and build escalation summary."""
    trace = list(state.get("trace", []))
    alerts = state["alerts"]
    if not alerts:
        notes = "No security or safety alerts triggered for this stream/filter."
        trace.append("Alert Triage Agent (0 active incidents)")
    else:
        sev_order = {"Critical": 0, "High": 1, "Medium": 2, "Warning": 3}
        ordered = sorted(alerts, key=lambda a: sev_order.get(a["severity"], 9))
        crit = sum(1 for a in ordered if a["severity"] == "Critical")
        high = sum(1 for a in ordered if a["severity"] == "High")
        top = ordered[0]
        notes = (
            f"Prioritized {len(ordered)} alert(s) ({crit} Critical, {high} High). "
            f"Top priority: [{top['rule_id']} {top['severity']}] {top['alert_name']} "
            f"at {top['zone']} ({top['time']})."
        )
        trace.append(f"Alert Triage Agent ({len(ordered)} prioritized, top={top['rule_id']})")
    return {"triage_notes": notes, "trace": trace}


def _deterministic_synthesis(state: AnalystState) -> str:
    source = state["source"]
    intent = state["intent"]
    alerts = state["alerts"]
    evidence = state["evidence"]
    obj = state["target_object"]
    zone = state["target_zone"]

    if intent == "alert_check":
        if not alerts:
            return (
                f"No security or safety alerts were raised in **{source}**"
                + (f" for **{zone}**." if zone else ".")
            )
        lines = [
            f"- **[{a['rule_id']} · {a['severity']}]** `{a['time']}` @ **{a['zone']}** — {a['message']} "
            f"*(Action: {a['recommendation']})*"
            for a in alerts
        ]
        header = state.get("triage_notes") or f"{len(alerts)} alert(s) found:"
        return f"**{header}**\n" + "\n".join(lines)

    if intent == "telemetry_query" and evidence and "telemetry_summary" in evidence[0]:
        s = evidence[0]["telemetry_summary"]
        return (
            f"Across **{s['total_frames']} indexed frames** in **{source}**, drone altitude ranged from "
            f"**{s['alt_min_m']:.1f} m** to **{s['alt_max_m']:.1f} m** "
            f"(mean **{s['alt_mean_m']:.1f} m**)."
        )

    if intent == "object_search":
        if not evidence:
            target = " / ".join(x for x in [obj, zone] if x) or "your filter"
            return f"No matching frames were found for **{target}** in **{source}**."
        lines = [
            f"- Frame `{e['frame_id']}` (`{e['time']}`, **{e['zone']}**, alt `{e['altitude_m']:.1f}m`): {e['description']}"
            for e in evidence[:6]
        ]
        extra = f"\n*(showing first 6 of {len(evidence)} returned keyframes)*" if len(evidence) > 6 else ""
        return f"**Found {len(evidence)} matching frame(s)** in **{source}**:\n" + "\n".join(lines) + extra

    if evidence and "patrol_summary" in evidence[0]:
        s = evidence[0]["patrol_summary"]
        obj_txt = ", ".join(f"**{k}**: {v}" for k, v in s["object_counts"].items()) or "none"
        zone_txt = ", ".join(f"{k} ({v})" for k, v in s["zone_counts"].items()) or "none"
        alert_note = state.get("triage_notes") or f"{len(alerts)} alert(s) raised."
        return (
            f"Across **{s['keyframes']} analyzed keyframes** in **{source}**, the agent detected "
            f"{obj_txt}. Zones monitored: {zone_txt}. Altitude: **{s['alt_min_m']:.1f}–{s['alt_max_m']:.1f} m**. "
            f"{alert_note}"
        )

    return "Ask about objects, zones, midnight alerts, repeat vehicles, or drone altitude to query the SQLite index."


def synthesizer_agent(state: AnalystState) -> Dict[str, Any]:
    """Synthesizer Agent: Gemini 2.5 Flash when configured, else deterministic grounded fallback."""
    trace = list(state.get("trace", []))
    api_key = (state.get("api_key") or os.environ.get("GOOGLE_API_KEY") or "").strip()

    if api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=api_key,
                temperature=0.1,
                max_output_tokens=350,
            )
            prompt = (
                "You are the FlytBase Drone Security Analyst Agent. Answer concisely in 2-5 bullet points "
                "or a tight paragraph using ONLY the retrieved JSON evidence below. Never invent timestamps, "
                "vehicles, or alerts absent from the evidence.\n\n"
                f"Active stream: {state['source']}\n"
                f"Question: {state['question']}\n"
                f"Triage summary: {state.get('triage_notes', '')}\n"
                f"Alerts JSON: {json.dumps(state['alerts'], indent=2)}\n"
                f"Evidence JSON: {json.dumps(state['evidence'][:6], indent=2)}"
            )
            resp = llm.invoke(prompt)
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            trace.append("Synthesizer Agent (Gemini 2.5 Flash)")
            return {"answer": text.strip(), "engine_used": "Gemini 2.5 Flash (LangGraph)", "trace": trace}
        except Exception as exc:
            trace.append(f"Synthesizer Agent (Fallback — Gemini unavailable: {type(exc).__name__})")
    else:
        trace.append("Synthesizer Agent (Deterministic Grounded Fallback)")

    return {
        "answer": _deterministic_synthesis(state),
        "engine_used": "Deterministic Grounded (LangGraph)",
        "trace": trace,
    }


def build_analyst_graph():
    workflow = StateGraph(AnalystState)
    workflow.add_node("router", router_agent)
    workflow.add_node("tool_executor", tool_executor_node)
    workflow.add_node("alert_triage", alert_triage_agent)
    workflow.add_node("synthesizer", synthesizer_agent)

    workflow.set_entry_point("router")
    workflow.add_edge("router", "tool_executor")
    workflow.add_conditional_edges(
        "tool_executor",
        should_triage,
        {"alert_triage": "alert_triage", "synthesizer": "synthesizer"},
    )
    workflow.add_edge("alert_triage", "synthesizer")
    workflow.add_edge("synthesizer", END)
    return workflow.compile()


_ANALYST_GRAPH = None


def run_analyst_agent(
    db_path: str, source: str, question: str, api_key: Optional[str] = None
) -> Dict[str, Any]:
    """Execute the Analyst Q&A LangGraph workflow and return answer + trace."""
    global _ANALYST_GRAPH
    if _ANALYST_GRAPH is None:
        _ANALYST_GRAPH = build_analyst_graph()

    initial_state: AnalystState = {
        "db_path": db_path,
        "source": source,
        "question": question,
        "api_key": api_key,
        "intent": "",
        "target_object": None,
        "target_zone": None,
        "evidence": [],
        "alerts": [],
        "triage_notes": "",
        "answer": "",
        "engine_used": "",
        "trace": [],
    }
    return _ANALYST_GRAPH.invoke(initial_state)
