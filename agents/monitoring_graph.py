"""Pipeline 1: Autonomous Monitoring LangGraph (StateGraph).

Graph topology:
    gate_agent -> (conditional) index_only_node -> END
               -> vision_context_agent -> memory_agent -> rule_alert_agent -> END

Models the live streaming frame + telemetry loop with the safety-aware
after-hours Human bypass discovered during our ablation experiments.
"""

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph


class MonitoringState(TypedDict):
    zone: str
    clock_hhmm: str
    object_type: str
    object_count: int
    altitude_m: float
    prev_altitude_m: float
    dwell_seconds: int
    repeat_count_24h: int
    vehicle_sig: Optional[str]
    same_as_prev_frame: bool
    # Outputs populated by nodes
    after_hours: bool
    gate_decision: str
    safety_bypass: bool
    scene_description: str
    memory_summary: str
    alerts: List[Dict[str, str]]
    trace: List[str]


def _is_after_hours(clock_hhmm: str) -> bool:
    try:
        hh = int(clock_hhmm.strip().split(":")[0])
    except Exception:
        hh = 12
    return hh >= 22 or hh < 5


def gate_agent(state: MonitoringState) -> Dict[str, Any]:
    """Safety-aware keyframe gate with after-hours Human bypass."""
    trace = list(state.get("trace", []))
    after_hrs = _is_after_hours(state["clock_hhmm"])
    alt_delta = abs(state["altitude_m"] - state["prev_altitude_m"])
    safety_bypass = after_hrs and state["object_type"] == "Human" and state["object_count"] > 0

    if safety_bypass:
        decision = "analyze"
        trace.append("Gate Agent [SAFETY BYPASS: after-hours Human kept -> analyze]")
    elif state["same_as_prev_frame"] and alt_delta <= 3.0 and state["dwell_seconds"] < 30:
        decision = "index_only"
        trace.append(f"Gate Agent [skip redundant daytime frame, Δalt={alt_delta:.1f}m -> index_only]")
    else:
        decision = "analyze"
        trace.append(f"Gate Agent [state change / Δalt={alt_delta:.1f}m -> analyze]")

    return {
        "after_hours": after_hrs,
        "safety_bypass": safety_bypass,
        "gate_decision": decision,
        "trace": trace,
    }


def route_after_gate(state: MonitoringState) -> str:
    return "index_only" if state["gate_decision"] == "index_only" else "vision_context"


def index_only_node(state: MonitoringState) -> Dict[str, Any]:
    """Record skipped routine frame in SQLite without waking heavy agents."""
    trace = list(state.get("trace", []))
    desc = (
        f"[Index-only] Routine {state['object_count']} {state['object_type']} "
        f"at {state['zone']}, {state['clock_hhmm']} (alt {state['altitude_m']:.1f}m)."
    )
    trace.append("Index-Only Node (stored lightweight record, no alert check needed)")
    return {
        "scene_description": desc,
        "memory_summary": "Skipped heavy memory/rule pass (redundant frame).",
        "alerts": [],
        "trace": trace,
    }


def vision_context_agent(state: MonitoringState) -> Dict[str, Any]:
    """Fuse visual detection label with drone telemetry context."""
    trace = list(state.get("trace", []))
    period = "after-hours" if state["after_hours"] else "daytime"
    sig_note = f" (sig: {state['vehicle_sig']})" if state.get("vehicle_sig") else ""
    desc = (
        f"{state['object_count']} {state['object_type']}{sig_note} spotted at "
        f"{state['zone']}, {state['clock_hhmm']} ({period}, alt {state['altitude_m']:.1f}m)."
    )
    trace.append(f"Vision-Context Agent [fused {state['object_type']} + telemetry]")
    return {"scene_description": desc, "trace": trace}


def memory_agent(state: MonitoringState) -> Dict[str, Any]:
    """Cross-frame context tracker for dwell duration and 24h repeat visits."""
    trace = list(state.get("trace", []))
    notes: List[str] = []
    if state["object_type"] == "Human" and state["dwell_seconds"] > 0:
        notes.append(f"dwell={state['dwell_seconds']}s in {state['zone']}")
    if state.get("vehicle_sig") and state["repeat_count_24h"] >= 2:
        notes.append(f"repeat_visit='{state['vehicle_sig']}' ({state['repeat_count_24h']}x/24h)")
    alt_drop = state["prev_altitude_m"] - state["altitude_m"]
    if alt_drop > 10.0:
        notes.append(f"rapid_alt_drop={alt_drop:.1f}m")
    summary = ", ".join(notes) if notes else "First sighting / nominal telemetry delta."
    trace.append(f"Memory & Cross-Frame Agent [{summary}]")
    return {"memory_summary": summary, "trace": trace}


def rule_alert_agent(state: MonitoringState) -> Dict[str, Any]:
    """Evaluate stateful R1-R5 security & safety rules."""
    trace = list(state.get("trace", []))
    alerts: List[Dict[str, str]] = []
    z = state["zone"]
    obj = state["object_type"]
    t = state["clock_hhmm"]
    after_hrs = state["after_hours"]
    alt_drop = state["prev_altitude_m"] - state["altitude_m"]

    # R1: After-Hours Loitering (Critical)
    if after_hrs and obj == "Human" and z in ("Main Gate", "Perimeter") and state["dwell_seconds"] >= 30:
        alerts.append({
            "rule_id": "R1",
            "alert_name": "After-Hours Loitering",
            "severity": "Critical",
            "message": f"Person loitering at {z}, {t} (dwell {state['dwell_seconds']}s).",
            "recommendation": "Notify on-call security guard and hold drone spotlight/camera lock.",
        })
    elif after_hrs and obj == "Human" and z in ("Main Gate", "Perimeter"):
        alerts.append({
            "rule_id": "R1-WATCH",
            "alert_name": "After-Hours Human Watch",
            "severity": "Warning",
            "message": f"After-hours Human detected at {z}, {t} (dwell {state['dwell_seconds']}s < 30s threshold).",
            "recommendation": "Continue tracking via safety-aware gate bypass until dwell clears.",
        })

    # R2: Restricted Perimeter Breach (High)
    if z == "Restricted Zone":
        alerts.append({
            "rule_id": "R2",
            "alert_name": "Restricted Perimeter Breach",
            "severity": "High",
            "message": f"{obj} entered Restricted Zone at {t}.",
            "recommendation": "Dispatch patrol verification and log incident snapshot.",
        })

    # R3: Repeat Vehicle Visit (Medium)
    if state.get("vehicle_sig") and state["repeat_count_24h"] >= 2:
        alerts.append({
            "rule_id": "R3",
            "alert_name": "Repeat Vehicle Visit",
            "severity": "Medium",
            "message": (
                f"Probable repeat visit: '{state['vehicle_sig']}' entered "
                f"{state['repeat_count_24h']} times today (latest {t} at {z})."
            ),
            "recommendation": "Verify vehicle authorization against delivery/resident whitelist.",
        })

    # R4: After-Hours Unscheduled Vehicle (High)
    if after_hrs and obj in ("Truck", "Van", "Trailer") and z in ("Garage", "Main Gate"):
        alerts.append({
            "rule_id": "R4",
            "alert_name": "After-Hours Unscheduled Vehicle",
            "severity": "High",
            "message": f"Unscheduled {obj} detected at {z}, {t}.",
            "recommendation": "Cross-check gate access log and capture zoomed plate frame.",
        })

    # R5: Drone Altitude Anomaly (Warning)
    if alt_drop > 10.0:
        alerts.append({
            "rule_id": "R5",
            "alert_name": "Drone Altitude Anomaly",
            "severity": "Warning",
            "message": (
                f"Rapid altitude drop of {alt_drop:.1f}m detected at {z}, {t} "
                f"({state['prev_altitude_m']:.1f}m -> {state['altitude_m']:.1f}m)."
            ),
            "recommendation": "Inspect drone health telemetry and prepare return-to-dock if persistent.",
        })

    fired = ", ".join(a["rule_id"] for a in alerts) if alerts else "0 alerts"
    trace.append(f"Rule & Alert Agent [R1-R5 evaluated -> {fired}]")
    return {"alerts": alerts, "trace": trace}


def build_monitoring_graph():
    workflow = StateGraph(MonitoringState)
    workflow.add_node("gate_agent", gate_agent)
    workflow.add_node("index_only", index_only_node)
    workflow.add_node("vision_context", vision_context_agent)
    workflow.add_node("memory_agent", memory_agent)
    workflow.add_node("rule_alert_agent", rule_alert_agent)

    workflow.set_entry_point("gate_agent")
    workflow.add_conditional_edges(
        "gate_agent",
        route_after_gate,
        {"index_only": "index_only", "vision_context": "vision_context"},
    )
    workflow.add_edge("index_only", END)
    workflow.add_edge("vision_context", "memory_agent")
    workflow.add_edge("memory_agent", "rule_alert_agent")
    workflow.add_edge("rule_alert_agent", END)
    return workflow.compile()


_MONITORING_GRAPH = None


def run_monitoring_agent(
    zone: str,
    clock_hhmm: str,
    object_type: str,
    object_count: int = 1,
    altitude_m: float = 24.0,
    prev_altitude_m: float = 25.0,
    dwell_seconds: int = 0,
    repeat_count_24h: int = 1,
    vehicle_sig: Optional[str] = None,
    same_as_prev_frame: bool = False,
) -> Dict[str, Any]:
    """Run one live telemetry + detection event through the Monitoring LangGraph."""
    global _MONITORING_GRAPH
    if _MONITORING_GRAPH is None:
        _MONITORING_GRAPH = build_monitoring_graph()

    initial_state: MonitoringState = {
        "zone": zone,
        "clock_hhmm": clock_hhmm,
        "object_type": object_type,
        "object_count": object_count,
        "altitude_m": float(altitude_m),
        "prev_altitude_m": float(prev_altitude_m),
        "dwell_seconds": int(dwell_seconds),
        "repeat_count_24h": int(repeat_count_24h),
        "vehicle_sig": vehicle_sig.strip() if vehicle_sig and vehicle_sig.strip() else None,
        "same_as_prev_frame": bool(same_as_prev_frame),
        "after_hours": False,
        "gate_decision": "",
        "safety_bypass": False,
        "scene_description": "",
        "memory_summary": "",
        "alerts": [],
        "trace": [],
    }
    return _MONITORING_GRAPH.invoke(initial_state)
