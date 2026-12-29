"""Read-only SQLite tools used by the FlytBase LangGraph Analyst Agent."""

from collections import Counter
import json
import sqlite3
from typing import Any, Dict, List, Optional


def tool_query_frames(
    db_path: str,
    source: str,
    object_filter: Optional[str] = None,
    zone_filter: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Query indexed drone frames by object, zone, and optional HH:MM time range."""
    conn = sqlite3.connect(db_path)
    q = (
        "SELECT frame_id, clock_hhmm, zone, altitude_m, objects_json, "
        "description, is_keyframe FROM frames WHERE source=?"
    )
    params: List[Any] = [source]
    if zone_filter:
        q += " AND zone=?"
        params.append(zone_filter)
    if start_time:
        q += " AND clock_hhmm>=?"
        params.append(start_time)
    if end_time:
        q += " AND clock_hhmm<=?"
        params.append(end_time)
    q += " ORDER BY frame_id"
    rows = conn.execute(q, params).fetchall()
    conn.close()

    results: List[Dict[str, Any]] = []
    for r in rows:
        objs = json.loads(r[4])
        if object_filter and objs.get(object_filter, 0) == 0:
            continue
        results.append({
            "frame_id": r[0],
            "time": r[1],
            "zone": r[2],
            "altitude_m": round(float(r[3]), 2),
            "objects": objs,
            "description": r[5],
            "is_keyframe": r[6],
        })
    return results[:limit]


def tool_get_all_stats(db_path: str, source: str) -> Dict[str, Any]:
    """Compute patrol-wide summary stats across indexed frames and keyframes."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT zone, altitude_m, objects_json, is_keyframe FROM frames WHERE source=?",
        (source,),
    ).fetchall()
    conn.close()

    total_objs: Counter = Counter()
    zones: Counter = Counter()
    alts = [float(r[1]) for r in rows]
    keyframes = 0
    for r in rows:
        if r[3] == 1:
            keyframes += 1
            total_objs.update(json.loads(r[2]))
            zones[r[0]] += 1

    return {
        "total_frames": len(rows),
        "keyframes": keyframes,
        "object_counts": dict(total_objs.most_common()),
        "zone_counts": dict(zones.most_common()),
        "alt_min_m": round(min(alts), 1) if alts else 0.0,
        "alt_max_m": round(max(alts), 1) if alts else 0.0,
        "alt_mean_m": round(sum(alts) / len(alts), 1) if alts else 0.0,
    }


def tool_get_alerts(
    db_path: str, source: str, zone_filter: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieve triggered R1-R5 security and safety alerts from SQLite."""
    conn = sqlite3.connect(db_path)
    q = (
        "SELECT rule_id, alert_name, severity, timestamp, zone, message, "
        "recommendation, frame_id FROM alerts WHERE source=?"
    )
    params: List[Any] = [source]
    if zone_filter:
        q += " AND zone=?"
        params.append(zone_filter)
    q += " ORDER BY id"
    rows = conn.execute(q, params).fetchall()
    conn.close()
    return [
        {
            "rule_id": r[0],
            "alert_name": r[1],
            "severity": r[2],
            "time": str(r[3])[11:19] if len(str(r[3])) >= 19 else str(r[3]),
            "zone": r[4],
            "message": r[5],
            "recommendation": r[6],
            "frame_id": r[7],
        }
        for r in rows
    ]


def tool_one_sentence_summary(db_path: str, source: str) -> str:
    """Build a crisp, grounded one-sentence patrol summary."""
    stats = tool_get_all_stats(db_path, source)
    alerts = tool_get_alerts(db_path, source)
    top_objs = ", ".join(f"{v} {k}" for k, v in list(stats["object_counts"].items())[:4]) or "no objects"
    if not alerts:
        return (
            f"Routine {source.upper()} patrol logged {stats['total_frames']} frames "
            f"({stats['keyframes']} keyframes, alt {stats['alt_min_m']:.1f}–{stats['alt_max_m']:.1f} m) "
            f"with {top_objs} and 0 security alerts."
        )
    crit = sum(1 for a in alerts if a["severity"] == "Critical")
    return (
        f"{source.upper()} stream logged {stats['total_frames']} frames "
        f"({stats['keyframes']} keyframes) with {top_objs}, triggering "
        f"{len(alerts)} alert(s) including {crit} Critical incident(s)."
    )
