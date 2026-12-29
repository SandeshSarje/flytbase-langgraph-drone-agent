"""FlytBase Drone Security Analyst — 2-Graph LangGraph Multi-Agent Dashboard."""

from collections import Counter
import json
import os
import sqlite3

import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st
import streamlit.components.v1 as components

from agents.analyst_graph import run_analyst_agent
from agents.monitoring_graph import run_monitoring_agent
from agents.tools import tool_one_sentence_summary

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "security_index.db")
VIDEO_PATH = os.path.join(BASE_DIR, "patrol_clip.mp4")
CHART_PATH = os.path.join(BASE_DIR, "report_experiments.png")
AUAIR_JSON = os.path.join(BASE_DIR, "auair_clean_slice.json")
FRAMES_DIR = os.path.join(BASE_DIR, "frames")

st.set_page_config(
    page_title="Drone Security Analyst (LangGraph)",
    page_icon="🛸",
    layout="wide",
)

SEV_COLORS = {
    "Critical": "#dc2626",
    "High": "#ea580c",
    "Medium": "#d97706",
    "Warning": "#2563eb",
}

MERMAID_DIAGRAM = """flowchart TB
    subgraph S1["Pipeline 1: Autonomous Monitoring Graph"]
        A["Input Frame and Telemetry"] --> B["Gate Agent (Safety-Aware Bypass)"]
        B -->|"Skip routine dup"| C["Index-Only Node (SQLite)"]
        B -->|"Analyze or after-hours Human"| D["Vision-Context Agent"]
        D --> E["Memory and Cross-Frame Agent"]
        E --> F["Rule and Alert Agent (R1-R5)"]
        F --> G["SQLite Store (frames and alerts)"]
    end

    subgraph S2["Pipeline 2: Analyst Q and A Graph"]
        Q["User Question"] --> R["Supervisor Router Agent"]
        R -->|"Intent and entities"| T["SQL Tool Executor"]
        T -->|"Alerts or summary"| U["Alert Triage Agent"]
        T -->|"Object or telemetry"| S["Synthesizer Agent (Gemini or Fallback)"]
        U --> S
        S --> V["Grounded Answer and Trace"]
    end

    G -.->|"Read-only SQL tools"| T
"""


def render_mermaid(code: str, height: int = 580) -> None:
    safe_json = json.dumps(code.strip())
    html = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        body {{ margin: 0; padding: 8px; background: #ffffff; font-family: system-ui, -apple-system, sans-serif; }}
        .wrap {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; background: #f8fafc; overflow-x: auto; text-align: center; }}
      </style>
    </head>
    <body>
      <div id="diagram" class="wrap">Rendering LangGraph architecture...</div>
      <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
      <script>
        (async () => {{
          const container = document.getElementById("diagram");
          try {{
            mermaid.initialize({{ startOnLoad: false, theme: "default", securityLevel: "loose" }});
            const def = {safe_json};
            const {{ svg }} = await mermaid.render("flytbaseArch", def);
            container.innerHTML = svg;
          }} catch (e) {{
            container.innerHTML = "<pre style='text-align:left;color:#991b1b;font-size:12px;'>" + String(e) + "</pre>";
          }}
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=True)


@st.cache_data
def load_auair_bboxes():
    if not os.path.exists(AUAIR_JSON):
        return {}
    with open(AUAIR_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {x["image_name"]: (x["image_width"], x["image_height"], x["bboxes"]) for x in raw}


def draw_boxes(img_path, orig_w, orig_h, bboxes):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    sx, sy = img.width / orig_w, img.height / orig_h
    colors = {
        "Human": "#ef4444",
        "Truck": "#f59e0b",
        "Van": "#3b82f6",
        "Car": "#10b981",
        "Trailer": "#8b5cf6",
    }
    for b in bboxes:
        x1, y1 = b["left"] * sx, b["top"] * sy
        x2, y2 = (b["left"] + b["width"]) * sx, (b["top"] + b["height"]) * sy
        c = colors.get(b["class"], "#eab308")
        draw.rectangle([x1, y1, x2, y2], outline=c, width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), b["class"], fill=c)
    return img


def get_gemini_key(user_key: str) -> str:
    if user_key and user_key.strip():
        return user_key.strip()
    try:
        return str(st.secrets.get("GOOGLE_API_KEY", "")).strip()
    except Exception:
        return os.environ.get("GOOGLE_API_KEY", "").strip()


# --- Sidebar ---
st.sidebar.title("🛸 FlytBase LangGraph Agent")
dataset_label = st.sidebar.radio(
    "Active Stream",
    ["AU-AIR Real Drone Patrol (Day)", "Synthetic 24h Edge-Case Pack"],
)
source = "auair" if "AU-AIR" in dataset_label else "synthetic"

st.sidebar.subheader("Optional: Live Gemini LLM")
user_api_key = st.sidebar.text_input(
    "Gemini API Key (optional)",
    type="password",
    help="Leave blank for deterministic grounded synthesis inside LangGraph (zero failures).",
)
active_api_key = get_gemini_key(user_api_key)
if active_api_key:
    st.sidebar.success("Synthesizer: **Gemini 2.5 Flash**")
else:
    st.sidebar.info("Synthesizer: **Deterministic Grounded**")

st.sidebar.subheader("Run Pipeline 1: Live Event Graph")
with st.sidebar.form("monitoring_graph_form"):
    ev_zone = st.selectbox("Zone", ["Main Gate", "Garage", "Restricted Zone", "Perimeter", "Service Road"])
    ev_time = st.text_input("Time (HH:MM)", "00:05")
    ev_obj = st.selectbox("Object", ["Human", "Truck", "Van", "Car", "Trailer"])
    ev_dwell = st.slider("Dwell duration (s)", 0, 90, 35, step=5)
    ev_repeat = st.number_input("24h repeat count", min_value=1, max_value=10, value=1)
    ev_sig = st.text_input("Vehicle signature (optional)", "blue_ford_f150" if ev_obj in ("Truck", "Van") else "")
    ev_alt_drop = st.checkbox("Simulate sudden altitude drop (-15m)")
    ev_same_prev = st.checkbox("Same as previous frame (test gate)")
    submitted = st.form_submit_button("Run Monitoring LangGraph")

if submitted:
    mon_res = run_monitoring_agent(
        zone=ev_zone,
        clock_hhmm=ev_time,
        object_type=ev_obj,
        altitude_m=14.0 if ev_alt_drop else 24.0,
        prev_altitude_m=29.0 if ev_alt_drop else 25.0,
        dwell_seconds=ev_dwell,
        repeat_count_24h=ev_repeat,
        vehicle_sig=ev_sig,
        same_as_prev_frame=ev_same_prev,
    )
    st.sidebar.markdown("**Pipeline 1 Execution Trace:**")
    for step in mon_res["trace"]:
        st.sidebar.caption(f"→ `{step}`")
    if mon_res["alerts"]:
        lines = [f"- **[{a['rule_id']} · {a['severity']}]** {a['message']}" for a in mon_res["alerts"]]
        st.sidebar.error("Alerts triggered:\n" + "\n".join(lines))
    else:
        st.sidebar.success("No alert raised — routine activity logged.")

# --- Load SQLite Data ---
if not os.path.exists(DB_PATH):
    st.error("Missing `security_index.db`. Place your verified data files alongside `app.py`.")
    st.stop()

conn = sqlite3.connect(DB_PATH)
frames_df = pd.read_sql_query(
    "SELECT frame_id, clock_hhmm, zone, altitude_m, objects_json, description, image_name, is_keyframe "
    "FROM frames WHERE source=? ORDER BY frame_id",
    conn,
    params=(source,),
)
alerts_df = pd.read_sql_query(
    "SELECT rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id "
    "FROM alerts WHERE source=? ORDER BY id",
    conn,
    params=(source,),
)
conn.close()
summary_text = tool_one_sentence_summary(DB_PATH, source)

# --- Header & KPIs ---
st.title("Drone Security Analyst Agent")
st.caption("2-Graph LangGraph Multi-Agent Architecture · Real AU-AIR Telemetry + Video · SQLite Frame Index · Stateful R1–R5 Alerting")
st.info(f"**AI One-Sentence Summary:** {summary_text}")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Frames Indexed", len(frames_df))
k2.metric("Keyframes Analyzed", int(frames_df["is_keyframe"].sum()))
k3.metric("Alerts Fired", len(alerts_df))
crit_cnt = int((alerts_df["severity"] == "Critical").sum()) if len(alerts_df) else 0
k4.metric("Altitude Range", f"{frames_df['altitude_m'].min():.1f}–{frames_df['altitude_m'].max():.1f} m", f"{crit_cnt} Critical")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview & Video",
    "Architecture (Live Mermaid)",
    "Alerts & Actions",
    "Frame Index Search",
    "LangGraph Analyst Q&A",
    "Experiments",
])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Patrol Video Feed (AU-AIR Sequence 20190906150731)")
        if os.path.exists(VIDEO_PATH):
            st.video(VIDEO_PATH)
        st.caption("Synced to real Parrot Bebop 2 flight telemetry (latitude, longitude, altitude, velocity, attitude).")
    with c2:
        st.subheader("Object Counts (Keyframes)")
        counts: Counter = Counter()
        for _, row in frames_df[frames_df["is_keyframe"] == 1].iterrows():
            counts.update(json.loads(row["objects_json"]))
        if counts:
            st.bar_chart(pd.DataFrame.from_dict(counts, orient="index", columns=["Count"]).sort_values("Count", ascending=False))
        st.subheader("Drone Altitude Telemetry (m)")
        st.line_chart(frames_df.set_index("frame_id")["altitude_m"])

with tab2:
    st.subheader("2-Graph LangGraph Multi-Agent Architecture")
    st.markdown(
        "This app runs **two coordinated LangGraph `StateGraph` workflows** — one for live ingestion/alerting "
        "(**use the sidebar form** to test it step by step) and one for interactive Q&A (**Tab 5**)."
    )
    render_mermaid(MERMAID_DIAGRAM, height=560)
    st.markdown(
        """
| Agent / Node | Pipeline | Responsibility |
| :--- | :--- | :--- |
| **Gate Agent** | Pipeline 1 (`monitoring_graph.py`) | Skips redundant daytime frames (`Δalt ≤ 3m`) with an **after-hours Human safety bypass** |
| **Vision-Context Agent** | Pipeline 1 | Fuses detections + GPS/altitude telemetry into grounded scene descriptions |
| **Memory & Cross-Frame Agent** | Pipeline 1 | Tracks dwell duration (≥ 30s) and 24h repeat vehicle signatures |
| **Rule & Alert Agent** | Pipeline 1 | Evaluates `R1`–`R5` with cooldown deduplication and recommended actions |
| **Supervisor / Router Agent** | Pipeline 2 (`analyst_graph.py`) | Classifies intent (`summary`, `object_search`, `telemetry_query`, `alert_check`) + entities |
| **SQL Tool Executor** | Pipeline 2 | Executes read-only SQLite queries (`agents/tools.py`) — zero invented facts |
| **Alert Triage Agent** | Pipeline 2 (conditional) | Ranks active incidents (`Critical → High → Medium → Warning`) |
| **Synthesizer Agent** | Pipeline 2 | Uses **Gemini 2.5 Flash** when keyed, else **Deterministic Grounded** fallback |
        """
    )

with tab3:
    st.subheader(f"Security & Safety Alerts ({len(alerts_df)})")
    if alerts_df.empty:
        st.success("0 false alerts on routine daytime AU-AIR patrol. Switch the sidebar to **Synthetic 24h Edge-Case Pack** to inspect R1–R5 incidents (including `00:01` midnight loitering).")
    else:
        for _, a in alerts_df.iterrows():
            color = SEV_COLORS.get(a["severity"], "#475569")
            st.markdown(
                f"""<div style="border-left:5px solid {color}; padding:10px 14px; margin-bottom:10px; background:#f8fafc; border-radius:6px;">
                <strong style="color:{color};">[{a['rule_id']} · {a['severity']}] {a['alert_name']}</strong>
                &nbsp;|&nbsp; <code>{str(a['timestamp'])[11:19]}</code> @ <strong>{a['zone']}</strong><br/>
                <span>{a['message']}</span><br/>
                <small><b>Recommended Action:</b> {a['recommendation']}</small>
                </div>""",
                unsafe_allow_html=True,
            )

with tab4:
    st.subheader("Frame-by-Frame Index Search")
    fc1, fc2, fc3 = st.columns(3)
    obj_filter = fc1.selectbox("Filter by Object", ["All", "Human", "Car", "Truck", "Van", "Trailer", "Bicycle", "Motorbike", "Bus"])
    zone_filter = fc2.selectbox("Filter by Zone", ["All"] + sorted(frames_df["zone"].unique().tolist()))
    text_q = fc3.text_input("Keyword search", "")

    time_options = sorted(frames_df["clock_hhmm"].unique().tolist())
    tc1, tc2 = st.columns(2)
    start_t = tc1.selectbox("Start Time", time_options, index=0)
    end_t = tc2.selectbox("End Time", time_options, index=len(time_options) - 1)

    filtered = frames_df.copy()
    if start_t <= end_t:
        filtered = filtered[(filtered["clock_hhmm"] >= start_t) & (filtered["clock_hhmm"] <= end_t)]
    else:
        st.warning("Start Time is after End Time — showing all times.")
    if obj_filter != "All":
        filtered = filtered[filtered["objects_json"].apply(lambda s: json.loads(s).get(obj_filter, 0) > 0)]
    if zone_filter != "All":
        filtered = filtered[filtered["zone"] == zone_filter]
    if text_q.strip():
        tq = text_q.strip().lower()
        filtered = filtered[filtered["description"].str.lower().str.contains(tq) | filtered["objects_json"].str.lower().str.contains(tq)]

    st.write(f"Showing **{len(filtered)}** matching frame(s).")
    st.dataframe(filtered[["frame_id", "clock_hhmm", "zone", "altitude_m", "description"]], use_container_width=True, height=280)

    if source == "auair" and len(filtered) > 0:
        bbox_map = load_auair_bboxes()
        pick_id = st.selectbox("Inspect Frame with Bounding Boxes", filtered["frame_id"].tolist()[:40])
        row = filtered[filtered["frame_id"] == pick_id].iloc[0]
        img_path = os.path.join(FRAMES_DIR, row["image_name"])
        if os.path.exists(img_path) and row["image_name"] in bbox_map:
            ow, oh, bbs = bbox_map[row["image_name"]]
            st.image(draw_boxes(img_path, ow, oh, bbs), caption=f"Frame {pick_id} · {row['clock_hhmm']} · {row['zone']} · alt {row['altitude_m']:.1f}m", width=640)

with tab5:
    st.subheader("Pipeline 2: LangGraph Multi-Agent Analyst Q&A")
    st.caption("Router Agent → SQL Tool Executor → *(conditional)* Alert Triage Agent → Synthesizer (Gemini 2.5 Flash or deterministic fallback)")

    if "lg_question" not in st.session_state:
        st.session_state["lg_question"] = "What objects were in the video?"

    qc1, qc2, qc3, qc4 = st.columns(4)
    if qc1.button("What objects were seen?"):
        st.session_state["lg_question"] = "What objects were in the video?"
    if qc2.button("Show all truck events"):
        st.session_state["lg_question"] = "Show all truck events"
    if qc3.button("Any midnight / loitering alerts?"):
        st.session_state["lg_question"] = "Any loitering or midnight alerts?"
    if qc4.button("What was the altitude range?"):
        st.session_state["lg_question"] = "What was the altitude range?"

    user_q = st.text_input("Your question:", value=st.session_state["lg_question"])
    if user_q:
        result = run_analyst_agent(DB_PATH, source, user_q, api_key=active_api_key or None)
        st.markdown(result["answer"])
        st.caption(f"**Engine:** {result['engine_used']}")

        with st.expander("Inspect LangGraph Execution Trace & Retrieved Evidence", expanded=True):
            st.markdown(" **→** ".join(f"`{step}`" for step in result["trace"]))
            if result["alerts"]:
                st.write(f"**Alerts retrieved ({len(result['alerts'])}):**")
                st.dataframe(pd.DataFrame(result["alerts"])[["rule_id", "severity", "time", "zone", "message"]], use_container_width=True)
            if result["evidence"]:
                st.write("**Evidence payload:**")
                st.json(result["evidence"][:4])

with tab6:
    st.subheader("Experiments & Ablation Results")
    st.markdown(
        """
- **Safety-Aware Fix (Key Discovery):** Our initial naive keyframe gate dropped stationary consecutive frames (`same_obj, same_zone, Δalt ≤ 3m`) — which **silently swallowed the Critical R1 midnight loitering alert**. Adding an *after-hours Human safety bypass* inside `Gate Agent` restored **5/5 true incident detection (8/8 tests passed)**.
- **Keyframe Gating (AU-AIR):** `120 → 108` keyframes processed (**10.0% saved** even on active moving traffic; stationary night patrols save far more).
- **Cooldown Deduplication:** Reduced synthetic alerts from **8 → 5** (**37.5% spam reduction**, eliminating duplicate `R1` and `R4` alerts).
        """
    )
    if os.path.exists(CHART_PATH):
        st.image(CHART_PATH, use_container_width=True)