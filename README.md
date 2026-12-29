# FlytBase Drone Security Analyst — 2-Graph LangGraph Edition

A multi-agent **LangGraph** prototype for docked-drone security monitoring, combining real **AU-AIR** video + Parrot Bebop 2 flight telemetry with a 16-event **Synthetic 24h Edge-Case Pack**.

## Architecture
- **Pipeline 1 (`agents/monitoring_graph.py`):** `Gate Agent` (safety-aware after-hours Human bypass) → conditional `Index-Only` or `Vision-Context Agent` → `Memory & Cross-Frame Agent` → `Rule & Alert Agent (R1–R5)`
- **Pipeline 2 (`agents/analyst_graph.py`):** `Supervisor / Router Agent` → `SQL Tool Executor` (`agents/tools.py`) → conditional `Alert Triage Agent` → `Synthesizer Agent` (optional Gemini 2.5 Flash or deterministic grounded fallback)
- **Live Dashboard (`app.py`):** 6 tabs including a live **Mermaid Architecture** diagram, video + telemetry, alerts, time/object Frame Index Search with bounding boxes, LangGraph Analyst Q&A with execution traces, and ablation experiments.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Set an optional `GOOGLE_API_KEY` in the sidebar or `.streamlit/secrets.toml` to enable live **Gemini 2.5 Flash** synthesis; leaving it blank uses deterministic grounded synthesis with zero failures.
