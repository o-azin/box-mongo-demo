# Box + MongoDB Atlas — Multi-Agent AP Fraud Detection

An end-to-end demo showing how **Box** (storage + AI extraction) and **MongoDB Atlas**
(operational data, vector search, agent memory) combine into an agentic accounts-payable
pipeline that catches duplicates, vendor impersonation, price anomalies, and
3-way-match breaks before payment.

The pipeline is a **LangGraph team of 7 agents** — 4 deterministic specialists
running in parallel, fanned into 3 Claude-powered reasoning agents (Supervisor,
Fraud Investigator, Vendor Onboarding) — with full forensic traces visible in
the dashboard's *AP Control Tower* tab.

A legacy single-agent Claude-only path is preserved in the *See It Live* tab
for the "before / after" portion of the narrative.

---

## Architecture

```
Box (invoice PDF)
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│ Tier 1 — 4 parallel specialists                         │
│   intake → duplicate_detector, three_way_match,         │
│            price_anomaly, vendor_reputation             │
└─────────────────────────────────────────────────────────┘
      │ signals + evidence
      ▼
┌─────────────────────────────────────────────────────────┐
│ Tier 2 — 3 Claude agents (LangGraph, conditional)       │
│   supervisor → fraud_investigator | vendor_onboarding   │
│                              │                          │
│                              ▼                          │
│                    Claude Managed Agent                 │
│                  (Anthropic sessions API,               │
│                   MongoDB MCP for verification)         │
└─────────────────────────────────────────────────────────┘
      │
      ▼
MongoDB Atlas (operational store + Vector Search + agent memory)
```

---

## Prerequisites

| Tool | Why | How |
|---|---|---|
| Python ≥ 3.11 | App runtime | `pyenv` / system |
| Node ≥ 18 + `npx` | Runs `mongodb-mcp-server` | nodejs.org |
| `cloudflared` | Exposes the local MCP server to Anthropic's Managed Agent runtime | `brew install cloudflared` |
| **MongoDB Atlas** cluster (M0+ with Vector Search) | Operational store + RAG | atlas.mongodb.com |
| **Box** developer app (JWT auth) | Document storage + Box AI extraction | developer.box.com |
| **Anthropic** API key (with Managed Agents beta enabled) | Claude reasoning agents | console.anthropic.com |
| **Voyage AI** API key | Vendor + RAG embeddings | dash.voyageai.com |

---

## Quickstart

```bash
git clone git@github.com:<your-account>/Box-Agent.git
cd Box-Agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env             # then edit with your credentials
cp .mcp.json.example .mcp.json   # optional — only if you also want MCP in your IDE

# One-time data setup
python setup_vector_index.py     # creates the Atlas Vector Search index
python seed_data.py              # seeds ~30 vendors + ~100 invoices (with embeddings)
python seed_3way_scenarios.py    # uploads the 3-way-match scenario PDFs to Box + Atlas

# Run the demo
bash scripts/start_mcp_tunnel.sh &        # in one terminal — keep this running
streamlit run dashboard.py                # in another — opens http://localhost:8501
```

---

## Configuration

### `.env`

Copy `.env.example` to `.env` and fill in every value:

```
# Box (JWT app)
BOX_CLIENT_ID, BOX_CLIENT_SECRET, BOX_USER_ID,
BOX_ENTERPRISE_ID, BOX_WEBHOOK_PRIMARY_KEY,
BOX_FOLDER_ID, BOX_USER_LOGIN

# MongoDB Atlas
MONGO_URI=mongodb+srv://USER:PASSWORD@cluster.mongodb.net/?retryWrites=true&w=majority
MONGO_DB_NAME, MONGO_COLLECTION=ap_documents

# Anthropic
ANTHROPIC_API_KEY, CLAUDE_MODEL=claude-sonnet-4-5

# Voyage AI
VOYAGE_API_KEY
```

`.env` is gitignored — never commit it.

### `.mcp.json` (optional — IDE-side MCP)

Only needed if you also want your IDE (Claude Desktop, Cursor, etc.) to talk
to the same MongoDB MCP server. The demo itself uses the HTTP-transport server
spawned by `scripts/start_mcp_tunnel.sh`.

---

## Running the demo

The dashboard exposes both narratives:

1. **See It Live** — legacy single-Claude path (managed agent + MCP).
2. **AP Control Tower** — the 7-agent LangGraph team with forensic traces.

For a CLI run of the multi-agent path against a single Box file:

```bash
python run_ap_control_tower.py <BOX_FILE_ID>
python run_ap_control_tower.py --all-scenarios   # every seeded scenario
```

---

## Troubleshooting

### Managed agent fails with `502` on the first MCP call

Cloudflare Quick Tunnels are ephemeral — Cloudflare revokes them after
prolonged idle. The dashboard now pre-flights the tunnel before every
managed-agent session and fails fast with an actionable message. Fix:

```bash
pkill -f "cloudflared tunnel"
bash scripts/start_mcp_tunnel.sh &
```

The script writes the new public URL to `.mcp_tunnel_url`; the agent
registration is refreshed automatically on the next demo run.

### `mongodb-mcp-server` won't bind port 3030

```bash
lsof -nP -iTCP:3030 -sTCP:LISTEN     # find the stale process
kill <pid>
```

Or set a different port: `MCP_HTTP_PORT=3031 bash scripts/start_mcp_tunnel.sh`.

---

## Repository layout

```
agents/                  # the 7-agent LangGraph team
  intake.py              # Tier-1 specialists
  duplicate_detector.py
  three_way_match.py
  price_anomaly.py
  vendor_reputation.py
  supervisor.py          # Tier-2 Claude agents
  fraud_investigator.py
  vendor_onboarding.py
  graph.py               # LangGraph wiring
agent_managed.py         # Claude Managed Agent (sessions API) for See-It-Live
managed_agent_setup.py   # agent / environment registration + MCP wiring
mongo_client.py          # Atlas CRUD + vendor search (exact / fuzzy / vector)
box_extractor.py         # Box AI Enhanced Extract wrapper
chunk_and_embed.py       # LangChain × MongoDB RAG pipeline
dashboard.py             # Streamlit UI (6 tabs)
ap_control_tower_ui.py   # forensic multi-agent panel
scripts/start_mcp_tunnel.sh   # MCP server + Cloudflare tunnel orchestrator
sample_invoices/, sample_3way_scenarios/, sample_livefire/
                         # demo PDFs
```

---

## License

Internal MongoDB Solution Architect demo asset. Do not distribute externally
without approval.
