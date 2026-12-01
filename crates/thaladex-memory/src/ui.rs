pub const VIEWER_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Thaladex Memory Observatory</title>
<style>
  :root {
    --bg: #080d16;
    --bg-elev: #0e1523;
    --card: #121b2d;
    --card-alt: #0f1727;
    --border: #22314d;
    --border-hi: #30476e;
    --text: #e6eefb;
    --muted: #8ea3c4;
    --accent: #38bdf8;
    --accent-2: #0ea5e9;
    --violet: #a78bfa;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 20px;
    border-bottom: 1px solid var(--border);
    background: rgba(11, 17, 29, 0.96);
    backdrop-filter: blur(8px);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-mark {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }
  header h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.25px;
  }
  .ver-pill {
    font-size: 11px;
    font-family: var(--mono);
    color: var(--accent);
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 999px;
    padding: 2px 8px;
  }
  .header-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .corpus-bar {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .corpus-bar input {
    width: 170px;
    margin: 0;
    padding: 6px 9px;
    font-size: 12px;
  }
  .health-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted);
    cursor: pointer;
  }
  .health-pill.ok {
    border-color: rgba(52, 211, 153, 0.45);
    background: rgba(52, 211, 153, 0.1);
    color: var(--ok);
  }
  .health-pill.err {
    border-color: rgba(248, 113, 113, 0.45);
    background: rgba(248, 113, 113, 0.12);
    color: var(--err);
  }
  .health-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }
  nav {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  nav a {
    color: var(--muted);
    text-decoration: none;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
  }
  nav a:hover, nav a.active {
    color: var(--accent);
    background: rgba(56, 189, 248, 0.1);
  }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 10px 20px 0;
    max-width: 1480px;
    margin: 0 auto;
    border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    width: auto;
    margin: 0;
    padding: 10px 16px;
    background: transparent;
    color: var(--muted);
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 6px 6px 0 0;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .tab-btn:hover {
    color: var(--text);
    background: rgba(56, 189, 248, 0.06);
  }
  .tab-btn.active {
    color: var(--accent);
    border-bottom-color: var(--accent);
    background: rgba(56, 189, 248, 0.09);
  }
  main {
    max-width: 1480px;
    margin: 0 auto;
    padding: 16px 20px 32px;
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    align-items: start;
  }
  .grid-compiler {
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .grid-2, .grid-compiler { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 12px;
  }
  h2 {
    margin: 0;
    font-size: 13px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.7px;
  }
  h3 {
    margin: 0 0 8px;
    font-size: 12px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  label.field-label {
    display: block;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
    font-weight: 600;
    letter-spacing: 0.3px;
  }
  input, select, textarea, button {
    width: 100%;
    background: var(--bg-elev);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 13px;
    margin-bottom: 8px;
    font-family: inherit;
  }
  input:focus, select:focus, textarea:focus {
    outline: none;
    border-color: var(--accent);
  }
  input[type="range"] {
    padding: 0;
    height: 28px;
    accent-color: var(--accent);
    background: transparent;
    border: none;
  }
  button {
    background: var(--accent);
    color: #04101c;
    font-weight: 700;
    cursor: pointer;
    border: none;
    transition: opacity 0.15s ease;
  }
  button:hover { opacity: 0.9; }
  button.secondary {
    width: auto;
    margin: 0;
    padding: 6px 12px;
    background: #18253d;
    color: var(--accent);
    border: 1px solid var(--border-hi);
    font-size: 12px;
  }
  button.secondary:hover { background: #1e2f4d; }
  button.warn-btn {
    width: auto;
    margin: 0;
    padding: 6px 12px;
    background: rgba(251, 191, 36, 0.15);
    color: var(--warn);
    border: 1px solid rgba(251, 191, 36, 0.45);
    font-size: 12px;
  }
  button.ok-btn {
    width: auto;
    margin: 0;
    padding: 4px 10px;
    background: rgba(52, 211, 153, 0.15);
    color: var(--ok);
    border: 1px solid rgba(52, 211, 153, 0.45);
    font-size: 11px;
  }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .row-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  .row-budget { display: grid; grid-template-columns: 1fr 100px; gap: 8px; align-items: center; }
  @media (max-width: 640px) {
    .row-2, .row-3 { grid-template-columns: 1fr; }
  }
  .toggles {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 6px 0 12px;
  }
  .toggle-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    background: var(--bg-elev);
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
  .toggle-pill input[type="checkbox"] {
    width: auto;
    margin: 0;
    accent-color: var(--accent);
  }
  .meter-wrap {
    margin: 12px 0;
    padding: 12px;
    border-radius: 8px;
    background: var(--bg-elev);
    border: 1px solid var(--border);
  }
  .meter-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    margin-bottom: 8px;
  }
  .meter-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: #172236;
    overflow: hidden;
  }
  .meter-fill {
    height: 100%;
    width: 0%;
    border-radius: 999px;
    background: var(--accent);
    transition: width 0.25s ease;
  }
  .meter-fill.warn { background: var(--warn); }
  .meter-fill.err { background: var(--err); }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 6px 0;
  }
  .chip {
    display: inline-block;
    background: #172338;
    border: 1px solid #2b3f66;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 11px;
    font-family: var(--mono);
    color: var(--accent);
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    font-family: var(--mono);
    background: #1b2840;
    color: var(--text);
    border: 1px solid var(--border-hi);
  }
  .badge.kind-core_block { color: #f472b6; border-color: rgba(244, 114, 182, 0.4); background: rgba(244, 114, 182, 0.12); }
  .badge.kind-foresight { color: var(--warn); border-color: rgba(251, 191, 36, 0.45); background: rgba(251, 191, 36, 0.12); }
  .badge.kind-scene { color: var(--violet); border-color: rgba(167, 139, 250, 0.45); background: rgba(167, 139, 250, 0.12); }
  .badge.kind-trajectory { color: var(--ok); border-color: rgba(52, 211, 153, 0.45); background: rgba(52, 211, 153, 0.12); }
  .badge.kind-fact, .badge.kind-episode, .badge.kind-vault { color: var(--accent); border-color: rgba(56, 189, 248, 0.4); background: rgba(56, 189, 248, 0.12); }
  .badge.reason-budget_exceeded { color: var(--warn); border-color: rgba(251, 191, 36, 0.45); background: rgba(251, 191, 36, 0.12); }
  .badge.reason-redundant { color: var(--violet); border-color: rgba(167, 139, 250, 0.45); background: rgba(167, 139, 250, 0.12); }
  .badge.reason-superseded { color: var(--err); border-color: rgba(248, 113, 113, 0.45); background: rgba(248, 113, 113, 0.12); }
  .badge.reason-empty { color: var(--muted); border-color: var(--border-hi); background: #162033; }
  .badge.status-open { color: var(--warn); border-color: rgba(251, 191, 36, 0.45); background: rgba(251, 191, 36, 0.12); }
  .badge.status-resolved { color: var(--ok); border-color: rgba(52, 211, 153, 0.45); background: rgba(52, 211, 153, 0.12); }
  .badge.status-expired { color: var(--err); border-color: rgba(248, 113, 113, 0.45); background: rgba(248, 113, 113, 0.12); }
  .badge.outcome-success { color: var(--ok); border-color: rgba(52, 211, 153, 0.45); background: rgba(52, 211, 153, 0.12); }
  .badge.outcome-failure { color: var(--err); border-color: rgba(248, 113, 113, 0.45); background: rgba(248, 113, 113, 0.12); }
  .banner {
    padding: 9px 12px;
    border-radius: 6px;
    font-size: 12px;
    margin: 8px 0;
  }
  .banner.warn { background: rgba(251, 191, 36, 0.12); border: 1px solid var(--warn); color: var(--warn); }
  .banner.err { background: rgba(248, 113, 113, 0.12); border: 1px solid var(--err); color: var(--err); }
  .banner.ok { background: rgba(52, 211, 153, 0.12); border: 1px solid var(--ok); color: var(--ok); }
  .item-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .item-card {
    background: var(--card-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
  }
  .item-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
    font-size: 11px;
    color: var(--muted);
  }
  .item-text {
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 12.5px;
  }
  .item-sub {
    color: var(--muted);
    font-size: 11.5px;
    margin-top: 4px;
  }
  pre#ccPreview {
    margin: 0;
    padding: 12px;
    background: #070b12;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: #dbeafe;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.5;
    max-height: 560px;
    overflow: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .muted { color: var(--muted); font-size: 12px; }
  .empty-state {
    padding: 14px;
    text-align: center;
    color: var(--muted);
    font-size: 12.5px;
    border: 1px dashed var(--border);
    border-radius: 8px;
  }
  .form-box {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 12px;
  }
  .step-list {
    margin: 6px 0 0 18px;
    padding: 0;
    font-size: 12px;
    color: var(--text);
  }
  .step-list li { margin-bottom: 2px; }
  svg#graph {
    width: 100%;
    height: 440px;
    background: #070b12;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11px;
    color: var(--muted);
    margin-top: 8px;
  }
  .legend-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 5px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-mark" aria-hidden="true"></span>
    <h1>Thaladex Memory Observatory</h1>
    <span class="ver-pill">v0.3</span>
  </div>
  <div class="header-right">
    <div class="corpus-bar">
      <input id="globalCorpus" placeholder="Corpus filter (all)" aria-label="Global corpus filter"/>
      <button type="button" class="secondary" id="applyCorpusBtn">Apply</button>
    </div>
    <button type="button" class="health-pill" id="healthPill" title="Check /health">
      <span class="health-dot"></span>
      <span id="healthText">Checking...</span>
    </button>
    <nav>
      <a href="/viewer" class="active">Observatory</a>
      <a href="/folio">Folio Ledger</a>
      <a href="/health">Health</a>
    </nav>
  </div>
</header>

<div class="tabs" role="tablist">
  <button type="button" class="tab-btn active" data-tab="compiler" role="tab" aria-selected="true">Context Compiler</button>
  <button type="button" class="tab-btn" data-tab="search" role="tab" aria-selected="false">Hybrid Search &amp; Record Episode</button>
  <button type="button" class="tab-btn" data-tab="cognitive" role="tab" aria-selected="false">Graph, Scenes, Foresight &amp; Trajectories</button>
</div>

<main>
  <!-- TAB 1: CONTEXT COMPILER -->
  <section id="tab-compiler" class="tab-panel active">
    <div class="card">
      <div class="card-head">
        <h2>Context Compiler (POST /v1/context/compile)</h2>
        <span class="muted">Deterministic submodular budget packing with proactive signals</span>
      </div>
      <label class="field-label" for="ccQuery">Query</label>
      <input id="ccQuery" placeholder="Ask a question or enter task context to compile under a strict token budget..."/>
      <div class="row-3">
        <div>
          <label class="field-label" for="ccBudgetRange">Token Budget (256..8192)</label>
          <div class="row-budget">
            <input id="ccBudgetRange" type="range" min="256" max="8192" step="64" value="2048"/>
            <input id="ccBudgetNum" type="number" min="256" max="8192" step="64" value="2048" aria-label="Token budget number"/>
          </div>
        </div>
        <div>
          <label class="field-label" for="ccFormat">Pack Format</label>
          <select id="ccFormat">
            <option value="markdown">markdown</option>
            <option value="xml">xml</option>
            <option value="json">json</option>
            <option value="compact">compact</option>
          </select>
        </div>
        <div>
          <label class="field-label" for="ccLayer">Layer Filter (optional)</label>
          <select id="ccLayer">
            <option value="">All Layers</option>
            <option value="agent_memory">agent_memory</option>
            <option value="knowledge_base">knowledge_base</option>
            <option value="episodic">episodic</option>
            <option value="semantic">semantic</option>
            <option value="procedural">procedural</option>
          </select>
        </div>
      </div>
      <label class="field-label" for="ccAsOf">Bi-Temporal as_of Timestamp (optional ISO-8601)</label>
      <input id="ccAsOf" placeholder="e.g. 2026-01-01T00:00:00Z"/>
      <div class="toggles">
        <label class="toggle-pill"><input type="checkbox" id="ccIncCore" checked/> include_core_blocks</label>
        <label class="toggle-pill"><input type="checkbox" id="ccIncForesight" checked/> include_foresight</label>
        <label class="toggle-pill"><input type="checkbox" id="ccIncScenes" checked/> include_scenes</label>
        <label class="toggle-pill"><input type="checkbox" id="ccIncTraj" checked/> include_trajectories</label>
        <label class="toggle-pill"><input type="checkbox" id="ccIncVault" checked/> include_vault</label>
      </div>
      <button type="button" id="ccRunBtn">Compile Context</button>
      <div id="ccStatus"></div>
      <div class="meter-wrap" id="ccMeterWrap">
        <div class="meter-head">
          <span id="ccMeterLabel">Token Budget: 0 / 2048 tokens (0.0%)</span>
          <span id="ccDiversityLabel" class="muted">Diversity: 0.000</span>
        </div>
        <div class="meter-track"><div class="meter-fill" id="ccMeterFill"></div></div>
      </div>
    </div>

    <div class="grid-compiler">
      <div>
        <div class="card">
          <div class="card-head">
            <h2>Selected Items</h2>
            <span class="badge" id="ccSelectedCount">0</span>
          </div>
          <div id="ccSelected" class="item-list">
            <div class="empty-state">Run Compile Context to inspect selected memory items.</div>
          </div>
        </div>
        <div class="card">
          <div class="card-head">
            <h2>why_dropped Diagnostics</h2>
            <span class="badge" id="ccDroppedCount">0</span>
          </div>
          <div id="ccDroppedSummary" class="chips"></div>
          <div id="ccDropped" class="item-list">
            <div class="empty-state">No dropped candidates yet.</div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-head">
          <h2>Compiled Context Preview</h2>
          <div style="display:flex;align-items:center;gap:8px">
            <span class="badge" id="ccPreviewFmt">markdown</span>
            <button type="button" class="secondary" id="ccCopyBtn">Copy</button>
          </div>
        </div>
        <pre id="ccPreview">(Compile context to preview packed output)</pre>
      </div>
    </div>
  </section>

  <!-- TAB 2: HYBRID SEARCH & RECORD EPISODE -->
  <section id="tab-search" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <h2>Hybrid Search (BM25 + Vector RRF)</h2>
          <span class="muted">POST /v1/search</span>
        </div>
        <label class="field-label" for="q">Search Query</label>
        <input id="q" placeholder="Search vault, code, episodes, facts..."/>
        <div class="row-2">
          <div>
            <label class="field-label" for="layer">Layer</label>
            <select id="layer">
              <option value="">All Layers</option>
              <option value="agent_memory">agent_memory</option>
              <option value="knowledge_base">knowledge_base</option>
              <option value="episodic">episodic</option>
              <option value="semantic">semantic</option>
              <option value="procedural">procedural</option>
            </select>
          </div>
          <div>
            <label class="field-label" for="corpus">Corpus Filter (optional)</label>
            <input id="corpus" placeholder="Defaults to global filter"/>
          </div>
        </div>
        <label class="field-label" for="searchAsOf">Bi-Temporal as_of (optional ISO-8601)</label>
        <input id="searchAsOf" placeholder="e.g. 2025-06-01T00:00:00Z"/>
        <button type="button" id="searchBtn">Search Memory</button>
        <div id="why"></div>
        <div id="chips" class="chips"></div>
        <div id="hits" class="item-list"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Record Episode (Pre-Write Redaction Guard)</h2>
          <span class="muted">POST /v1/memory/episodes</span>
        </div>
        <div class="row-2">
          <div>
            <label class="field-label" for="epLayer">Layer</label>
            <select id="epLayer">
              <option value="agent_memory">agent_memory</option>
              <option value="knowledge_base">knowledge_base</option>
              <option value="episodic">episodic</option>
              <option value="semantic">semantic</option>
              <option value="procedural">procedural</option>
            </select>
          </div>
          <div>
            <label class="field-label" for="epCorpus">Corpus</label>
            <input id="epCorpus" value="default" placeholder="default"/>
          </div>
        </div>
        <label class="field-label" for="epTitle">Episode Title</label>
        <input id="epTitle" placeholder="Episode title"/>
        <label class="field-label" for="epContent">Episode Content</label>
        <textarea id="epContent" rows="5" placeholder="Episode content (API keys, private keys, and tokens are auto-blocked with HTTP 422 REDACTION_BLOCKED)"></textarea>
        <button type="button" id="epSaveBtn">Save Episode</button>
        <div id="epMsg"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: GRAPH, SCENES, FORESIGHT & TRAJECTORIES -->
  <section id="tab-cognitive" class="tab-panel">
    <div class="card">
      <div class="card-head">
        <h2>Memory Graph (Layers -&gt; Episodes -&gt; Facts)</h2>
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px">
          <select id="graphLayer" style="width:160px;margin:0;padding:5px 8px;font-size:12px" aria-label="Graph layer filter">
            <option value="">All Layers</option>
            <option value="agent_memory">agent_memory</option>
            <option value="knowledge_base">knowledge_base</option>
            <option value="episodic">episodic</option>
            <option value="semantic">semantic</option>
            <option value="procedural">procedural</option>
          </select>
          <button type="button" class="secondary" id="refreshCogBtn">Refresh All</button>
        </div>
      </div>
      <svg id="graph" viewBox="0 0 880 440"></svg>
      <div id="graphStats" class="muted" style="margin-top:8px">Loading graph...</div>
      <div class="legend">
        <span><span class="legend-dot" style="background:#38bdf8"></span>Layer</span>
        <span><span class="legend-dot" style="background:#a78bfa"></span>Episode</span>
        <span><span class="legend-dot" style="background:#34d399"></span>Fact</span>
        <span><span class="legend-dot" style="background:#fbbf24"></span>Supersedes edge</span>
      </div>
    </div>

    <div class="grid-2">
      <!-- SCENES -->
      <div class="card">
        <div class="card-head">
          <h2>Memory Scenes</h2>
          <div style="display:flex;align-items:center;gap:8px">
            <span class="badge" id="scenesCount">0</span>
            <button type="button" class="secondary" id="rebuildScenesBtn">Rebuild Scenes</button>
          </div>
        </div>
        <div id="scenesMsg"></div>
        <div id="scenesList" class="item-list">
          <div class="empty-state">Loading scenes...</div>
        </div>
      </div>

      <!-- FORESIGHT -->
      <div class="card">
        <div class="card-head">
          <h2>Foresight States</h2>
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px">
            <span class="badge" id="fsCount">0</span>
            <select id="fsStatusFilter" style="width:110px;margin:0;padding:5px 8px;font-size:12px" aria-label="Foresight status filter">
              <option value="">All</option>
              <option value="open" selected>open</option>
              <option value="resolved">resolved</option>
              <option value="expired">expired</option>
            </select>
            <button type="button" class="warn-btn" id="expireFsBtn">Expire Overdue</button>
          </div>
        </div>
        <div class="form-box">
          <h3>Quick Add Foresight</h3>
          <div class="row-2">
            <input id="fsCorpus" value="default" placeholder="corpus (required for expire)"/>
            <input id="fsPriority" type="number" min="1" max="5" value="3" placeholder="priority 1..5"/>
          </div>
          <input id="fsTitle" placeholder="Foresight title (e.g. Renew TLS cert)"/>
          <textarea id="fsDesc" rows="2" placeholder="Description or action plan"></textarea>
          <div class="row-2">
            <input id="fsEntities" placeholder="Trigger entities (comma-separated)"/>
            <input id="fsDueAt" placeholder="due_at ISO-8601 (optional)"/>
          </div>
          <button type="button" id="fsAddBtn">Add Foresight</button>
          <div id="fsMsg"></div>
        </div>
        <div id="fsList" class="item-list">
          <div class="empty-state">Loading foresight states...</div>
        </div>
      </div>
    </div>

    <!-- PROCEDURAL TRAJECTORIES -->
    <div class="card">
      <div class="card-head">
        <h2>Procedural Trajectories (Bayesian Confidence)</h2>
        <span class="badge" id="trCount">0</span>
      </div>
      <div class="grid-2">
        <div class="form-box" style="margin-bottom:0">
          <h3>Record Trajectory</h3>
          <div class="row-2">
            <input id="trCorpus" value="default" placeholder="corpus"/>
            <select id="trOutcome">
              <option value="success">success</option>
              <option value="failure">failure</option>
            </select>
          </div>
          <input id="trPattern" placeholder="Task pattern (e.g. deploy_beacon_tls)"/>
          <input id="trEntities" placeholder="Trigger entities (comma-separated)"/>
          <textarea id="trSteps" rows="3" placeholder="Steps (one step per line)"></textarea>
          <input id="trLesson" placeholder="Distilled lesson learned"/>
          <button type="button" id="trAddBtn">Record Trajectory</button>
          <div id="trMsg"></div>
        </div>
        <div id="trList" class="item-list">
          <div class="empty-state">Loading trajectories...</div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
function esc(s) {
  if (s == null) return "";
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

function setBanner(container, cls, text) {
  clear(container);
  if (!text) return;
  container.appendChild(el("div", "banner " + cls, text));
}

function splitCsv(val) {
  return String(val || "").split(",").map(s => s.trim()).filter(Boolean);
}

function splitLines(val) {
  return String(val || "").split("\n").map(s => s.trim()).filter(Boolean);
}

function globalCorpus() {
  return document.getElementById("globalCorpus").value.trim();
}

async function apiGet(path, params) {
  const qs = new URLSearchParams();
  if (params) {
    Object.keys(params).forEach(k => {
      const v = params[k];
      if (v !== undefined && v !== null && String(v).trim() !== "") {
        qs.set(k, String(v).trim());
      }
    });
  }
  const url = qs.toString() ? (path + "?" + qs.toString()) : path;
  const r = await fetch(url);
  let data = {};
  try { data = await r.json(); } catch (_) {}
  return { ok: r.ok, status: r.status, data };
}

async function apiPost(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {})
  });
  let data = {};
  try { data = await r.json(); } catch (_) {}
  return { ok: r.ok, status: r.status, data };
}

function formatError(res) {
  const d = res.data || {};
  if (res.status === 422 && (d.code === "REDACTION_BLOCKED" || d.error === "REDACTION_BLOCKED")) {
    return "HTTP 422 REDACTION_BLOCKED" + (d.rule ? " (rule: " + d.rule + ")" : "");
  }
  return "HTTP " + res.status + ": " + (d.code || d.error || "Request failed");
}

// Health check pill
async function checkHealth() {
  const pill = document.getElementById("healthPill");
  const txt = document.getElementById("healthText");
  try {
    const res = await apiGet("/health");
    if (res.ok && res.data && res.data.status === "ok") {
      pill.className = "health-pill ok";
      txt.textContent = "Healthy";
    } else {
      pill.className = "health-pill err";
      txt.textContent = "Degraded (" + res.status + ")";
    }
  } catch (_) {
    pill.className = "health-pill err";
    txt.textContent = "Offline";
  }
}

// Tab switching
function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach(btn => {
    const active = btn.getAttribute("data-tab") === name;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach(panel => {
    panel.classList.toggle("active", panel.id === "tab-" + name);
  });
  if (name === "cognitive") {
    refreshCognitive();
  }
}

// TAB 1: CONTEXT COMPILER
let lastCompiledText = "";

function syncBudget(val) {
  const n = Math.max(256, Math.min(8192, parseInt(val, 10) || 2048));
  document.getElementById("ccBudgetRange").value = String(n);
  document.getElementById("ccBudgetNum").value = String(n);
  return n;
}

async function compileContext() {
  const query = document.getElementById("ccQuery").value.trim();
  const statusEl = document.getElementById("ccStatus");
  if (!query) {
    setBanner(statusEl, "warn", "Enter a query to compile context.");
    return;
  }
  const budget = syncBudget(document.getElementById("ccBudgetNum").value);
  const packFormat = document.getElementById("ccFormat").value;
  const layer = document.getElementById("ccLayer").value;
  const asOf = document.getElementById("ccAsOf").value.trim();
  const corpus = globalCorpus();

  const payload = {
    query: query,
    token_budget: budget,
    pack_format: packFormat,
    include_core_blocks: document.getElementById("ccIncCore").checked,
    include_foresight: document.getElementById("ccIncForesight").checked,
    include_scenes: document.getElementById("ccIncScenes").checked,
    include_trajectories: document.getElementById("ccIncTraj").checked,
    include_vault: document.getElementById("ccIncVault").checked
  };
  if (asOf) payload.as_of = asOf;
  if (layer) payload.layer = layer;
  if (corpus) payload.corpus = corpus;

  setBanner(statusEl, "ok", "Compiling context...");
  const res = await apiPost("/v1/context/compile", payload);
  if (!res.ok) {
    setBanner(statusEl, "err", formatError(res));
    return;
  }
  const d = res.data || {};
  const selected = Array.isArray(d.selected) ? d.selected : [];
  const dropped = Array.isArray(d.dropped) ? d.dropped : [];
  const used = Number(d.tokens_used || 0);
  const totalBudget = Number(d.token_budget || budget || 1);
  const utilPct = Math.max(0, Math.min(100, (Number(d.budget_utilization || 0) * 100)));
  const divScore = Number(d.diversity_score || 0);

  if (d.why_empty) {
    setBanner(statusEl, "warn", "why_empty: " + d.why_empty + " | selected: " + selected.length + " | dropped: " + dropped.length);
  } else {
    setBanner(statusEl, "ok", "Compiled " + selected.length + " selected item(s), " + dropped.length + " dropped | format: " + (d.pack_format || packFormat));
  }

  document.getElementById("ccMeterLabel").textContent =
    "Token Budget: " + used + " / " + totalBudget + " tokens (" + utilPct.toFixed(1) + "%)";
  document.getElementById("ccDiversityLabel").textContent =
    "Diversity: " + divScore.toFixed(3);
  const fill = document.getElementById("ccMeterFill");
  fill.style.width = utilPct.toFixed(1) + "%";
  fill.className = "meter-fill" + (utilPct > 92 ? " err" : (utilPct > 75 ? " warn" : ""));

  document.getElementById("ccSelectedCount").textContent = String(selected.length);
  const selBox = document.getElementById("ccSelected");
  clear(selBox);
  if (!selected.length) {
    selBox.appendChild(el("div", "empty-state", "No items selected for this query and budget."));
  } else {
    selected.forEach(item => {
      const card = el("div", "item-card");
      const meta = el("div", "item-meta");
      const kind = String(item.kind || "item");
      meta.appendChild(el("span", "badge kind-" + kind.replace(/[^a-z0-9_]/gi, ""), kind));
      if (item.citation) meta.appendChild(el("span", "chip", item.citation));
      meta.appendChild(el("span", "badge", "score " + Number(item.score || 0).toFixed(3)));
      meta.appendChild(el("span", "badge", Number(item.tokens || 0) + " tok"));
      card.appendChild(meta);
      const snippet = String(item.text || "").slice(0, 320);
      card.appendChild(el("div", "item-text", snippet));
      selBox.appendChild(card);
    });
  }

  document.getElementById("ccDroppedCount").textContent = String(dropped.length);
  const dropSummary = document.getElementById("ccDroppedSummary");
  clear(dropSummary);
  const counts = {};
  dropped.forEach(item => {
    const reason = String(item.why_dropped || "unknown");
    counts[reason] = (counts[reason] || 0) + 1;
  });
  Object.keys(counts).sort().forEach(reason => {
    const safeReason = reason.replace(/[^a-z0-9_]/gi, "");
    dropSummary.appendChild(el("span", "badge reason-" + safeReason, reason + ": " + counts[reason]));
  });

  const dropBox = document.getElementById("ccDropped");
  clear(dropBox);
  if (!dropped.length) {
    dropBox.appendChild(el("div", "empty-state", "Zero candidates dropped."));
  } else {
    dropped.forEach(item => {
      const card = el("div", "item-card");
      const meta = el("div", "item-meta");
      const reason = String(item.why_dropped || "unknown");
      const kind = String(item.kind || "item");
      meta.appendChild(el("span", "badge reason-" + reason.replace(/[^a-z0-9_]/gi, ""), reason));
      meta.appendChild(el("span", "badge kind-" + kind.replace(/[^a-z0-9_]/gi, ""), kind));
      if (item.citation) meta.appendChild(el("span", "chip", item.citation));
      meta.appendChild(el("span", "badge", "score " + Number(item.score || 0).toFixed(3)));
      meta.appendChild(el("span", "badge", Number(item.tokens || 0) + " tok"));
      card.appendChild(meta);
      dropBox.appendChild(card);
    });
  }

  lastCompiledText = String(d.compiled_text || "");
  document.getElementById("ccPreviewFmt").textContent = String(d.pack_format || packFormat);
  const preview = document.getElementById("ccPreview");
  preview.textContent = lastCompiledText || "(empty compiled output)";
}

async function copyCompiled() {
  const btn = document.getElementById("ccCopyBtn");
  const text = lastCompiledText || "";
  if (!text) return;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy"; }, 1400);
  } catch (_) {
    btn.textContent = "Copy failed";
    setTimeout(() => { btn.textContent = "Copy"; }, 1400);
  }
}

// TAB 2: HYBRID SEARCH & RECORD EPISODE
async function runSearch() {
  const body = { query: document.getElementById("q").value };
  const l = document.getElementById("layer").value;
  const c = document.getElementById("corpus").value.trim() || globalCorpus();
  const asOf = document.getElementById("searchAsOf").value.trim();
  if (l) body.layer = l;
  if (c) body.corpus = c;
  if (asOf) body.as_of = asOf;

  const res = await apiPost("/v1/search", body);
  const why = document.getElementById("why");
  const chips = document.getElementById("chips");
  const hits = document.getElementById("hits");
  clear(chips);
  clear(hits);

  if (!res.ok) {
    setBanner(why, "err", formatError(res));
    return;
  }
  const d = res.data || {};
  const results = Array.isArray(d.results) ? d.results : [];
  const memRecords = Array.isArray(d.memory_records) ? d.memory_records : [];

  if (d.why_empty) {
    setBanner(why, "warn", "why_empty: " + d.why_empty + " (mode: " + (d.mode || "n/a") + ")");
  } else {
    let info = "mode: " + (d.mode || "hybrid") + " | vault hits: " + results.length + " | memory hits: " + memRecords.length;
    if (d.inferred_as_of) info += " | as_of: " + d.inferred_as_of;
    setBanner(why, "ok", info);
  }

  (Array.isArray(d.cite_chips) ? d.cite_chips : []).forEach(x => {
    if (x && x.citation) chips.appendChild(el("span", "chip", x.citation));
  });

  const all = memRecords.concat(results);
  if (!all.length) {
    hits.appendChild(el("div", "empty-state", "No matching results."));
    return;
  }
  all.slice(0, 20).forEach(h => {
    const card = el("div", "item-card");
    const meta = el("div", "item-meta");
    if (h.record_type) meta.appendChild(el("span", "badge kind-" + String(h.record_type).replace(/[^a-z0-9_]/gi, ""), h.record_type));
    meta.appendChild(el("span", "chip", h.citation || h.path || "record"));
    if (h.score !== undefined && h.score !== null) {
      meta.appendChild(el("span", "badge", "score " + Number(h.score).toFixed(4)));
    }
    if (h.layer || h.corpus) {
      meta.appendChild(el("span", "muted", (h.layer || "") + (h.corpus ? "/" + h.corpus : "")));
    }
    card.appendChild(meta);
    const bodyText = String(h.excerpt || h.statement || h.content || "").slice(0, 260);
    card.appendChild(el("div", "item-text", bodyText));
    hits.appendChild(card);
  });
}

async function addEpisode() {
  const body = {
    layer: document.getElementById("epLayer").value,
    corpus: document.getElementById("epCorpus").value.trim() || globalCorpus() || "default",
    title: document.getElementById("epTitle").value,
    content: document.getElementById("epContent").value
  };
  const res = await apiPost("/v1/memory/episodes", body);
  const box = document.getElementById("epMsg");
  if (!res.ok) {
    setBanner(box, "err", formatError(res));
  } else {
    const d = res.data || {};
    setBanner(box, "ok", "Saved episode:" + d.id + " in " + d.layer + "/" + d.corpus);
    loadGraph();
  }
}

// TAB 3: GRAPH, SCENES, FORESIGHT & TRAJECTORIES
async function loadGraph() {
  const layer = document.getElementById("graphLayer").value;
  const corpus = globalCorpus();
  const res = await apiGet("/v1/memory/graph", { layer: layer, corpus: corpus });
  const stats = document.getElementById("graphStats");
  const svg = document.getElementById("graph");
  clear(svg);
  if (!res.ok) {
    stats.textContent = "Failed to load memory graph (" + res.status + ")";
    return;
  }
  const g = res.data || { nodes: [], edges: [] };
  const nodes = Array.isArray(g.nodes) ? g.nodes : [];
  const edges = Array.isArray(g.edges) ? g.edges : [];
  const layers = nodes.filter(n => n.kind === "layer");
  const eps = nodes.filter(n => n.kind === "episode");
  const facts = nodes.filter(n => n.kind === "fact");
  const entities = nodes.filter(n => n.kind === "entity");

  const pos = {};
  const place = (list, x, color, r) => {
    const step = 400 / Math.max(list.length, 1);
    list.forEach((n, i) => {
      pos[n.id] = { x: x, y: 24 + step * i + step / 2, color: color, r: r };
    });
  };
  place(layers, 90, "#38bdf8", 12);
  place(eps.slice(0, 24), 340, "#a78bfa", 8);
  place(facts.slice(0, 32), 610, "#34d399", 6);

  const ns = "http://www.w3.org/2000/svg";
  edges.forEach(e => {
    const a = pos[e.source];
    const b = pos[e.target];
    if (!a || !b) return;
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", String(a.x));
    line.setAttribute("y1", String(a.y));
    line.setAttribute("x2", String(b.x));
    line.setAttribute("y2", String(b.y));
    line.setAttribute("stroke", e.kind === "supersedes" ? "#fbbf24" : "#2b3d5c");
    line.setAttribute("stroke-width", e.kind === "supersedes" ? "1.6" : "1.1");
    if (e.kind === "supersedes") line.setAttribute("stroke-dasharray", "4 3");
    svg.appendChild(line);
  });

  nodes.forEach(n => {
    const p = pos[n.id];
    if (!p) return;
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", String(p.x));
    c.setAttribute("cy", String(p.y));
    c.setAttribute("r", String(p.r));
    c.setAttribute("fill", p.color);
    svg.appendChild(c);
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", String(p.x + p.r + 7));
    t.setAttribute("y", String(p.y + 4));
    t.setAttribute("fill", "#d8e3f5");
    t.setAttribute("font-size", "11");
    t.textContent = String(n.label || n.id || "").slice(0, 30);
    svg.appendChild(t);
  });

  stats.textContent =
    "Layers: " + layers.length +
    " | Episodes: " + eps.length +
    " | Facts: " + facts.length +
    " | Entities: " + entities.length;
}

async function loadScenes() {
  const res = await apiGet("/v1/memory/scenes", { corpus: globalCorpus(), limit: 50 });
  const list = document.getElementById("scenesList");
  clear(list);
  if (!res.ok) {
    list.appendChild(el("div", "banner err", formatError(res)));
    return;
  }
  const scenes = Array.isArray(res.data && res.data.scenes) ? res.data.scenes : [];
  document.getElementById("scenesCount").textContent = String(scenes.length);
  if (!scenes.length) {
    list.appendChild(el("div", "empty-state", "No scenes built yet. Click Rebuild Scenes to cluster memory episodes and facts."));
    return;
  }
  scenes.forEach(sc => {
    const card = el("div", "item-card");
    const meta = el("div", "item-meta");
    meta.appendChild(el("span", "badge kind-scene", "scene:" + sc.id));
    meta.appendChild(el("span", "badge", sc.corpus || "default"));
    meta.appendChild(el("span", "badge", (sc.member_count || 0) + " members"));
    card.appendChild(meta);
    card.appendChild(el("div", "item-text", sc.title || "(untitled scene)"));
    if (sc.summary) card.appendChild(el("div", "item-sub", sc.summary));
    if (sc.start_at || sc.end_at) {
      card.appendChild(el("div", "item-sub", "Window: " + (sc.start_at || "?") + " -> " + (sc.end_at || "?")));
    }
    const ents = Array.isArray(sc.centroid_entities) ? sc.centroid_entities : [];
    if (ents.length) {
      const chips = el("div", "chips");
      ents.forEach(e => chips.appendChild(el("span", "chip", e)));
      card.appendChild(chips);
    }
    list.appendChild(card);
  });
}

async function rebuildScenes() {
  const msg = document.getElementById("scenesMsg");
  const payload = {};
  const c = globalCorpus();
  if (c) payload.corpus = c;
  setBanner(msg, "ok", "Rebuilding scenes...");
  const res = await apiPost("/v1/memory/scenes/rebuild", payload);
  if (!res.ok) {
    setBanner(msg, "err", formatError(res));
    return;
  }
  const d = res.data || {};
  setBanner(msg, "ok", "Rebuilt " + (d.scenes_rebuilt || 0) + " scene(s) across " + (d.corpora_processed || 0) + " corpora (" + (d.total_members || 0) + " members)");
  loadScenes();
}

async function loadForesight() {
  const status = document.getElementById("fsStatusFilter").value;
  const res = await apiGet("/v1/memory/foresight", {
    corpus: globalCorpus(),
    status: status,
    limit: 50
  });
  const list = document.getElementById("fsList");
  clear(list);
  if (!res.ok) {
    list.appendChild(el("div", "banner err", formatError(res)));
    return;
  }
  const items = Array.isArray(res.data && res.data.foresight) ? res.data.foresight : [];
  document.getElementById("fsCount").textContent = String(items.length);
  if (!items.length) {
    list.appendChild(el("div", "empty-state", "No foresight states match the current filter."));
    return;
  }
  items.forEach(item => {
    const card = el("div", "item-card");
    const meta = el("div", "item-meta");
    const st = String(item.status || "open");
    meta.appendChild(el("span", "badge status-" + st.replace(/[^a-z0-9_]/gi, ""), st));
    meta.appendChild(el("span", "badge", "P" + (item.priority || 3)));
    meta.appendChild(el("span", "badge", item.corpus || "default"));
    meta.appendChild(el("span", "chip", "foresight:" + item.id));
    if (st === "open") {
      const btn = el("button", "ok-btn", "Resolve");
      btn.type = "button";
      btn.addEventListener("click", () => resolveForesight(item.id));
      meta.appendChild(btn);
    }
    card.appendChild(meta);
    card.appendChild(el("div", "item-text", item.title || "(untitled)"));
    if (item.description) card.appendChild(el("div", "item-sub", item.description));
    if (item.due_at) card.appendChild(el("div", "item-sub", "due_at: " + item.due_at));
    const ents = Array.isArray(item.trigger_entities) ? item.trigger_entities : [];
    if (ents.length) {
      const chips = el("div", "chips");
      ents.forEach(e => chips.appendChild(el("span", "chip", e)));
      card.appendChild(chips);
    }
    list.appendChild(card);
  });
}

async function addForesight() {
  const msg = document.getElementById("fsMsg");
  const corpus = document.getElementById("fsCorpus").value.trim() || globalCorpus() || "default";
  const title = document.getElementById("fsTitle").value.trim();
  if (!title) {
    setBanner(msg, "warn", "Title is required.");
    return;
  }
  const payload = {
    corpus: corpus,
    title: title,
    description: document.getElementById("fsDesc").value.trim(),
    trigger_entities: splitCsv(document.getElementById("fsEntities").value),
    priority: Math.max(1, Math.min(5, parseInt(document.getElementById("fsPriority").value, 10) || 3))
  };
  const dueAt = document.getElementById("fsDueAt").value.trim();
  if (dueAt) payload.due_at = dueAt;

  const res = await apiPost("/v1/memory/foresight", payload);
  if (!res.ok) {
    setBanner(msg, "err", formatError(res));
    return;
  }
  const d = res.data || {};
  setBanner(msg, "ok", "Created foresight:" + d.id + " in " + d.corpus);
  document.getElementById("fsTitle").value = "";
  document.getElementById("fsDesc").value = "";
  document.getElementById("fsEntities").value = "";
  document.getElementById("fsDueAt").value = "";
  loadForesight();
}

async function resolveForesight(id) {
  const msg = document.getElementById("fsMsg");
  const url = "/v1/memory/foresight/" + encodeURIComponent(String(id)) + "/resolve";
  const res = await apiPost(url, {});
  if (!res.ok) {
    setBanner(msg, "err", formatError(res));
    return;
  }
  setBanner(msg, "ok", "Resolved foresight:" + id);
  loadForesight();
}

async function expireForesight() {
  const msg = document.getElementById("fsMsg");
  const corpus = globalCorpus() || document.getElementById("fsCorpus").value.trim() || "default";
  const res = await apiPost("/v1/memory/foresight/expire", { corpus: corpus });
  if (!res.ok) {
    setBanner(msg, "err", formatError(res));
    return;
  }
  const d = res.data || {};
  setBanner(msg, "ok", "Expired " + (d.expired_count || 0) + " overdue foresight state(s) in corpus '" + (d.corpus || corpus) + "'");
  loadForesight();
}

async function loadTrajectories() {
  const res = await apiGet("/v1/memory/trajectories", { corpus: globalCorpus(), limit: 50 });
  const list = document.getElementById("trList");
  clear(list);
  if (!res.ok) {
    list.appendChild(el("div", "banner err", formatError(res)));
    return;
  }
  const items = Array.isArray(res.data && res.data.trajectories) ? res.data.trajectories : [];
  document.getElementById("trCount").textContent = String(items.length);
  if (!items.length) {
    list.appendChild(el("div", "empty-state", "No procedural trajectories recorded yet."));
    return;
  }
  items.forEach(tr => {
    const card = el("div", "item-card");
    const meta = el("div", "item-meta");
    const outcome = String(tr.outcome || "success");
    const confPct = (Number(tr.confidence || 0) * 100).toFixed(1) + "%";
    meta.appendChild(el("span", "badge kind-trajectory", "trajectory:" + tr.id));
    meta.appendChild(el("span", "badge outcome-" + outcome.replace(/[^a-z0-9_]/gi, ""), outcome));
    meta.appendChild(el("span", "badge", "conf " + confPct));
    meta.appendChild(el("span", "badge", "+" + (tr.success_count || 0) + " / -" + (tr.failure_count || 0)));
    meta.appendChild(el("span", "badge", tr.corpus || "default"));
    card.appendChild(meta);
    card.appendChild(el("div", "item-text", tr.task_pattern || "(unnamed pattern)"));
    if (tr.lesson) card.appendChild(el("div", "item-sub", "Lesson: " + tr.lesson));
    const steps = Array.isArray(tr.steps) ? tr.steps : [];
    if (steps.length) {
      const ol = el("ol", "step-list");
      steps.forEach(st => ol.appendChild(el("li", "", st)));
      card.appendChild(ol);
    }
    const ents = Array.isArray(tr.trigger_entities) ? tr.trigger_entities : [];
    if (ents.length) {
      const chips = el("div", "chips");
      ents.forEach(e => chips.appendChild(el("span", "chip", e)));
      card.appendChild(chips);
    }
    list.appendChild(card);
  });
}

async function recordTrajectory() {
  const msg = document.getElementById("trMsg");
  const corpus = document.getElementById("trCorpus").value.trim() || globalCorpus() || "default";
  const pattern = document.getElementById("trPattern").value.trim();
  if (!pattern) {
    setBanner(msg, "warn", "Task pattern is required.");
    return;
  }
  const payload = {
    corpus: corpus,
    task_pattern: pattern,
    outcome: document.getElementById("trOutcome").value,
    trigger_entities: splitCsv(document.getElementById("trEntities").value),
    steps: splitLines(document.getElementById("trSteps").value),
    lesson: document.getElementById("trLesson").value.trim()
  };
  const res = await apiPost("/v1/memory/trajectories", payload);
  if (!res.ok) {
    setBanner(msg, "err", formatError(res));
    return;
  }
  const d = res.data || {};
  const confPct = (Number(d.confidence || 0) * 100).toFixed(1) + "%";
  setBanner(msg, "ok", "Recorded trajectory:" + d.id + " (confidence " + confPct + ", +" + (d.success_count || 0) + "/-" + (d.failure_count || 0) + ")");
  document.getElementById("trPattern").value = "";
  document.getElementById("trEntities").value = "";
  document.getElementById("trSteps").value = "";
  document.getElementById("trLesson").value = "";
  loadTrajectories();
}

function refreshCognitive() {
  loadGraph();
  loadScenes();
  loadForesight();
  loadTrajectories();
}

// Wire controls
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
});
document.getElementById("healthPill").addEventListener("click", checkHealth);
document.getElementById("applyCorpusBtn").addEventListener("click", refreshCognitive);
document.getElementById("globalCorpus").addEventListener("keydown", e => {
  if (e.key === "Enter") refreshCognitive();
});

document.getElementById("ccBudgetRange").addEventListener("input", e => syncBudget(e.target.value));
document.getElementById("ccBudgetNum").addEventListener("change", e => syncBudget(e.target.value));
document.getElementById("ccRunBtn").addEventListener("click", compileContext);
document.getElementById("ccQuery").addEventListener("keydown", e => {
  if (e.key === "Enter") compileContext();
});
document.getElementById("ccCopyBtn").addEventListener("click", copyCompiled);

document.getElementById("searchBtn").addEventListener("click", runSearch);
document.getElementById("q").addEventListener("keydown", e => {
  if (e.key === "Enter") runSearch();
});
document.getElementById("epSaveBtn").addEventListener("click", addEpisode);

document.getElementById("refreshCogBtn").addEventListener("click", refreshCognitive);
document.getElementById("graphLayer").addEventListener("change", loadGraph);
document.getElementById("rebuildScenesBtn").addEventListener("click", rebuildScenes);
document.getElementById("fsStatusFilter").addEventListener("change", loadForesight);
document.getElementById("fsAddBtn").addEventListener("click", addForesight);
document.getElementById("expireFsBtn").addEventListener("click", expireForesight);
document.getElementById("trAddBtn").addEventListener("click", recordTrajectory);

checkHealth();
refreshCognitive();
</script>
</body>
</html>"##;

pub const FOLIO_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Thaladex Memory Folio Audit Ledger</title>
<style>
  :root {
    --bg: #080d16;
    --bg-elev: #0e1523;
    --card: #121b2d;
    --border: #22314d;
    --border-hi: #30476e;
    --text: #e6eefb;
    --muted: #8ea3c4;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 20px;
    border-bottom: 1px solid var(--border);
    background: rgba(11, 17, 29, 0.96);
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-mark {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; }
  nav { display: flex; align-items: center; gap: 6px; }
  nav a {
    color: var(--muted);
    text-decoration: none;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
  }
  nav a:hover, nav a.active {
    color: var(--accent);
    background: rgba(56, 189, 248, 0.1);
  }
  main { max-width: 1280px; margin: 18px auto 32px; padding: 0 20px; }
  .verify-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 16px;
    border-radius: 10px;
    margin-bottom: 16px;
    border: 1px solid var(--border);
    background: var(--card);
  }
  .verify-banner.ok {
    border-color: rgba(52, 211, 153, 0.55);
    background: rgba(52, 211, 153, 0.1);
  }
  .verify-banner.err {
    border-color: rgba(248, 113, 113, 0.65);
    background: rgba(248, 113, 113, 0.14);
  }
  .verify-title {
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.3px;
  }
  .verify-banner.ok .verify-title { color: var(--ok); }
  .verify-banner.err .verify-title { color: var(--err); }
  .verify-sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .toolbar-left { display: flex; align-items: center; gap: 10px; }
  .toolbar-right { display: flex; align-items: center; gap: 8px; }
  select, button {
    background: var(--bg-elev);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    font-family: inherit;
  }
  button {
    background: #18253d;
    color: var(--accent);
    border-color: var(--border-hi);
    font-weight: 700;
    cursor: pointer;
  }
  button:hover { background: #1e2f4d; }
  .table-wrap {
    overflow-x: auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th, td {
    padding: 10px 12px;
    border-bottom: 1px solid #1d2940;
    text-align: left;
    vertical-align: top;
  }
  th {
    color: var(--muted);
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.6px;
    background: #0f1727;
  }
  td.mono { font-family: var(--mono); font-size: 11.5px; color: var(--muted); white-space: nowrap; }
  td.summary-cell { word-break: break-word; max-width: 440px; }
  .tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-family: var(--mono);
    background: #1b2840;
    color: var(--accent);
    white-space: nowrap;
  }
  .tag.blocked { background: rgba(248, 113, 113, 0.16); color: var(--err); }
  .tag.write { background: rgba(52, 211, 153, 0.14); color: var(--ok); }
  .muted { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-mark" aria-hidden="true"></span>
    <h1>Folio Audit Ledger</h1>
  </div>
  <nav>
    <a href="/viewer">Observatory</a>
    <a href="/folio" class="active">Folio Ledger</a>
    <a href="/health">Health</a>
  </nav>
</header>
<main>
  <section id="verifyBanner" class="verify-banner" aria-live="polite">
    <div>
      <div id="verifyTitle" class="verify-title">Verifying SHA-256 hash chain...</div>
      <div id="verifySub" class="verify-sub">GET /v1/ledger/verify</div>
    </div>
    <button type="button" id="reverifyBtn">Re-Verify Chain</button>
  </section>

  <div class="toolbar">
    <div class="toolbar-left">
      <span id="entryCount" class="muted">Loading audit entries...</span>
    </div>
    <div class="toolbar-right">
      <select id="limitSelect" aria-label="Row limit">
        <option value="50">50 rows</option>
        <option value="100" selected>100 rows</option>
        <option value="250">250 rows</option>
      </select>
      <button type="button" id="refreshBtn">Refresh Ledger</button>
    </div>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>ID</th>
          <th>Timestamp</th>
          <th>Action</th>
          <th>Corpus</th>
          <th>Entity</th>
          <th>Summary</th>
          <th>Entry Hash</th>
        </tr>
      </thead>
      <tbody id="rows">
        <tr><td colspan="7" class="muted">Loading...</td></tr>
      </tbody>
    </table>
  </div>
</main>
<script>
function esc(s) {
  if (s == null) return "";
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

async function verifyChain() {
  const banner = document.getElementById("verifyBanner");
  const title = document.getElementById("verifyTitle");
  const sub = document.getElementById("verifySub");
  banner.className = "verify-banner";
  title.textContent = "Verifying SHA-256 hash chain...";
  sub.textContent = "Checking GET /v1/ledger/verify";
  try {
    const r = await fetch("/v1/ledger/verify");
    if (!r.ok) {
      banner.className = "verify-banner err";
      title.textContent = "TAMPER CHECK ERROR | HTTP " + r.status;
      sub.textContent = "Unable to verify ledger chain.";
      return;
    }
    const d = await r.json();
    if (d.ok) {
      banner.className = "verify-banner ok";
      const headShort = d.head_hash ? String(d.head_hash).slice(0, 16) : "GENESIS";
      title.textContent =
        "CHAIN VERIFIED | " +
        Number(d.chained_entries || 0) +
        " chained entries | head: " +
        headShort;
      let detail = "Total entries: " + Number(d.total_entries || 0);
      if (Number(d.legacy_unchained_entries || 0) > 0) {
        detail += " | legacy unchained: " + Number(d.legacy_unchained_entries);
      }
      sub.textContent = detail;
    } else {
      banner.className = "verify-banner err";
      const seqLabel = d.first_broken_seq != null ? ("#" + d.first_broken_seq) : "unknown";
      title.textContent =
        "TAMPER DETECTED | first broken seq: " +
        seqLabel +
        " | " +
        String(d.reason || "chain mismatch");
      sub.textContent =
        "Total entries: " + Number(d.total_entries || 0) +
        " | chained verified before break: " + Number(d.chained_entries || 0);
    }
  } catch (_) {
    banner.className = "verify-banner err";
    title.textContent = "TAMPER CHECK ERROR | Network failure";
    sub.textContent = "Could not reach /v1/ledger/verify.";
  }
}

async function loadFolio() {
  const limit = document.getElementById("limitSelect").value || "100";
  const tb = document.getElementById("rows");
  const countEl = document.getElementById("entryCount");
  clear(tb);
  try {
    const qs = new URLSearchParams({ limit: String(limit) });
    const r = await fetch("/v1/folio?" + qs.toString());
    if (!r.ok) {
      const tr = el("tr");
      const td = el("td", "muted", "Failed to load /v1/folio (HTTP " + r.status + ")");
      td.colSpan = 7;
      tr.appendChild(td);
      tb.appendChild(tr);
      return;
    }
    const d = await r.json();
    const entries = Array.isArray(d.entries) ? d.entries : [];
    countEl.textContent = entries.length + " audit entries shown";
    if (!entries.length) {
      const tr = el("tr");
      const td = el("td", "muted", "No audit entries yet.");
      td.colSpan = 7;
      tr.appendChild(td);
      tb.appendChild(tr);
      return;
    }
    entries.forEach(e => {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", e.id));
      tr.appendChild(el("td", "mono", e.ts));

      const tdAction = el("td");
      const action = String(e.action || "");
      let tagCls = "tag";
      if (action === "redaction_blocked") tagCls += " blocked";
      else if (action.indexOf("write") >= 0 || action.indexOf("add") >= 0 || action.indexOf("record") >= 0) tagCls += " write";
      tdAction.appendChild(el("span", tagCls, action));
      tr.appendChild(tdAction);

      const scope = (e.layer ? String(e.layer) + "/" : "") + String(e.corpus || "");
      tr.appendChild(el("td", "mono", scope));
      tr.appendChild(el("td", "mono", e.entity_id || ""));
      tr.appendChild(el("td", "summary-cell", e.summary || ""));
      const hashShort = e.entry_hash ? String(e.entry_hash).slice(0, 12) : "legacy";
      tr.appendChild(el("td", "mono", hashShort));
      tb.appendChild(tr);
    });
  } catch (_) {
    const tr = el("tr");
    const td = el("td", "muted", "Network error loading /v1/folio.");
    td.colSpan = 7;
    tr.appendChild(td);
    tb.appendChild(tr);
  }
}

document.getElementById("reverifyBtn").addEventListener("click", verifyChain);
document.getElementById("refreshBtn").addEventListener("click", () => {
  verifyChain();
  loadFolio();
});
document.getElementById("limitSelect").addEventListener("change", loadFolio);

verifyChain();
loadFolio();
</script>
</body>
</html>"##;
