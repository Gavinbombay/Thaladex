pub const VIEWER_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Thaladex Memory Observatory</title>
<style>
  :root { --bg:#0b0f17; --card:#121826; --border:#23304a; --text:#e5ecf8; --muted:#8fa2c2; --accent:#38bdf8; --violet:#a78bfa; --ok:#34d399; --warn:#fbbf24; --err:#f87171; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  header { display:flex; align-items:center; justify-content:space-between; padding:14px 20px; border-bottom:1px solid var(--border); background:#0e1420; }
  header h1 { margin:0; font-size:17px; letter-spacing:0.3px; }
  nav a { color:var(--accent); text-decoration:none; margin-left:16px; font-size:14px; }
  main { display:grid; grid-template-columns:360px 1fr; gap:16px; padding:16px; max-width:1440px; margin:0 auto; }
  @media (max-width:900px) { main { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:14px; }
  h2 { margin:0 0 10px; font-size:14px; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
  input, select, textarea, button { width:100%; background:#0c111d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-size:13px; margin-bottom:8px; }
  button { background:var(--accent); color:#06101a; font-weight:600; cursor:pointer; border:none; }
  button:hover { opacity:0.9; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0; }
  .chip { background:#182338; border:1px solid #2b3f66; border-radius:999px; padding:3px 9px; font-size:11px; color:var(--accent); }
  .banner { padding:8px 10px; border-radius:6px; font-size:12px; margin-top:6px; }
  .banner.warn { background:rgba(251,191,36,0.12); border:1px solid var(--warn); color:var(--warn); }
  .banner.err { background:rgba(248,113,113,0.12); border:1px solid var(--err); color:var(--err); }
  .banner.ok { background:rgba(52,211,153,0.12); border:1px solid var(--ok); color:var(--ok); }
  .hit { border-top:1px solid var(--border); padding:8px 0; font-size:13px; }
  .hit small { color:var(--muted); display:block; }
  svg { width:100%; height:480px; background:#090d14; border:1px solid var(--border); border-radius:8px; }
</style>
</head>
<body>
<header>
  <h1>Thaladex Memory Observatory</h1>
  <nav><a href="/viewer">Observatory</a><a href="/folio">Folio Ledger</a><a href="/health">Health</a></nav>
</header>
<main>
  <section>
    <div class="card">
      <h2>Hybrid Search (BM25 + Vector RRF)</h2>
      <input id="q" placeholder="Search vault, code, episodes, facts..."/>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <select id="layer"><option value="">All Layers</option><option value="agent_memory">agent_memory</option><option value="knowledge_base">knowledge_base</option></select>
        <input id="corpus" placeholder="Corpus filter (optional)"/>
      </div>
      <button onclick="runSearch()">Search Memory</button>
      <div id="why"></div>
      <div id="chips" class="chips"></div>
      <div id="hits"></div>
    </div>
    <div class="card">
      <h2>Record Episode (Pre-Write Redaction Guard)</h2>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <select id="epLayer"><option value="agent_memory">agent_memory</option><option value="knowledge_base">knowledge_base</option></select>
        <input id="epCorpus" value="default" placeholder="corpus"/>
      </div>
      <input id="epTitle" placeholder="Episode title"/>
      <textarea id="epContent" rows="3" placeholder="Episode content (secrets auto-blocked with 422 REDACTION_BLOCKED)"></textarea>
      <button onclick="addEpisode()">Save Episode</button>
      <div id="epMsg"></div>
    </div>
  </section>
  <section>
    <div class="card">
      <h2>Memory Graph (Layers -> Episodes -> Facts)</h2>
      <svg id="graph" viewBox="0 0 840 480"></svg>
      <div id="graphStats" style="margin-top:8px;font-size:12px;color:var(--muted)">Loading graph...</div>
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
async function loadGraph() {
  const r = await fetch('/v1/memory/graph');
  const g = await r.json();
  const svg = document.getElementById('graph');
  svg.innerHTML = '';
  const pos = {};
  const layers = g.nodes.filter(n => n.kind === 'layer');
  const eps = g.nodes.filter(n => n.kind === 'episode');
  const facts = g.nodes.filter(n => n.kind === 'fact');
  layers.forEach((n, i) => pos[n.id] = {x: 140, y: 120 + i * 200, color: '#38bdf8', r: 16});
  eps.forEach((n, i) => pos[n.id] = {x: 420, y: 60 + (i % 8) * 52, color: '#a78bfa', r: 10});
  facts.forEach((n, i) => pos[n.id] = {x: 700, y: 50 + (i % 10) * 42, color: '#34d399', r: 7});
  const ns = 'http://www.w3.org/2000/svg';
  (g.edges || []).forEach(e => {
    const a = pos[e.source], b = pos[e.target];
    if (!a || !b) return;
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', a.x); line.setAttribute('y1', a.y);
    line.setAttribute('x2', b.x); line.setAttribute('y2', b.y);
    line.setAttribute('stroke', '#2a3a58'); line.setAttribute('stroke-width', '1.4');
    svg.appendChild(line);
  });
  (g.nodes || []).forEach(n => {
    const p = pos[n.id]; if (!p) return;
    const c = document.createElementNS(ns, 'circle');
    c.setAttribute('cx', p.x); c.setAttribute('cy', p.y); c.setAttribute('r', p.r);
    c.setAttribute('fill', p.color);
    svg.appendChild(c);
    const t = document.createElementNS(ns, 'text');
    t.setAttribute('x', p.x + p.r + 6); t.setAttribute('y', p.y + 4);
    t.setAttribute('fill', '#cbd5e1'); t.setAttribute('font-size', '11');
    t.textContent = (n.label || n.id).slice(0, 28);
    svg.appendChild(t);
  });
  document.getElementById('graphStats').textContent = `Layers: ${layers.length} | Episodes: ${eps.length} | Facts: ${facts.length}`;
}
async function runSearch() {
  const body = { query: document.getElementById('q').value };
  const l = document.getElementById('layer').value;
  const c = document.getElementById('corpus').value.trim();
  if (l) body.layer = l;
  if (c) body.corpus = c;
  const r = await fetch('/v1/search', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  const why = document.getElementById('why');
  why.innerHTML = d.why_empty ? `<div class="banner warn">why_empty: <b>${esc(d.why_empty)}</b> (mode: ${esc(d.mode || 'n/a')})</div>` : `<div class="banner ok">mode: ${esc(d.mode || 'hybrid')} | hits: ${(d.results||[]).length} + ${(d.memory_records||[]).length}</div>`;
  const chips = document.getElementById('chips');
  chips.innerHTML = (d.cite_chips || []).map(x => `<span class="chip">${esc(x.citation)}</span>`).join('');
  const hits = document.getElementById('hits');
  const all = [...(d.memory_records || []), ...(d.results || [])];
  hits.innerHTML = all.slice(0, 10).map(h => `<div class="hit"><small>${esc(h.citation || h.path)}</small>${esc((h.excerpt || '').slice(0, 180))}</div>`).join('');
}
async function addEpisode() {
  const body = {
    layer: document.getElementById('epLayer').value,
    corpus: document.getElementById('epCorpus').value.trim() || 'default',
    title: document.getElementById('epTitle').value,
    content: document.getElementById('epContent').value
  };
  const r = await fetch('/v1/memory/episodes', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  const box = document.getElementById('epMsg');
  if (!r.ok) {
    box.innerHTML = `<div class="banner err">HTTP ${r.status}: ${esc(d.code || d.error)} (${esc(d.rule || '')})</div>`;
  } else {
    box.innerHTML = `<div class="banner ok">Saved episode:${esc(d.id)} in ${esc(d.layer)}/${esc(d.corpus)}</div>`;
    loadGraph();
  }
}
loadGraph();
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
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0b0f17; color:#e5ecf8; }
  header { display:flex; align-items:center; justify-content:space-between; padding:14px 20px; border-bottom:1px solid #23304a; background:#0e1420; }
  header h1 { margin:0; font-size:17px; }
  nav a { color:#38bdf8; text-decoration:none; margin-left:16px; font-size:14px; }
  main { max-width:1100px; margin:20px auto; padding:0 16px; }
  table { width:100%; border-collapse:collapse; background:#121826; border:1px solid #23304a; border-radius:8px; overflow:hidden; font-size:13px; }
  th, td { padding:10px 12px; border-bottom:1px solid #1e293b; text-align:left; }
  th { color:#8fa2c2; text-transform:uppercase; font-size:11px; letter-spacing:0.6px; }
  .tag { padding:2px 8px; border-radius:999px; font-size:11px; background:#1e293b; color:#38bdf8; }
  .tag.blocked { background:rgba(248,113,113,0.16); color:#f87171; }
</style>
</head>
<body>
<header>
  <h1>Folio Audit Ledger</h1>
  <nav><a href="/viewer">Observatory</a><a href="/folio">Folio Ledger</a><a href="/health">Health</a></nav>
</header>
<main>
  <table>
    <thead><tr><th>ID</th><th>Timestamp</th><th>Action</th><th>Layer / Corpus</th><th>Entity</th><th>Summary</th></tr></thead>
    <tbody id="rows"><tr><td colspan="6">Loading...</td></tr></tbody>
  </table>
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
fetch('/v1/folio').then(r => r.json()).then(d => {
  const tb = document.getElementById('rows');
  const entries = d.entries || [];
  if (!entries.length) { tb.innerHTML = '<tr><td colspan="6">No audit entries yet.</td></tr>'; return; }
  tb.innerHTML = entries.map(e => `<tr><td>${esc(e.id)}</td><td>${esc(e.ts)}</td><td><span class="tag ${e.action==='redaction_blocked'?'blocked':''}">${esc(e.action)}</span></td><td>${esc(e.layer)}/${esc(e.corpus)}</td><td>${esc(e.entity_id)}</td><td>${esc(e.summary)}</td></tr>`).join('');
});
</script>
</body>
</html>"##;
