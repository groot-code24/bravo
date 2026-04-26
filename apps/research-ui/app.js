const API = 'http://localhost:8000';
const TIMEOUT = 30000;

let _heatmapData = null;
let _heatmapView = 'head';
let _reportMarkdown = '';
let _llChart = null;
let _dlaChart = null;
let _activeRunId = null;

async function fetchWithTimeout(url, opts = {}) {
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), TIMEOUT);
  try {
    const r = await fetch(url, { ...opts, signal: ctrl.signal });
    clearTimeout(tid);
    return r;
  } catch (e) {
    clearTimeout(tid);
    throw e;
  }
}

async function checkApi() {
  try {
    const r = await fetchWithTimeout(`${API}/health`);
    if (r.ok) return true;
  } catch (_) {}
  return false;
}

async function loadRuns() {
  try {
    const r = await fetchWithTimeout(`${API}/results`);
    if (!r.ok) return;
    const data = await r.json();
    const sel = document.getElementById('run-select');
    sel.innerHTML = '<option value="">— select a run —</option>';
    (data.runs || []).forEach(run => {
      const opt = document.createElement('option');
      opt.value = run.run_id;
      const label = run.model_name
        ? `${run.run_id} — ${run.model_name} / ${run.task_name || '?'}`
        : run.run_id;
      opt.textContent = label;
      sel.appendChild(opt);
    });
    if (data.runs && data.runs.length > 0) {
      sel.value = data.runs[0].run_id;
      loadResult(data.runs[0].run_id);
    }
  } catch (e) {
    console.warn('loadRuns failed:', e);
  }
}

async function loadResult(runId) {
  if (!runId) return;
  try {
    const r = await fetchWithTimeout(`${API}/results/${runId}`);
    if (!r.ok) { console.warn('result not found'); return; }
    const data = await r.json();
    renderMetricCards(data);
    if (data.patching_heatmap) {
      _heatmapData = data.patching_heatmap;
      renderHeatmap(_heatmapData);
    }
    if (data.logit_lens) renderLogitLens(data.logit_lens);
    if (data.dla) renderDLA(data.dla);
    if (data.circuit) renderCircuitGraph(data.circuit);
    if (data.report_markdown) {
      _reportMarkdown = data.report_markdown;
      renderReport(data.report_markdown);
    }
  } catch (e) {
    console.warn('loadResult failed:', e);
  }
}

function onRunChange(runId) {
  if (runId) loadResult(runId);
}

function renderMetricCards(data) {
  const faith = data.faithfulness || {};
  const cfg = data.config || {};
  const circuit = data.circuit || {};

  const nCircuit = (circuit.nodes || []).length;
  const nTotal = cfg.n_total_components || 1;
  const compression = nTotal > 0 ? ((1 - nCircuit / nTotal) * 100).toFixed(1) + '%' : '—';

  document.getElementById('m-circuit').textContent = nCircuit || '—';
  const meanR = faith.mean_recovery;
  document.getElementById('m-faith').textContent = meanR != null ? (meanR * 100).toFixed(1) + '%' : '—';
  const ci = (faith.ci_95_lower != null && faith.ci_95_upper != null)
    ? `95% CI [${(faith.ci_95_lower * 100).toFixed(1)}–${(faith.ci_95_upper * 100).toFixed(1)}%]`
    : '';
  document.getElementById('m-faith-ci').innerHTML = ci ? `<span class="ci-badge">${ci}</span>` : '';
  document.getElementById('m-compress').textContent = compression;
  document.getElementById('m-pac').textContent = faith.formal_epsilon != null ? faith.formal_epsilon.toFixed(4) : (cfg.formal_epsilon != null ? cfg.formal_epsilon.toFixed(4) : '—');
  document.getElementById('m-pac-delta').textContent = cfg.formal_delta != null ? `δ=${cfg.formal_delta}` : '';
  document.getElementById('m-runtime').textContent = cfg.runtime_seconds != null ? cfg.runtime_seconds.toFixed(1) : '—';
}

function renderHeatmap(data) {
  if (!data || !data.layers || !data.heads) return;
  const wrap = document.getElementById('heatmap-wrap');
  const svg = d3.select('#heatmap-svg');
  svg.selectAll('*').remove();

  const layers = data.layers;
  const heads = data.heads;
  const values = data.values;
  const maxAbs = data.max_abs_score || 1;

  const cellW = Math.min(Math.floor((wrap.clientWidth - 60) / Math.max(heads.length, 1)), 32);
  const cellH = 24;
  const padLeft = 42;
  const padTop = 24;
  const totalW = padLeft + heads.length * cellW;
  const totalH = padTop + layers.length * cellH + 20;

  svg.attr('width', totalW).attr('height', totalH);

  const colorScale = d3.scaleDiverging()
    .domain([-1, 0, 1])
    .interpolator(d3.interpolateRgbBasis(['#4A90D9', '#ffffff', '#E86040']));

  const tip = document.getElementById('heatmap-tip');

  layers.forEach((layer, li) => {
    heads.forEach((head, hi) => {
      const score = values[li] ? (values[li][hi] || 0) : 0;
      const norm = maxAbs > 0 ? score / maxAbs : 0;

      svg.append('rect')
        .attr('x', padLeft + hi * cellW)
        .attr('y', padTop + li * cellH)
        .attr('width', cellW - 1)
        .attr('height', cellH - 1)
        .attr('rx', 2)
        .attr('fill', colorScale(norm))
        .attr('opacity', 0.9)
        .style('cursor', 'pointer')
        .on('mousemove', (event) => {
          tip.style.display = 'block';
          tip.style.left = (event.clientX + 12) + 'px';
          tip.style.top = (event.clientY - 8) + 'px';
          tip.textContent = `Layer ${layer} Head ${head}: score=${score.toFixed(3)}`;
        })
        .on('mouseleave', () => { tip.style.display = 'none'; });
    });

    svg.append('text')
      .attr('x', padLeft - 4)
      .attr('y', padTop + li * cellH + cellH / 2 + 4)
      .attr('text-anchor', 'end')
      .attr('fill', '#8b8fa8')
      .attr('font-size', 10)
      .text(`L${layer}`);
  });

  heads.forEach((head, hi) => {
    svg.append('text')
      .attr('x', padLeft + hi * cellW + cellW / 2)
      .attr('y', padTop - 6)
      .attr('text-anchor', 'middle')
      .attr('fill', '#8b8fa8')
      .attr('font-size', 9)
      .text(head % 2 === 0 ? `H${head}` : '');
  });
}

function switchHeatmapView(view) {
  _heatmapView = view;
  document.getElementById('btn-heads').classList.toggle('active', view === 'head');
  document.getElementById('btn-mlp').classList.toggle('active', view === 'mlp');
  if (_heatmapData) renderHeatmap(_heatmapData);
}

function renderLogitLens(data) {
  if (!data || !data.layers) return;
  const ctx = document.getElementById('logit-lens-chart').getContext('2d');
  if (_llChart) _llChart.destroy();

  const firstCorrect = data.target_prob
    ? data.target_prob.findIndex(p => p >= 0.1)
    : -1;

  _llChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: data.layers,
      datasets: [
        {
          label: 'Target Token Probability',
          data: data.target_prob,
          borderColor: '#1db98e',
          backgroundColor: 'rgba(29,185,142,0.1)',
          fill: true,
          tension: 0.3,
          yAxisID: 'y',
          pointRadius: 2,
        },
        {
          label: 'Entropy',
          data: data.entropy,
          borderColor: '#f5a623',
          borderDash: [4, 4],
          tension: 0.3,
          yAxisID: 'y2',
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#8b8fa8', font: { size: 11 } } },
        annotation: firstCorrect >= 0 ? {
          annotations: {
            line1: {
              type: 'line',
              xMin: firstCorrect, xMax: firstCorrect,
              borderColor: 'rgba(124,109,242,0.6)',
              borderDash: [5, 5],
              borderWidth: 1.5,
              label: { content: 'First correct', display: true, color: '#7c6df2', font: { size: 10 } },
            }
          }
        } : {},
      },
      scales: {
        x: { ticks: { color: '#8b8fa8', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
        y: { position: 'left', min: 0, max: 1, ticks: { color: '#8b8fa8', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
        y2: { position: 'right', ticks: { color: '#f5a623', font: { size: 10 } }, grid: { display: false } },
      },
    },
  });
}

function renderDLA(data) {
  if (!data || !data.labels) return;
  const ctx = document.getElementById('dla-chart').getContext('2d');
  if (_dlaChart) _dlaChart.destroy();

  const colors = data.values.map(v => v >= 0 ? 'rgba(29,185,142,0.8)' : 'rgba(232,96,64,0.8)');

  _dlaChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: data.labels,
      datasets: [{
        label: 'Logit Contribution',
        data: data.values,
        backgroundColor: colors,
        borderRadius: 3,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: ctx => ` ${ctx.parsed.x.toFixed(4)}` } },
      },
      scales: {
        x: { ticks: { color: '#8b8fa8', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
        y: { ticks: { color: '#8b8fa8', font: { size: 9 } }, grid: { display: false } },
      },
    },
  });
}

function renderCircuitGraph(circuitData) {
  const svg = d3.select('#circuit-svg');
  svg.selectAll('*').remove();

  const nodes = (circuitData.nodes || []).map((n, i) => ({
    id: typeof n === 'string' ? n : JSON.stringify(n),
    label: typeof n === 'string' ? n : (n.kind + ' L' + n.layer + (n.index != null ? 'H' + n.index : '')),
    layer: (typeof n === 'object' && n.layer) || i,
    score: (typeof n === 'object' && n.score) || 0.5,
  }));

  const edges = (circuitData.edges || []).map(e => ({
    source: typeof e.source === 'string' ? e.source : JSON.stringify(e.source),
    target: typeof e.target === 'string' ? e.target : JSON.stringify(e.target),
    weight: e.weight || 0.5,
  }));

  if (nodes.length === 0) {
    svg.append('text')
      .attr('x', '50%').attr('y', '50%')
      .attr('text-anchor', 'middle')
      .attr('fill', '#8b8fa8')
      .attr('font-size', 14)
      .text('No circuit data loaded');
    return;
  }

  const wrap = document.getElementById('circuit-graph-wrap');
  const W = wrap.clientWidth, H = wrap.clientHeight || 400;

  const maxLayer = Math.max(...nodes.map(n => n.layer), 1);
  const colorScale = d3.scaleSequential().domain([0, maxLayer])
    .interpolator(d3.interpolateRgbBasis(['#7c6df2', '#1db98e', '#e86040']));

  const sim = d3.forceSimulation(nodes)
    .force('link', d3.forceLink(edges).id(d => d.id).distance(80).strength(0.5))
    .force('charge', d3.forceManyBody().strength(-200))
    .force('center', d3.forceCenter(W / 2, H / 2))
    .force('collide', d3.forceCollide(28));

  const g = svg.append('g');

  svg.call(d3.zoom().on('zoom', e => g.attr('transform', e.transform)));

  const link = g.append('g').selectAll('line')
    .data(edges).join('line')
    .attr('stroke', 'rgba(255,255,255,0.15)')
    .attr('stroke-width', d => 1 + (d.weight || 0.5) * 3);

  const node = g.append('g').selectAll('circle')
    .data(nodes).join('circle')
    .attr('r', d => 6 + 14 * Math.abs(d.score || 0.5))
    .attr('fill', d => colorScale(d.layer))
    .attr('stroke', 'rgba(255,255,255,0.2)')
    .attr('stroke-width', 1.5)
    .style('cursor', 'pointer')
    .call(d3.drag()
      .on('start', (e, d) => { if (!e.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
      .on('drag', (e, d) => { d.fx = e.x; d.fy = e.y; })
      .on('end', (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; })
    )
    .on('click', (_, d) => {
      const detail = document.getElementById('node-detail');
      document.getElementById('node-detail-content').innerHTML =
        `<strong>${d.label}</strong><br>Layer: ${d.layer}<br>Score: ${(d.score || 0).toFixed(3)}`;
      detail.classList.add('visible');
    });

  const label = g.append('g').selectAll('text')
    .data(nodes).join('text')
    .attr('font-size', 9)
    .attr('fill', '#e8e9f0')
    .attr('text-anchor', 'middle')
    .attr('dy', '0.35em')
    .attr('pointer-events', 'none')
    .text(d => d.label.length > 10 ? d.label.slice(0, 10) : d.label);

  sim.on('tick', () => {
    link
      .attr('x1', d => d.source.x).attr('y1', d => d.source.y)
      .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
    node.attr('cx', d => d.x).attr('cy', d => d.y);
    label.attr('x', d => d.x).attr('y', d => d.y + (6 + 14 * Math.abs(d.score || 0.5)) + 10);
  });
}

function renderReport(markdown) {
  const container = document.getElementById('report-sections');
  container.innerHTML = '';
  const html = marked.parse(markdown || '');
  const tmp = document.createElement('div');
  tmp.innerHTML = html;

  const children = Array.from(tmp.children);
  let sections = [];
  let current = null;

  children.forEach(el => {
    if (el.tagName === 'H2' || (el.tagName === 'P' && /^\d+\./.test(el.textContent))) {
      if (current) sections.push(current);
      current = { title: el.textContent.trim(), body: [] };
    } else if (current) {
      current.body.push(el.outerHTML);
    } else {
      sections.push({ title: el.textContent.trim().slice(0, 60), body: [el.outerHTML] });
    }
  });
  if (current) sections.push(current);

  if (sections.length === 0) {
    sections = [{ title: 'Full Report', body: [html] }];
  }

  sections.forEach((sec, i) => {
    const wrap = document.createElement('div');
    wrap.className = 'report-section';

    const header = document.createElement('div');
    header.className = 'report-section-header';
    header.innerHTML = `<span>${sec.title}</span><span>${i === 0 ? '▲' : '▼'}</span>`;

    const body = document.createElement('div');
    body.className = 'report-section-body' + (i === 0 ? ' open' : '');
    body.innerHTML = sec.body.join('') || '<em>No content.</em>';

    header.addEventListener('click', () => {
      const isOpen = body.classList.contains('open');
      body.classList.toggle('open', !isOpen);
      header.querySelector('span:last-child').textContent = isOpen ? '▼' : '▲';
    });

    wrap.appendChild(header);
    wrap.appendChild(body);
    container.appendChild(wrap);
  });
}

function copyReport() {
  if (_reportMarkdown) {
    navigator.clipboard.writeText(_reportMarkdown).catch(() => {
      const ta = document.createElement('textarea');
      ta.value = _reportMarkdown;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    });
  }
}

function openModal() {
  document.getElementById('modal-overlay').classList.add('open');
}

function closeModal() {
  document.getElementById('modal-overlay').classList.remove('open');
}

function setModel(name) {
  document.getElementById('cfg-model').value = name;
}

async function startAnalysis() {
  const model = document.getElementById('cfg-model').value.trim();
  const task = document.getElementById('cfg-task').value;
  const n = parseInt(document.getElementById('cfg-n').value);
  const solver = document.querySelector('input[name="solver"]:checked').value;
  const load4bit = document.getElementById('toggle-4bit').classList.contains('on');
  const runSae = document.getElementById('toggle-sae').classList.contains('on');

  closeModal();

  try {
    const r = await fetchWithTimeout(`${API}/analyse`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_name: model, task_name: task, n_examples: n, solver, load_in_4bit: load4bit, run_sae: runSae }),
    });
    if (!r.ok) { alert('Failed to start analysis'); return; }
    const data = await r.json();
    _activeRunId = data.run_id;
    subscribeToProgress(data.run_id);
  } catch (e) {
    alert('Error starting analysis: ' + e.message);
  }
}

function subscribeToProgress(runId) {
  const terminal = document.getElementById('progress-terminal');
  const log = document.getElementById('progress-log');
  const bar = document.getElementById('progress-bar');
  const pct = document.getElementById('progress-pct');

  terminal.classList.add('visible');
  log.innerHTML = '';

  try {
    const es = new EventSource(`${API}/stream/${runId}`);
    es.onmessage = (ev) => {
      try {
        const d = JSON.parse(ev.data);
        if (d.message) {
          const line = document.createElement('div');
          line.textContent = `> ${d.message}`;
          log.appendChild(line);
          log.scrollTop = log.scrollHeight;
        }
        if (d.percent != null) {
          bar.style.width = d.percent + '%';
          pct.textContent = d.percent + '%';
        }
        if (d.status === 'complete' || d.status === 'error') {
          es.close();
          terminal.classList.remove('visible');
          if (d.status === 'complete') {
            loadRuns();
            loadResult(runId);
          } else {
            alert('Analysis error: ' + (d.error || 'unknown'));
          }
        }
      } catch (_) {}
    };
    es.onerror = () => { es.close(); terminal.classList.remove('visible'); };
  } catch (_) {
    terminal.classList.remove('visible');
  }
}

function dismissBanner() {
  document.getElementById('api-banner').style.display = 'none';
}

document.addEventListener('DOMContentLoaded', async () => {
  const ok = await checkApi();
  if (!ok) {
    document.getElementById('api-banner').style.display = 'flex';
    return;
  }
  await loadRuns();
});
