'use strict';
const $ = id => document.getElementById(id);
const notes = {
  baseline: '忽略墙壁估计距离；每个状态重算 MST，并复制完整路径列表。',
  optimized: '墙内真实距离 + 剩余集合缓存 + 父结点回溯；f 相同时优先更大的 g。',
  ucs: 'h = 0。按真实累计代价搜索，为最优路线提供对照。',
  distance: '仅替换距离估计，保持 FIFO 同分规则和路径复制，观察搜索量变化。',
  cached: '在真实距离上增加 MST 缓存，保持搜索顺序，单独观察计算量变化。'
};
let scenario, run = null, cursor = 0, current = null, timer = null, controller = null;
let complete = false, expandedCells = new Map();
// Compute in a browser worker. Local file previews fall back to the same engine.
let searchWorker = null, requestSerial = 0;
const requests = new Map();
if (location.protocol === 'http:' || location.protocol === 'https:') {
  try { searchWorker = new Worker('./warehouse-worker.js'); } catch (_) { /* fallback below */ }
}
function settle(id, error, result) {
  const request = requests.get(id);
  if (!request) return;
  requests.delete(id); request.cleanup();
  error ? request.reject(error) : request.resolve(result);
}
if (searchWorker) {
  searchWorker.onmessage = ({data}) => settle(
    data.id, data.error ? new Error(data.error) : null, data.result
  );
  searchWorker.onerror = () => {
    for (const [id] of requests) settle(id, new Error('搜索线程未能加载，请刷新页面重试。'));
    searchWorker.terminate(); searchWorker = null;
  };
}
function compute(method, algorithm, signal) {
  return new Promise((resolve, reject) => {
    const id = ++requestSerial;
    const abort = () => settle(id, new DOMException('Cancelled', 'AbortError'));
    requests.set(id, {resolve, reject, cleanup: () => signal?.removeEventListener('abort', abort)});
    if (signal?.aborted) { abort(); return; }
    signal?.addEventListener('abort', abort, {once: true});
    if (searchWorker) searchWorker.postMessage({id, method, algorithm});
    else setTimeout(() => {
      if (!requests.has(id)) return;
      try {
        const result = method === 'run' ? WarehouseSearch.solve(algorithm)
          : method === 'compare' ? WarehouseSearch.compare() : WarehouseSearch.scenario();
        settle(id, null, result);
      } catch (error) { settle(id, error); }
    }, 0);
  });
}

function bits(mask = 0) {
  $('mask-bits').replaceChildren(...Array.from({length: 6}, (_, i) => {
    const bit = 5 - i, element = document.createElement('span');
    element.textContent = (mask & (1 << bit)) ? '1' : '0';
    if (mask & (1 << bit)) element.className = 'visited';
    element.title = '检查点 ' + (bit + 1);
    return element;
  }));
}

function pause() {
  clearInterval(timer); timer = null; $('play').textContent = '自动播放';
}

function reset() {
  pause(); controller?.abort(); controller = null;
  run = null; cursor = 0; current = null; complete = false;
  expandedCells.clear();
  $('expanded').textContent = '0'; $('open').textContent = '1';
  $('scores').textContent = '— / — / —'; $('steps').textContent = '—';
  $('position').textContent = '基站';
  $('route-order').textContent = '完成搜索后显示实际检查点访问顺序。';
  $('run-detail').textContent = '浏览器直接执行算法并回放真实搜索过程，无需启动本地服务。';
  $('status').textContent = '选择算法，单步观察或播放完整搜索。';
  $('algorithm-note').textContent = notes[$('algorithm').value];
  setBusy(false); bits(); draw();
}

function setBusy(busy) {
  for (const id of ['step', 'play', 'finish']) $(id).disabled = busy;
}

async function ensureRun() {
  if (run) return run;
  const request = new AbortController();
  controller = request;
  setBusy(true); $('status').textContent = '浏览器正在计算搜索轨迹…';
  try {
    const data = await compute('run', $('algorithm').value, request.signal);
    if (request.signal.aborted) throw new DOMException('Cancelled', 'AbortError');
    if (!data.statistics.found) throw new Error('未找到完整巡检与返航路线。');
    run = data;
    $('status').textContent = '轨迹就绪。逐步观察当前状态的 g、h、f 和访问记录。';
    return run;
  } finally {
    if (controller === request) { setBusy(false); controller = null; }
  }
}

function showResult() {
  pause(); complete = true;
  const s = run.statistics;
  $('steps').textContent = s.steps + ' 步';
  $('route-order').textContent = '基站 B → ' + run.order.map(n => '检查点 ' + n).join(' → ') + ' → 基站 B';
  $('run-detail').textContent = '总代价 ' + s.cost + '；MST 计算 ' + s.mst_evaluations + ' 次；缓存命中 '
    + s.cache_hits + ' 次；完整路径列表复制 ' + s.path_list_copies + ' 次。'
    + ' 本次含轨迹记录：预处理 ' + s.preprocessing_ms.toFixed(2) + ' ms，搜索 ' + s.search_ms.toFixed(2) + ' ms。';
  $('status').textContent = '六处检查已完成，并返回基站。青线为巡检路径，紫色虚线为最后的返航段。';
}

function advance(amount) {
  if (!run || complete) return;
  const until = Math.min(cursor + amount, run.trace.length);
  while (cursor < until) {
    current = run.trace[cursor++];
    if (!current.goal) {
      const key = current.position.join(',');
      expandedCells.set(key, (expandedCells.get(key) || 0) + 1);
    }
  }
  if (current) {
    $('expanded').textContent = current.expanded.toLocaleString();
    $('open').textContent = current.open.toLocaleString();
    $('scores').textContent = current.g + ' / ' + current.h + ' / ' + current.f;
    $('position').textContent = '(' + current.position.join(', ') + ')';
    bits(current.mask);
  }
  if (cursor === run.trace.length) showResult();
  draw();
}

function point(position) {
  return [(position[0] + .5) * 30, (scenario.height - position[1] - .5) * 30];
}

function draw() {
  if (!scenario) return;
  const canvas = $('map'), ctx = canvas.getContext('2d');
  canvas.width = scenario.width * 30; canvas.height = scenario.height * 30;
  ctx.fillStyle = '#eaf0ed'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  scenario.rows.forEach((row, y) => Array.from(row).forEach((cell, x) => {
    if (cell === '%') {
      ctx.fillStyle = '#314944'; ctx.fillRect(x * 30 + 1, y * 30 + 1, 28, 28);
    } else {
      ctx.fillStyle = x < 11 ? '#f3f8f4' : x < 21 ? '#f8faf6' : '#f2f7f8';
      ctx.fillRect(x * 30 + 1, y * 30 + 1, 28, 28);
    }
  }));
  for (const [key, visits] of expandedCells) {
    const [sx, sy] = point(key.split(',').map(Number));
    ctx.fillStyle = 'rgba(43,153,115,' + Math.min(.65, .2 + visits * .03) + ')';
    ctx.fillRect(sx - 14, sy - 14, 28, 28);
  }
  if (complete) {
    drawRoute(ctx, run.path.slice(0, run.return_index + 1), '#278dc6', false);
    drawRoute(ctx, run.path.slice(run.return_index), '#965bd7', true);
  }
  const [bx, by] = point(scenario.base);
  ctx.fillStyle = '#158465'; ctx.beginPath(); ctx.arc(bx, by, 12, 0, Math.PI * 2); ctx.fill();
  ctx.font = 'bold 16px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillStyle = 'white'; ctx.fillText('B', bx, by + .5);
  const mask = current?.mask || 0;
  scenario.checkpoints.forEach((p, index) => {
    const [x, y] = point(p), visited = mask & (1 << index);
    ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2);
    ctx.fillStyle = visited ? '#136858' : '#f0cf77'; ctx.fill();
    ctx.strokeStyle = visited ? '#0b5748' : '#b18b2d'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = visited ? 'white' : '#4b3914'; ctx.fillText(index + 1, x, y + .5);
  });
  if (current && !complete) {
    const [x, y] = point(current.position);
    ctx.beginPath(); ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fillStyle = '#e78038'; ctx.fill(); ctx.strokeStyle = 'white'; ctx.lineWidth = 2; ctx.stroke();
  }
}

function drawRoute(ctx, positions, color, dashed) {
  if (positions.length < 2) return;
  ctx.strokeStyle = color; ctx.lineWidth = 4; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.setLineDash(dashed ? [8, 5] : []); ctx.beginPath();
  positions.forEach((p, i) => { const [x, y] = point(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke(); ctx.setLineDash([]);
  // Direction markers clarify routes that share the same corridor.
  for (let i = 5; i < positions.length; i += 7) {
    const a = point(positions[i - 1]), b = point(positions[i]);
    const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
    ctx.save(); ctx.translate(b[0], b[1]); ctx.rotate(angle);
    ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(5, 0); ctx.lineTo(-4, -4);
    ctx.lineTo(-4, 4); ctx.closePath(); ctx.fill(); ctx.restore();
  }
}

function handleError(error) {
  if (error.name === 'AbortError') return;
  pause(); $('status').textContent = '运行失败：' + error.message;
}

$('step').addEventListener('click', async () => {
  try { pause(); await ensureRun(); advance(1); } catch (error) { handleError(error); }
});
$('play').addEventListener('click', async () => {
  if (timer) { pause(); return; }
  try {
    await ensureRun();
    if (complete) return;
    $('play').textContent = '暂停播放';
    timer = setInterval(() => advance(Number($('speed').value)), 50);
  } catch (error) { handleError(error); }
});
$('finish').addEventListener('click', async () => {
  try { pause(); await ensureRun(); advance(run.trace.length); } catch (error) { handleError(error); }
});
$('reset').addEventListener('click', reset);
$('algorithm').addEventListener('change', reset);
$('speed').addEventListener('input', () => { $('speed-value').textContent = $('speed').value; });
$('compare').addEventListener('click', async () => {
  $('compare').disabled = true; $('compare-status').textContent = '正在运行五组算法并独立核对最优代价…';
  try {
    const data = await compute('compare');
    const rows = data.results.map(r => {
      const row = document.createElement('tr');
      if (r.algorithm === 'optimized') row.className = 'highlight';
      for (const value of [r.label, r.steps, r.expanded, r.preprocessing_ms.toFixed(3),
        r.search_ms.toFixed(3), r.total_ms.toFixed(3), r.mst_evaluations, r.path_list_copies]) {
        const cell = document.createElement('td'); cell.textContent = value; row.appendChild(cell);
      }
      return row;
    });
    $('comparison-body').replaceChildren(...rows);
    const baseline = data.results.find(r => r.algorithm === 'baseline');
    const optimized = data.results.find(r => r.algorithm === 'optimized');
    $('compare-status').textContent = '720 种访问顺序独立验证：最优闭环为 ' + data.optimal_cost
      + ' 步，五组算法全部一致。优化版相比基础 A* 少展开 '
      + ((1 - optimized.expanded / baseline.expanded) * 100).toFixed(1) + '% 的状态。';
  } catch (error) {
    $('compare-status').textContent = '对比失败：' + error.message;
  } finally { $('compare').disabled = false; }
});

compute('scenario').then(data => {
  scenario = data;
  $('map-meta').textContent = data.width + ' × ' + data.height + ' · 三个区域 · 六个检查点';
  reset();
}).catch(error => {
  $('status').textContent = '演示加载失败：' + error.message;
  setBusy(true); $('compare').disabled = true;
});
