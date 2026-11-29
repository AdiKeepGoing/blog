/* Pure-browser counterpart of warehouseSearch.py; no API or Python service.
 * Educational A* implementation: maze-distance bound, MST cache, parent links.
 */
(function (root) {
  'use strict';
  const LABELS = {
    ucs: 'UCS（最优性基线）', baseline: '基础 A*（曼哈顿 MST）',
    distance: 'A*（真实距离，无 MST 缓存）', cached: 'A*（真实距离 + MST 缓存）',
    optimized: '优化 A*（真实距离 + 缓存 + 父结点）'
  };
  const ROWS = [
    '%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%',
    '%          %         %          %',
    '%          %  %%%%%  %  %%%%%%  %',
    '%  .       %   .             .  %',
    '%                    %          %',
    '%          %         %          %',
    '%          % %%%     %   %%%    %',
    '%   %%%%%  % %%%     %   %%%    %',
    '%   %%%%%  % %%% %%% %   %%%    %',
    '%          % %%% %%% %   %%%    %',
    '% %%  %%%        %%% %   %%%    %',
    '% %%  %%%  %                 %% %',
    '% %%  %%%  %         %       %% %',
    '%          %     .   %          %',
    '%   %%%%%  %  %%%%%  %  %%%%%   %',
    '%   %%%%%  %  %%%%%  %  %%%%%   %',
    '%                    %          %',
    '%  .       %                 .  %',
    '%          %    P    %          %',
    '%          %         %          %',
    '%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%'
  ];
  const WIDTH = ROWS[0].length, HEIGHT = ROWS.length, CELLS = WIDTH * HEIGHT;
  // Match Berkeley/Python successor ordering exactly: north, south, east, west.
  const DELTAS = [WIDTH, -WIDTH, 1, -1];
  const point = cell => [cell % WIDTH, Math.floor(cell / WIDTH)];
  const cellAt = p => p[0] + p[1] * WIDTH;
  const walls = new Uint8Array(CELLS);
  let base;
  const checkpoints = [];
  ROWS.forEach((row, ry) => Array.from(row).forEach((symbol, x) => {
    const cell = x + (HEIGHT - ry - 1) * WIDTH;
    walls[cell] = symbol === '%' ? 1 : 0;
    if (symbol === 'P') base = cell;
    if (symbol === '.') checkpoints.push(cell);
  }));
  checkpoints.sort((a, b) => (a % WIDTH - b % WIDTH) || (Math.floor(a / WIDTH) - Math.floor(b / WIDTH)));
  const checkpointIndex = new Map(checkpoints.map((c, i) => [c, i]));
  const FULL_MASK = (1 << checkpoints.length) - 1;

  class Heap {
    constructor() { this.items = []; }
    static less(a, b) { return a.f < b.f || (a.f === b.f && (a.tie < b.tie || (a.tie === b.tie && a.serial < b.serial))); }
    push(value) {
      const a = this.items; a.push(value);
      let i = a.length - 1;
      while (i > 0) {
        const parent = (i - 1) >> 1;
        if (!Heap.less(a[i], a[parent])) break;
        [a[i], a[parent]] = [a[parent], a[i]]; i = parent;
      }
    }
    pop() {
      const a = this.items, first = a[0], last = a.pop();
      if (a.length) {
        a[0] = last;
        let i = 0;
        while (true) {
          const left = i * 2 + 1, right = left + 1;
          let smallest = i;
          if (left < a.length && Heap.less(a[left], a[smallest])) smallest = left;
          if (right < a.length && Heap.less(a[right], a[smallest])) smallest = right;
          if (smallest === i) break;
          [a[i], a[smallest]] = [a[smallest], a[i]]; i = smallest;
        }
      }
      return first;
    }
  }

  function bfs(source) {
    const distances = new Int32Array(CELLS).fill(-1), queue = [source];
    distances[source] = 0;
    for (let head = 0; head < queue.length; head++) {
      const cell = queue[head];
      for (const delta of DELTAS) {
        const next = cell + delta;
        if (next < 0 || next >= CELLS || walls[next] || distances[next] !== -1) continue;
        distances[next] = distances[cell] + 1; queue.push(next);
      }
    }
    return distances;
  }

  function scenario() {
    const free = walls.reduce((sum, value) => sum + (value ? 0 : 1), 0);
    return {
      title: '仓库六检查点巡检与返航', rows: ROWS.slice(), width: WIDTH, height: HEIGHT,
      base: point(base), checkpoints: checkpoints.map(point), algorithms: {...LABELS},
      free_cells: free, state_upper_bound: free * (FULL_MASK + 1)
    };
  }

  function solve(variant = 'optimized', recordTrace = true) {
    if (!Object.hasOwn(LABELS, variant)) throw new Error('未知算法：' + variant);
    const maze = !['ucs', 'baseline'].includes(variant), cacheEnabled = ['cached', 'optimized'].includes(variant);
    const parentMode = variant === 'optimized', distanceMaps = new Map(), subsetCache = new Map();
    let heuristicCalls = 0, mstEvaluations = 0, cacheHits = 0, expanded = 0, serial = 0, copies = 0;
    const prepStart = performance.now();
    if (maze) for (const source of [base, ...checkpoints]) distanceMaps.set(source, bfs(source));
    const preprocessing = performance.now() - prepStart, searchStart = performance.now();
    function distance(a, b) {
      if (maze) return distanceMaps.has(b) ? distanceMaps.get(b)[a] : distanceMaps.get(a)[b];
      return Math.abs(a % WIDTH - b % WIDTH) + Math.abs(Math.floor(a / WIDTH) - Math.floor(b / WIDTH));
    }
    function subsetBound(mask) {
      if (cacheEnabled && subsetCache.has(mask)) { cacheHits++; return subsetCache.get(mask); }
      const indices = checkpoints.map((_, i) => i).filter(i => mask & (1 << i));
      mstEvaluations++;
      const connected = [indices[0]], pending = new Set(indices.slice(1));
      let mst = 0;
      while (pending.size) {
        let edge = Infinity, target = Infinity;
        for (const a of connected) for (const b of pending) {
          const cost = distance(checkpoints[a], checkpoints[b]);
          if (cost < edge || (cost === edge && b < target)) { edge = cost; target = b; }
        }
        mst += edge; connected.push(target); pending.delete(target);
      }
      const value = mst + Math.min(...indices.map(i => distance(checkpoints[i], base)));
      if (cacheEnabled) subsetCache.set(mask, value);
      return value;
    }
    function heuristic(cell, visited) {
      if (variant === 'ucs') return 0;
      heuristicCalls++;
      const remaining = FULL_MASK ^ visited;
      if (!remaining) return distance(cell, base);
      let nearest = Infinity;
      checkpoints.forEach((p, i) => { if (remaining & (1 << i)) nearest = Math.min(nearest, distance(cell, p)); });
      return nearest + subsetBound(remaining);
    }
    const frontier = new Heap(), best = new Map([[base, 0]]), open = new Map([[base, 0]]), parents = new Map();
    frontier.push({f: heuristic(base, 0), tie: 0, serial: serial++, state: base, g: 0, path: parentMode ? null : []});
    const trace = [];
    let actions = [], found = false, peak = 1;
    while (frontier.items.length) {
      const node = frontier.pop(), {state, g} = node;
      if (g !== best.get(state)) continue;
      open.delete(state);
      const cell = state % CELLS, mask = Math.floor(state / CELLS), goal = cell === base && mask === FULL_MASK;
      if (!goal) {
        expanded++;
        DELTAS.forEach((delta, action) => {
          const nextCell = cell + delta;
          if (nextCell < 0 || nextCell >= CELLS || walls[nextCell]) return;
          const index = checkpointIndex.get(nextCell);
          const nextMask = index === undefined ? mask : mask | (1 << index);
          const child = nextMask * CELLS + nextCell, nextG = g + 1;
          if (nextG >= (best.get(child) ?? Infinity)) return;
          best.set(child, nextG);
          const h = heuristic(nextCell, nextMask);
          let childPath = null;
          if (parentMode) parents.set(child, [state, action]);
          else { childPath = node.path.concat(action); copies++; }
          frontier.push({f: nextG + h, tie: parentMode ? -nextG : 0, serial: serial++, state: child, g: nextG, path: childPath});
          open.set(child, nextG);
        });
        peak = Math.max(peak, open.size);
      }
      if (recordTrace) trace.push({position: point(cell), mask, g, h: node.f - g, f: node.f, open: open.size, expanded, goal});
      if (goal) {
        if (parentMode) {
          let cursor = state;
          while (parents.has(cursor)) {
            const [previous, action] = parents.get(cursor);
            actions.push(action); cursor = previous;
          }
          actions.reverse();
        } else actions = node.path;
        found = true; break;
      }
    }
    const elapsed = performance.now() - searchStart;
    const statistics = {
      algorithm: variant, label: LABELS[variant], found, steps: actions.length, cost: found ? actions.length : null,
      expanded, peak_frontier: peak, preprocessing_ms: preprocessing, search_ms: elapsed, total_ms: preprocessing + elapsed,
      heuristic_calls: heuristicCalls, mst_evaluations: mstEvaluations, cache_hits: cacheHits,
      path_list_copies: copies, parent_links: parents.size, trace_recorded: recordTrace
    };
    let cell = base;
    const path = [point(base)];
    for (const action of actions) { cell += DELTAS[action]; path.push(point(cell)); }
    const firstVisits = new Map();
    path.forEach((p, index) => {
      const checkpoint = checkpointIndex.get(cellAt(p));
      if (checkpoint !== undefined && !firstVisits.has(checkpoint)) firstVisits.set(checkpoint, index);
    });
    return {
      statistics, trace, path, order: Array.from(firstVisits.keys(), i => i + 1),
      return_index: Math.max(...firstVisits.values())
    };
  }

  function oracle() {
    const maps = new Map([base, ...checkpoints].map(p => [p, bfs(p)]));
    let best = Infinity;
    function visit(current, mask, cost) {
      if (mask === FULL_MASK) { best = Math.min(best, cost + maps.get(current)[base]); return; }
      checkpoints.forEach((p, i) => {
        if (!(mask & (1 << i))) visit(p, mask | (1 << i), cost + maps.get(current)[p]);
      });
    }
    visit(base, 0, 0);
    return best;
  }

  function compare(repeats = 3) {
    const optimal = oracle(), results = [];
    const median = values => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
    for (const variant of Object.keys(LABELS)) {
      const runs = Array.from({length: repeats}, () => solve(variant, false).statistics);
      if (runs.some(r => !r.found || r.cost !== optimal)) throw new Error('路线未通过最优性校验');
      const row = {...runs[0]};
      for (const key of ['preprocessing_ms', 'search_ms', 'total_ms']) row[key] = median(runs.map(r => r[key]));
      row.repeats = repeats; results.push(row);
    }
    return {optimal_cost: optimal, results};
  }
  const api = {scenario, solve, compare, oracle};
  root.WarehouseSearch = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(globalThis);
