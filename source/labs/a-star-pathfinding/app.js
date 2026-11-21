(() => {
  "use strict";

  const ROWS = 9;
  const COLS = 14;
  const DEFAULT_START = { row: 4, col: 1 };
  const DEFAULT_GOAL = { row: 4, col: 12 };
  const DEFAULT_WALLS = [
    [0, 4], [0, 9],
    [1, 4],
    [2, 4], [2, 9],
    [3, 4], [3, 9],
    [4, 4], [4, 5], [4, 6], [4, 8], [4, 9],
    [5, 4],
    [6, 9],
    [7, 4],
    [8, 4], [8, 9]
  ];

  const HEURISTICS = {
    manhattan: {
      label: "曼哈顿距离",
      note: "四方向移动时不高估真实距离，可以保证最优路径。",
      calculate: (a, b) => Math.abs(a.row - b.row) + Math.abs(a.col - b.col)
    },
    euclidean: {
      label: "欧氏距离",
      note: "直线距离同样可采纳，但在四方向网格中通常比曼哈顿距离更保守。",
      calculate: (a, b) => Math.hypot(a.row - b.row, a.col - b.col)
    },
    zero: {
      label: "h = 0",
      note: "没有方向提示，A* 退化为 Dijkstra；单位权网格上与 BFS 很接近。",
      calculate: () => 0
    },
    weighted: {
      label: "加权 1.2×h",
      note: "更积极地朝终点搜索，往往扩展更少，但不再保证最短路径。",
      calculate: (a, b) => 1.2 * (Math.abs(a.row - b.row) + Math.abs(a.col - b.col))
    }
  };

  const elements = {
    grid: document.querySelector("#grid"),
    heuristic: document.querySelector("#heuristicSelect"),
    heuristicNote: document.querySelector("#heuristicNote"),
    step: document.querySelector("#stepButton"),
    auto: document.querySelector("#autoButton"),
    reset: document.querySelector("#resetButton"),
    random: document.querySelector("#randomButton"),
    expanded: document.querySelector("#expandedCount"),
    open: document.querySelector("#openCount"),
    score: document.querySelector("#currentScore"),
    pathLength: document.querySelector("#pathLength"),
    result: document.querySelector("#resultMessage"),
    editHint: document.querySelector("#editHint"),
    modeButtons: [...document.querySelectorAll("[data-mode]")]
  };

  let start = { ...DEFAULT_START };
  let goal = { ...DEFAULT_GOAL };
  let walls = new Set(DEFAULT_WALLS.map(([row, col]) => keyOf(row, col)));
  let openNodes;
  let closedNodes;
  let gScores;
  let parents;
  let currentKey;
  let finalPath;
  let status;
  let expandedCount;
  let insertionOrder;
  let autoTimer = null;
  let editMode = "wall";
  let pointerDown = false;
  let wallPaintValue = true;
  const cells = new Map();

  function keyOf(row, col) {
    return `${row},${col}`;
  }

  function pointFromKey(key) {
    const [row, col] = key.split(",").map(Number);
    return { row, col };
  }

  function samePoint(a, b) {
    return a.row === b.row && a.col === b.col;
  }

  function heuristic(point) {
    return HEURISTICS[elements.heuristic.value].calculate(point, goal);
  }

  function formatScore(value) {
    if (!Number.isFinite(value)) return "—";
    return Number.isInteger(value) ? String(value) : value.toFixed(1);
  }

  function makeNode(point, g, previousOrder) {
    const h = heuristic(point);
    return {
      ...point,
      g,
      h,
      f: g + h,
      order: previousOrder ?? insertionOrder++
    };
  }

  function stopAuto() {
    if (autoTimer !== null) {
      window.clearInterval(autoTimer);
      autoTimer = null;
    }
    elements.auto.textContent = "自动播放";
    elements.auto.classList.remove("is-running");
  }

  function resetSearch(message) {
    stopAuto();
    openNodes = new Map();
    closedNodes = new Set();
    gScores = new Map();
    parents = new Map();
    currentKey = null;
    finalPath = [];
    status = "ready";
    expandedCount = 0;
    insertionOrder = 0;

    const startKey = keyOf(start.row, start.col);
    gScores.set(startKey, 0);
    openNodes.set(startKey, makeNode(start, 0));
    render(message || "点击“单步”，观察 A* 每次如何选择 f 最小的节点。");
  }

  function bestOpenNode() {
    let best = null;
    for (const [key, node] of openNodes) {
      if (
        best === null ||
        node.f < best.node.f ||
        (node.f === best.node.f && node.h < best.node.h) ||
        (node.f === best.node.f && node.h === best.node.h && node.order < best.node.order)
      ) {
        best = { key, node };
      }
    }
    return best;
  }

  function neighborsOf(point) {
    return [
      { row: point.row - 1, col: point.col },
      { row: point.row + 1, col: point.col },
      { row: point.row, col: point.col - 1 },
      { row: point.row, col: point.col + 1 }
    ].filter(({ row, col }) => (
      row >= 0 && row < ROWS && col >= 0 && col < COLS && !walls.has(keyOf(row, col))
    ));
  }

  function reconstructPath(endKey) {
    const path = [];
    let cursor = endKey;
    while (cursor) {
      path.push(cursor);
      cursor = parents.get(cursor);
    }
    return path.reverse();
  }

  function stepSearch() {
    if (status === "success" || status === "failure") return status;
    status = "running";

    const best = bestOpenNode();
    if (!best) {
      status = "failure";
      currentKey = null;
      stopAuto();
      render("开放列表已经为空：当前地图不存在可达路径。");
      return status;
    }

    const { key, node } = best;
    currentKey = key;
    openNodes.delete(key);
    closedNodes.add(key);
    expandedCount += 1;

    if (samePoint(node, goal)) {
      finalPath = reconstructPath(key);
      status = "success";
      stopAuto();
      const qualification = elements.heuristic.value === "weighted"
        ? "找到一条路径；加权启发式不保证它一定最短。"
        : "找到最短路径。";
      render(`${qualification} 路径长度 ${finalPath.length - 1}，共扩展 ${expandedCount} 个节点。`);
      return status;
    }

    for (const neighbor of neighborsOf(node)) {
      const neighborKey = keyOf(neighbor.row, neighbor.col);
      const tentativeG = node.g + 1;
      const knownG = gScores.get(neighborKey) ?? Number.POSITIVE_INFINITY;
      if (tentativeG >= knownG) continue;

      parents.set(neighborKey, key);
      gScores.set(neighborKey, tentativeG);

      if (closedNodes.has(neighborKey)) {
        closedNodes.delete(neighborKey);
      }

      const previous = openNodes.get(neighborKey);
      openNodes.set(neighborKey, makeNode(neighbor, tentativeG, previous?.order));
    }

    render("正在搜索：蓝色浅格是开放列表；带数字的灰白格是已经展开的节点，数字为 f = g + h。");
    return status;
  }

  function runAutomatically() {
    if (autoTimer !== null) {
      stopAuto();
      return;
    }
    if (status === "success" || status === "failure") resetSearch();
    elements.auto.textContent = "暂停";
    elements.auto.classList.add("is-running");
    autoTimer = window.setInterval(() => {
      const nextStatus = stepSearch();
      if (nextStatus === "success" || nextStatus === "failure") stopAuto();
    }, 85);
  }

  function createGrid() {
    const fragment = document.createDocumentFragment();
    for (let row = 0; row < ROWS; row += 1) {
      for (let col = 0; col < COLS; col += 1) {
        const key = keyOf(row, col);
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "grid-cell";
        cell.dataset.row = String(row);
        cell.dataset.col = String(col);
        cell.setAttribute("role", "gridcell");
        fragment.appendChild(cell);
        cells.set(key, cell);
      }
    }
    elements.grid.appendChild(fragment);
  }

  function cellDescription(point, key) {
    const expandedCost = closedNodes.has(key)
      ? formatScore(gScores.get(key) + heuristic(point))
      : null;
    if (samePoint(point, start)) return `第 ${point.row + 1} 行第 ${point.col + 1} 列，起点${expandedCost ? `，已展开，f=${expandedCost}` : ""}`;
    if (samePoint(point, goal)) return `第 ${point.row + 1} 行第 ${point.col + 1} 列，终点${expandedCost ? `，已展开，f=${expandedCost}` : ""}`;
    if (walls.has(key)) return `第 ${point.row + 1} 行第 ${point.col + 1} 列，墙`;
    if (finalPath.includes(key)) return `第 ${point.row + 1} 行第 ${point.col + 1} 列，最终路径，f=${expandedCost}`;
    if (openNodes.has(key)) return `第 ${point.row + 1} 行第 ${point.col + 1} 列，开放列表，尚未展开`;
    if (closedNodes.has(key)) return `第 ${point.row + 1} 行第 ${point.col + 1} 列，已展开，f=${expandedCost}`;
    return `第 ${point.row + 1} 行第 ${point.col + 1} 列，空地`;
  }

  function render(message) {
    const pathSet = new Set(finalPath);
    for (const [key, cell] of cells) {
      const point = pointFromKey(key);
      const isStart = samePoint(point, start);
      const isGoal = samePoint(point, goal);
      cell.className = "grid-cell";
      cell.textContent = "";
      delete cell.dataset.cost;

      if (walls.has(key)) cell.classList.add("cell-wall");
      if (closedNodes.has(key)) cell.classList.add("cell-closed");
      if (openNodes.has(key)) cell.classList.add("cell-open");
      if (pathSet.has(key)) cell.classList.add("cell-path");
      if (key === currentKey) cell.classList.add("cell-current");

      if (closedNodes.has(key)) {
        cell.dataset.cost = formatScore(gScores.get(key) + heuristic(point));
      }
      if (isStart) {
        cell.classList.add("cell-start");
        cell.textContent = "S";
      }
      if (isGoal) {
        cell.classList.add("cell-goal");
        cell.textContent = "G";
      }
      cell.setAttribute("aria-label", cellDescription(point, key));
    }

    elements.expanded.textContent = String(expandedCount);
    elements.open.textContent = String(openNodes.size);
    const current = currentKey ? pointFromKey(currentKey) : null;
    const currentG = currentKey ? gScores.get(currentKey) : null;
    const currentH = current ? heuristic(current) : null;
    elements.score.textContent = current
      ? `${formatScore(currentG + currentH)} (${formatScore(currentG)} + ${formatScore(currentH)})`
      : "—";
    elements.pathLength.textContent = finalPath.length ? String(finalPath.length - 1) : "—";
    elements.heuristicNote.textContent = `${HEURISTICS[elements.heuristic.value].label}：${HEURISTICS[elements.heuristic.value].note}`;

    if (message) elements.result.textContent = message;
    elements.result.classList.toggle("success", status === "success");
    elements.result.classList.toggle("failure", status === "failure");
  }

  function isReachable(candidateWalls) {
    const queue = [{ ...start }];
    const seen = new Set([keyOf(start.row, start.col)]);
    for (let index = 0; index < queue.length; index += 1) {
      const point = queue[index];
      if (samePoint(point, goal)) return true;
      const candidates = [
        { row: point.row - 1, col: point.col },
        { row: point.row + 1, col: point.col },
        { row: point.row, col: point.col - 1 },
        { row: point.row, col: point.col + 1 }
      ];
      for (const next of candidates) {
        const nextKey = keyOf(next.row, next.col);
        if (
          next.row < 0 || next.row >= ROWS || next.col < 0 || next.col >= COLS ||
          candidateWalls.has(nextKey) || seen.has(nextKey)
        ) continue;
        seen.add(nextKey);
        queue.push(next);
      }
    }
    return false;
  }

  function randomizeMap() {
    stopAuto();
    const startKey = keyOf(start.row, start.col);
    const goalKey = keyOf(goal.row, goal.col);
    let candidate = new Set();

    for (let attempt = 0; attempt < 150; attempt += 1) {
      candidate = new Set();
      for (let row = 0; row < ROWS; row += 1) {
        for (let col = 0; col < COLS; col += 1) {
          const key = keyOf(row, col);
          if (key !== startKey && key !== goalKey && Math.random() < 0.23) candidate.add(key);
        }
      }
      if (isReachable(candidate)) break;
    }

    walls = candidate;
    resetSearch("已生成一张保证起点与终点连通的随机地图。");
  }

  function applyEdit(row, col, drag = false) {
    const point = { row, col };
    const key = keyOf(row, col);
    if (editMode === "wall") {
      if (samePoint(point, start) || samePoint(point, goal)) return;
      if (drag) {
        if (wallPaintValue) walls.add(key);
        else walls.delete(key);
      } else if (walls.has(key)) walls.delete(key);
      else walls.add(key);
      resetSearch("地图已修改；搜索状态已经重置。");
      return;
    }

    walls.delete(key);
    if (editMode === "start" && !samePoint(point, goal)) {
      start = point;
      resetSearch("起点已移动；搜索状态已经重置。");
    }
    if (editMode === "goal" && !samePoint(point, start)) {
      goal = point;
      resetSearch("终点已移动；搜索状态已经重置。");
    }
  }

  function setEditMode(mode) {
    editMode = mode;
    elements.modeButtons.forEach(button => button.classList.toggle("active", button.dataset.mode === mode));
    const hints = {
      wall: "点击或拖动网格以添加、擦除墙体。",
      start: "点击一个非终点格，把它设为新的起点。",
      goal: "点击一个非起点格，把它设为新的终点。"
    };
    elements.editHint.textContent = hints[mode];
  }

  function runToEnd(limit = ROWS * COLS * 8) {
    if (status === "success" || status === "failure") resetSearch();
    let steps = 0;
    while (status !== "success" && status !== "failure" && steps < limit) {
      stepSearch();
      steps += 1;
    }
    return getState();
  }

  function getState() {
    return {
      status,
      heuristic: elements.heuristic.value,
      expanded: expandedCount,
      open: openNodes.size,
      pathLength: finalPath.length ? finalPath.length - 1 : null,
      start: { ...start },
      goal: { ...goal },
      walls: [...walls]
    };
  }

  elements.step.addEventListener("click", stepSearch);
  elements.auto.addEventListener("click", runAutomatically);
  elements.reset.addEventListener("click", () => resetSearch("搜索已重置，地图保持不变。"));
  elements.random.addEventListener("click", randomizeMap);
  elements.heuristic.addEventListener("change", () => resetSearch("启发式函数已切换；请重新运行以便公平比较。"));
  elements.modeButtons.forEach(button => button.addEventListener("click", () => setEditMode(button.dataset.mode)));

  elements.grid.addEventListener("pointerdown", event => {
    const cell = event.target.closest(".grid-cell");
    if (!cell) return;
    pointerDown = true;
    const row = Number(cell.dataset.row);
    const col = Number(cell.dataset.col);
    wallPaintValue = !walls.has(keyOf(row, col));
    applyEdit(row, col, editMode === "wall");
  });

  elements.grid.addEventListener("pointerover", event => {
    if (!pointerDown || editMode !== "wall") return;
    const cell = event.target.closest(".grid-cell");
    if (!cell) return;
    applyEdit(Number(cell.dataset.row), Number(cell.dataset.col), true);
  });

  window.addEventListener("pointerup", () => { pointerDown = false; });
  window.addEventListener("keydown", event => {
    if (event.target.matches("select, button")) return;
    if (event.key === " ") {
      event.preventDefault();
      stepSearch();
    }
    if (event.key.toLowerCase() === "r") resetSearch("搜索已重置，地图保持不变。");
  });

  createGrid();
  resetSearch();

  window.astarLab = {
    getState,
    step: stepSearch,
    runToEnd,
    reset: resetSearch,
    setHeuristic(name) {
      if (!HEURISTICS[name]) throw new Error(`未知启发式函数：${name}`);
      elements.heuristic.value = name;
      resetSearch();
      return getState();
    },
    randomize: randomizeMap
  };
})();
