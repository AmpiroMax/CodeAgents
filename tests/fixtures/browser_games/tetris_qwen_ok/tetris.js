/* ===== Тетрис — чистый JS, без зависимостей ===== */
(function () {
  "use strict";

  /* ---------- константы ---------- */
  const COLS = 10, ROWS = 20, CELL = 30;
  const COLORS = [null, "#00f0f0", "#f0f000", "#a000f0", "#00f000", "#f00000", "#0000f0", "#f0a000"];
  const SHAPES = [
    null,
    [[0,0,0,0],[1,1,1,1],[0,0,0,0],[0,0,0,0]], // I
    [[2,2],[2,2]],                                  // O
    [[0,3,0],[3,3,3],[0,0,0]],                     // T
    [[0,4,4],[4,4,0],[0,0,0]],                     // S
    [[5,5,0],[0,5,5],[0,0,0]],                     // Z
    [[6,0,0],[6,6,6],[0,0,0]],                     // J
    [[0,0,7],[7,7,7],[0,0,0]],                     // L
  ];

  /* ---------- DOM ---------- */
  const cvs  = document.getElementById("board");
  const ctx  = cvs.getContext("2d");
  const nCvs = document.getElementById("nextCanvas");
  const nCtx = nCvs.getContext("2d");
  const $score = document.getElementById("score");
  const $level = document.getElementById("level");
  const $lines = document.getElementById("lines");
  const overlay   = document.getElementById("overlay");
  const oTitle    = document.getElementById("overlayTitle");
  const oText     = document.getElementById("overlayText");

  /* ---------- состояние ---------- */
  let board, cur, nxt, score, level, lines, gameOver, paused, dropInterval, lastDrop, animId;

  /* ---------- утилиты ---------- */
  function rotate(matrix) {
    const N = matrix.length;
    const out = [];
    for (let r = 0; r < N; r++) {
      out[r] = [];
      for (let c = 0; c < N; c++) out[r][c] = matrix[N - 1 - c][r];
    }
    return out;
  }

  function collides(b, shape, ro, co) {
    for (let r = 0; r < shape.length; r++)
      for (let c = 0; c < shape[r].length; c++)
        if (shape[r][c]) {
          const nr = ro + r, nc = co + c;
          if (nc < 0 || nc >= COLS || nr >= ROWS) return true;
          if (nr >= 0 && b[nr][nc]) return true;
        }
    return false;
  }

  function merge(b, shape, ro, co) {
    for (let r = 0; r < shape.length; r++)
      for (let c = 0; c < shape[r].length; c++)
        if (shape[r][c] && ro + r >= 0) b[ro + r][co + c] = shape[r][c];
  }

  function clearLines() {
    let cleared = 0;
    for (let r = ROWS - 1; r >= 0; r--) {
      if (board[r].every(v => v)) {
        board.splice(r, 1);
        board.unshift(new Array(COLS).fill(0));
        cleared++; r++;
      }
    }
    return cleared;
  }

  function randomType() { return 1 + (Math.random() * 7 | 0); }

  function spawn(type) {
    const s = SHAPES[type].map(r => [...r]);
    return { shape: s, r: 0, c: Math.floor((COLS - s[0].length) / 2), type };
  }

  /* ---------- отрисовка ---------- */
  function drawCell(g, x, y, colorIdx, alpha) {
    const col = COLORS[colorIdx];
    g.globalAlpha = alpha || 1;
    g.fillStyle = col;
    g.fillRect(x, y, CELL, CELL);
    g.fillStyle = "rgba(255,255,255,0.15)";
    g.fillRect(x, y, CELL, 2);
    g.fillRect(x, y, 2, CELL);
    g.fillStyle = "rgba(0,0,0,0.25)";
    g.fillRect(x + CELL - 2, y, 2, CELL);
    g.fillRect(x, y + CELL - 2, CELL, 2);
    g.globalAlpha = 1;
  }

  function drawBoard() {
    ctx.fillStyle = "#0a0a1a";
    ctx.fillRect(0, 0, cvs.width, cvs.height);
    /* сетка */
    ctx.strokeStyle = "#1a1a3a";
    for (let r = 0; r < ROWS; r++)
      for (let c = 0; c < COLS; c++)
        ctx.strokeRect(c * CELL, r * CELL, CELL, CELL);
    /* зафиксированные блоки */
    for (let r = 0; r < ROWS; r++)
      for (let c = 0; c < COLS; c++)
        if (board[r][c]) drawCell(ctx, c * CELL, r * CELL, board[r][c]);
    /* текущая фигура */
    if (cur) {
      for (let r = 0; r < cur.shape.length; r++)
        for (let c = 0; c < cur.shape[r].length; c++)
          if (cur.shape[r][c]) drawCell(ctx, (cur.c + c) * CELL, (cur.r + r) * CELL, cur.shape[r][c]);
    }
  }

  function drawNext() {
    nCtx.fillStyle = "#0a0a1a";
    nCtx.fillRect(0, 0, nCvs.width, nCvs.height);
    if (!nxt) return;
    const s = nxt.shape;
    const cell = 24;
    const ox = Math.floor((nCvs.width - s[0].length * cell) / 2);
    const oy = Math.floor((nCvs.height - s.length * cell) / 2);
    for (let r = 0; r < s.length; r++)
      for (let c = 0; c < s[r].length; c++)
        if (s[r][c]) {
          const col = COLORS[s[r][c]];
          nCtx.fillStyle = col;
          nCtx.fillRect(ox + c * cell, oy + r * cell, cell, cell);
          nCtx.fillStyle = "rgba(255,255,255,0.15)";
          nCtx.fillRect(ox + c * cell, oy + r * cell, cell, 2);
          nCtx.fillRect(ox + c * cell, oy + r * cell, 2, cell);
        }
  }

  function updateUI() {
    $score.textContent = score;
    $level.textContent = level;
    $lines.textContent = lines;
  }

  /* ---------- геймплей ---------- */
  function dropIntervalForLevel() { return Math.max(100, 800 - (level - 1) * 70); }

  function lock() {
    merge(board, cur.shape, cur.r, cur.c);
    const cleared = clearLines();
    if (cleared) {
      const pts = [0, 100, 300, 500, 800];
      score += (pts[cleared] || 800) * level;
      lines += cleared;
      level = Math.floor(lines / 10) + 1;
      dropInterval = dropIntervalForLevel();
    }
    updateUI();
    cur = spawn(nxt.type);
    nxt = spawn(randomType());
    drawNext();
    if (collides(board, cur.shape, cur.r, cur.c)) {
      gameOver = true;
      showOverlay("Game Over", "Нажмите Enter для рестарта");
    }
  }

  function moveDown() {
    if (!collides(board, cur.shape, cur.r + 1, cur.c)) cur.r++;
    else lock();
  }

  function moveLeft()  { if (!collides(board, cur.shape, cur.r, cur.c - 1)) cur.c--; }
  function moveRight() { if (!collides(board, cur.shape, cur.r, cur.c + 1)) cur.c++; }

  function rotateCur() {
    const rotated = rotate(cur.shape);
    /* простой wall-kick: пробуем сдвиги */
    const kicks = [[0,0],[0,-1],[0,1],[-1,0],[1,0],[0,-2],[0,2]];
    for (const [dr, dc] of kicks)
      if (!collides(board, rotated, cur.r + dr, cur.c + dc)) {
        cur.shape = rotated; cur.r += dr; cur.c += dc; return;
      }
  }

  function hardDrop() {
    while (!collides(board, cur.shape, cur.r + 1, cur.c)) { cur.r++; score += 2; }
    lock(); updateUI();
  }

  /* ---------- оверлей ---------- */
  function showOverlay(title, text) {
    oTitle.textContent = title;
    oText.textContent = text;
    overlay.style.display = "flex";
    overlay.style.width = cvs.width + "px";
    overlay.style.height = cvs.height + "px";
  }
  function hideOverlay() { overlay.style.display = "none"; }

  /* ---------- цикл ---------- */
  function loop(ts) {
    if (gameOver) { drawBoard(); return; }
    animId = requestAnimationFrame(loop);
    if (paused) return;
    if (ts - lastDrop > dropInterval) { moveDown(); drawBoard(); lastDrop = ts; }
  }

  /* ---------- старт / рестарт ---------- */
  function start() {
    board = Array.from({ length: ROWS }, () => new Array(COLS).fill(0));
    score = 0; level = 1; lines = 0;
    gameOver = false; paused = false;
    dropInterval = dropIntervalForLevel();
    cur = spawn(randomType());
    nxt = spawn(randomType());
    hideOverlay(); updateUI(); drawNext(); drawBoard();
    lastDrop = performance.now();
    if (animId) cancelAnimationFrame(animId);
    animId = requestAnimationFrame(loop);
  }

  /* ---------- управление ---------- */
  document.addEventListener("keydown", e => {
    if (gameOver) { if (e.key === "Enter") start(); return; }
    if (e.key === "p" || e.key === "P" || e.key === "з" || e.key === "З") {
      paused = !paused;
      if (paused) showOverlay("Пауза", "Нажмите P для продолжения");
      else hideOverlay();
      return;
    }
    if (paused) return;
    switch (e.key) {
      case "ArrowLeft":  e.preventDefault(); moveLeft();  break;
      case "ArrowRight": e.preventDefault(); moveRight(); break;
      case "ArrowDown":  e.preventDefault(); moveDown(); score += 1; updateUI(); break;
      case "ArrowUp":    e.preventDefault(); rotateCur(); break;
      case " ":          e.preventDefault(); hardDrop(); break;
    }
    drawBoard();
  });

  /* ---------- запуск ---------- */
  start();
})();
