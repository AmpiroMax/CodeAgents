// Pac-Man — browser game, no dependencies
// Open index.html in a browser to play.

(function () {
  "use strict";

  /* ─── constants ─── */
  var TILE = 24;
  var COLS = 19;
  var ROWS = 21;
  var W = COLS * TILE;
  var H = ROWS * TILE;
  var FPS = 60;
  var DOT_SCORE = 10;
  var POWER_SCORE = 50;
  var GHOST_SCORE = 200;
  var FRIGHT_DURATION = 8000; // ms
  var PAC_SPEED = 2; // px per frame
  var GHOST_SPEED = 1.5;
  var FRIGHT_SPEED = 1;

  /* ─── tile types ─── */
  var EMPTY = 0;
  var WALL = 1;
  var DOT = 2;
  var POWER = 3;
  var GHOUSE = 4; // ghost house (ghosts start here)

  /* ─── map: 1=wall, 2=dot, 3=power, 4=ghost house, 0=empty ─── */
  var MAP = [
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,2,2,2,2,2,2,2,2,1,2,2,2,2,2,2,2,2,1],
    [1,3,1,1,2,1,1,1,2,1,2,1,1,1,2,1,1,3,1],
    [1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1],
    [1,2,1,1,2,1,2,1,1,1,1,1,2,1,2,1,1,2,1],
    [1,2,2,2,2,1,2,2,2,1,2,2,2,1,2,2,2,2,1],
    [1,1,1,1,2,1,1,1,0,1,0,1,1,1,2,1,1,1,1],
    [0,0,0,1,2,1,0,0,0,0,0,0,0,1,2,1,0,0,0],
    [1,1,1,1,2,1,0,1,1,4,1,1,0,1,2,1,1,1,1],
    [0,0,0,0,2,0,0,1,4,4,4,1,0,0,2,0,0,0,0],
    [1,1,1,1,2,1,0,1,1,1,1,1,0,1,2,1,1,1,1],
    [0,0,0,1,2,1,0,0,0,0,0,0,0,1,2,1,0,0,0],
    [1,1,1,1,2,1,0,1,1,1,1,1,0,1,2,1,1,1,1],
    [1,2,2,2,2,2,2,2,2,1,2,2,2,2,2,2,2,2,1],
    [1,2,1,1,2,1,1,1,2,1,2,1,1,1,2,1,1,2,1],
    [1,3,2,1,2,2,2,2,2,0,2,2,2,2,2,1,2,3,1],
    [1,1,2,1,2,1,2,1,1,1,1,1,2,1,2,1,2,1,1],
    [1,2,2,2,2,1,2,2,2,1,2,2,2,1,2,2,2,2,1],
    [1,2,1,1,1,1,1,1,2,1,2,1,1,1,1,1,1,2,1],
    [1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
  ];

  /* ─── directions ─── */
  var UP = { x: 0, y: -1 };
  var DOWN = { x: 0, y: 1 };
  var LEFT = { x: -1, y: 0 };
  var RIGHT = { x: 1, y: 0 };
  var DIRS = [UP, DOWN, LEFT, RIGHT];

  /* ─── canvas setup ─── */
  var canvas, ctx;
  var map, dotsLeft, score, lives, level;
  var pac, ghosts;
  var state; // 'playing', 'won', 'lost', 'ready'
  var frightTimer = 0;
  var animFrame = 0;

  /* ─── helpers ─── */
  function deepCopy(arr) {
    return arr.map(function (r) { return r.slice(); });
  }

  function tileAt(r, c) {
    if (r < 0 || r >= ROWS || c < 0 || c >= COLS) return WALL;
    return map[r][c];
  }

  function isWalkable(r, c, allowHouse) {
    var t = tileAt(r, c);
    if (t === WALL) return false;
    if (t === GHOUSE && !allowHouse) return false;
    return true;
  }

  function canMove(entity, dir, allowHouse) {
    var nextR = Math.round(entity.y / TILE) + dir.y;
    var nextC = Math.round(entity.x / TILE) + dir.x;
    return isWalkable(nextR, nextC, allowHouse);
  }

  function alignToTile(val) {
    return Math.round(val / TILE) * TILE;
  }

  function atTileCenter(entity) {
    return entity.x % TILE === 0 && entity.y % TILE === 0;
  }

  function tileCol(entity) { return Math.round(entity.x / TILE); }
  function tileRow(entity) { return Math.round(entity.y / TILE); }

  /* ─── Pac-Man ─── */
  function createPac() {
    return {
      x: TILE * 9,
      y: TILE * 15,
      dir: LEFT,
      nextDir: LEFT,
      mouthOpen: 0,
      mouthDir: 1,
    };
  }

  function movePac() {
    var p = pac;
    // try to change direction at tile center
    if (atTileCenter(p)) {
      if (canMove(p, p.nextDir, false)) {
        p.dir = p.nextDir;
      }
      if (!canMove(p, p.dir, false)) {
        return; // stop
      }
    }
    p.x += p.dir.x * PAC_SPEED;
    p.y += p.dir.y * PAC_SPEED;
    // wrap
    if (p.x < -TILE) p.x = W;
    if (p.x > W) p.x = -TILE;

    // eat
    var tc = tileCol(p);
    var tr = tileRow(p);
    if (tc >= 0 && tc < COLS && tr >= 0 && tr < ROWS) {
      if (map[tr][tc] === DOT) {
        map[tr][tc] = EMPTY;
        score += DOT_SCORE;
        dotsLeft--;
      } else if (map[tr][tc] === POWER) {
        map[tr][tc] = EMPTY;
        score += POWER_SCORE;
        dotsLeft--;
        frightenGhosts();
      }
    }
  }

  /* ─── ghosts ─── */
  var GHOST_COLORS = ["#ff0000", "#ffb8ff", "#00ffff", "#ffb852"];
  var GHOST_NAMES = ["Blinky", "Pinky", "Inky", "Clyde"];

  function createGhosts() {
    return [
      { name: "Blinky", color: GHOST_COLORS[0], x: TILE * 9, y: TILE * 8, dir: LEFT, mode: "chase", inHouse: false },
      { name: "Pinky", color: GHOST_COLORS[1], x: TILE * 9, y: TILE * 9, dir: UP, mode: "chase", inHouse: true },
      { name: "Inky", color: GHOST_COLORS[2], x: TILE * 8, y: TILE * 9, dir: UP, mode: "chase", inHouse: true },
      { name: "Clyde", color: GHOST_COLORS[3], x: TILE * 10, y: TILE * 9, dir: UP, mode: "chase", inHouse: true },
    ];
  }

  function frightenGhosts() {
    frightTimer = FRIGHT_DURATION;
    for (var i = 0; i < ghosts.length; i++) {
      if (!ghosts[i].inHouse) {
        ghosts[i].mode = "frightened";
        // reverse direction
        ghosts[i].dir = { x: -ghosts[i].dir.x, y: -ghosts[i].dir.y };
      }
    }
  }

  function getTarget(g) {
    var pc = tileCol(pac);
    var pr = tileRow(pac);
    switch (g.name) {
      case "Blinky": // chase Pac directly
        return { x: pc, y: pr };
      case "Pinky": // target 4 tiles ahead of Pac
        return { x: pc + pac.dir.x * 4, y: pr + pac.dir.y * 4 };
      case "Inky": // random-ish
        return { x: Math.floor(Math.random() * COLS), y: Math.floor(Math.random() * ROWS) };
      case "Clyde": // chase when far, scatter when close
        var dist = Math.abs(tileCol(g) - pc) + Math.abs(tileRow(g) - pr);
        if (dist < 8) return { x: 0, y: ROWS - 1 }; // corner
        return { x: pc, y: pr };
      default:
        return { x: pc, y: pr };
    }
  }

  function pickDirection(g, target) {
    var gc = tileCol(g);
    var gr = tileRow(g);
    var bestDir = g.dir;
    var bestDist = Infinity;
    var opposite = { x: -g.dir.x, y: -g.dir.y };

    for (var i = 0; i < DIRS.length; i++) {
      var d = DIRS[i];
      // ghosts can't reverse
      if (d.x === opposite.x && d.y === opposite.y) continue;
      if (!canMove(g, d, true)) continue;
      var nc = gc + d.x;
      var nr = gr + d.y;
      var dist = (nc - target.x) * (nc - target.x) + (nr - target.y) * (nr - target.y);
      if (dist < bestDist) {
        bestDist = dist;
        bestDir = d;
      }
    }
    return bestDir;
  }

  function moveGhost(g) {
    if (g.inHouse) {
      // leave house when ready
      g.y -= 0.5;
      if (g.y <= TILE * 8) {
        g.y = TILE * 8;
        g.x = TILE * 9;
        g.inHouse = false;
        g.dir = UP;
      }
      return;
    }

    var spd = g.mode === "frightened" ? FRIGHT_SPEED : GHOST_SPEED;

    if (atTileCenter(g)) {
      if (g.mode === "frightened") {
        // random valid direction
        var valid = [];
        var opposite = { x: -g.dir.x, y: -g.dir.y };
        for (var i = 0; i < DIRS.length; i++) {
          if (DIRS[i].x === opposite.x && DIRS[i].y === opposite.y) continue;
          if (canMove(g, DIRS[i], true)) valid.push(DIRS[i]);
        }
        if (valid.length > 0) {
          g.dir = valid[Math.floor(Math.random() * valid.length)];
        }
      } else {
        var target = getTarget(g);
        g.dir = pickDirection(g, target);
      }
    }

    g.x += g.dir.x * spd;
    g.y += g.dir.y * spd;
    // wrap
    if (g.x < -TILE) g.x = W;
    if (g.x > W) g.x = -TILE;
  }

  function checkCollisions() {
    for (var i = 0; i < ghosts.length; i++) {
      var g = ghosts[i];
      if (g.inHouse) continue;
      var dx = pac.x - g.x;
      var dy = pac.y - g.y;
      var dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < TILE * 0.8) {
        if (g.mode === "frightened") {
          // eat ghost
          score += GHOST_SCORE;
          g.x = TILE * 9;
          g.y = TILE * 9;
          g.inHouse = true;
          g.mode = "chase";
        } else {
          // pac dies
          lives--;
          if (lives <= 0) {
            state = "lost";
          } else {
            resetPositions();
          }
        }
      }
    }
  }

  /* ─── drawing ─── */
  function drawMap() {
    for (var r = 0; r < ROWS; r++) {
      for (var c = 0; c < COLS; c++) {
        var t = map[r][c];
        var x = c * TILE;
        var y = r * TILE;
        if (t === WALL) {
          ctx.fillStyle = "#1a1aff";
          ctx.fillRect(x, y, TILE, TILE);
          // inner border
          ctx.fillStyle = "#0000aa";
          ctx.fillRect(x + 2, y + 2, TILE - 4, TILE - 4);
        } else if (t === DOT) {
          ctx.fillStyle = "#ffb8ae";
          ctx.beginPath();
          ctx.arc(x + TILE / 2, y + TILE / 2, 3, 0, Math.PI * 2);
          ctx.fill();
        } else if (t === POWER) {
          ctx.fillStyle = "#ffb8ae";
          var pulse = Math.sin(animFrame * 0.1) * 3 + 6;
          ctx.beginPath();
          ctx.arc(x + TILE / 2, y + TILE / 2, pulse, 0, Math.PI * 2);
          ctx.fill();
        } else if (t === GHOUSE) {
          ctx.fillStyle = "#222";
          ctx.fillRect(x, y, TILE, TILE);
        }
      }
    }
  }

  function drawPac() {
    var cx = pac.x + TILE / 2;
    var cy = pac.y + TILE / 2;
    var r = TILE / 2 - 2;

    // mouth animation
    pac.mouthOpen += 0.15 * pac.mouthDir;
    if (pac.mouthOpen > 0.8) pac.mouthDir = -1;
    if (pac.mouthOpen < 0.05) pac.mouthDir = 1;

    var angle = 0;
    if (pac.dir === RIGHT) angle = 0;
    else if (pac.dir === DOWN) angle = Math.PI / 2;
    else if (pac.dir === LEFT) angle = Math.PI;
    else if (pac.dir === UP) angle = -Math.PI / 2;

    ctx.fillStyle = "#ffff00";
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, angle + pac.mouthOpen * Math.PI / 3, angle + (2 - pac.mouthOpen) * Math.PI / 3);
    ctx.closePath();
    ctx.fill();
  }

  function drawGhost(g) {
    var cx = g.x + TILE / 2;
    var cy = g.y + TILE / 2;
    var r = TILE / 2 - 2;

    if (g.mode === "frightened") {
      ctx.fillStyle = "#2121ff";
      // flash white when time is running out
      if (frightTimer < 2000 && Math.floor(animFrame / 8) % 2 === 0) {
        ctx.fillStyle = "#ffffff";
      }
    } else {
      ctx.fillStyle = g.color;
    }

    // body
    ctx.beginPath();
    ctx.arc(cx, cy - 2, r, Math.PI, 0, false);
    ctx.lineTo(cx + r, cy + r);
    // feet
    var feet = 3;
    var step = (r * 2) / feet;
    for (var i = feet; i > 0; i--) {
      var fx = cx + r - i * step;
      var fy = cy + r + (i % 2 === 0 ? -4 : 0);
      ctx.lineTo(fx, fy);
    }
    ctx.lineTo(cx - r, cy + r);
    ctx.closePath();
    ctx.fill();

    // eyes
    if (g.mode !== "frightened") {
      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(cx - 4, cy - 4, 4, 0, Math.PI * 2);
      ctx.arc(cx + 4, cy - 4, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#000";
      ctx.beginPath();
      ctx.arc(cx - 3 + g.dir.x * 2, cy - 4 + g.dir.y * 2, 2, 0, Math.PI * 2);
      ctx.arc(cx + 5 + g.dir.x * 2, cy - 4 + g.dir.y * 2, 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      // frightened face
      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(cx - 4, cy - 2, 2, 0, Math.PI * 2);
      ctx.arc(cx + 4, cy - 2, 2, 0, Math.PI * 2);
      ctx.fill();
      // wavy mouth
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - 6, cy + 4);
      for (var j = 0; j < 6; j++) {
        ctx.lineTo(cx - 6 + j * 2.4, cy + 4 + (j % 2 === 0 ? -2 : 2));
      }
      ctx.stroke();
    }
  }

  function drawHUD() {
    ctx.fillStyle = "#fff";
    ctx.font = "16px monospace";
    ctx.fillText("Score: " + score, 10, 20);
    ctx.fillText("Lives: " + lives, 10, 40);
    ctx.fillText("Dots: " + dotsLeft, 10, 60);

    // lives display
    for (var i = 0; i < lives - 1; i++) {
      ctx.fillStyle = "#ffff00";
      ctx.beginPath();
      var lx = W - 30 - i * 25;
      var ly = 25;
      ctx.moveTo(lx, ly);
      ctx.arc(lx, ly, 8, 0.2 * Math.PI, 1.8 * Math.PI);
      ctx.closePath();
      ctx.fill();
    }
  }

  function drawOverlay(text, sub) {
    ctx.fillStyle = "rgba(0,0,0,0.7)";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#ffff00";
    ctx.font = "bold 36px monospace";
    ctx.textAlign = "center";
    ctx.fillText(text, W / 2, H / 2 - 20);
    ctx.fillStyle = "#fff";
    ctx.font = "18px monospace";
    ctx.fillText(sub, W / 2, H / 2 + 20);
    ctx.textAlign = "left";
  }

  /* ─── game init / reset ─── */
  function countDots() {
    var n = 0;
    for (var r = 0; r < ROWS; r++)
      for (var c = 0; c < COLS; c++)
        if (map[r][c] === DOT || map[r][c] === POWER) n++;
    return n;
  }

  function resetPositions() {
    pac = createPac();
    ghosts = createGhosts();
    frightTimer = 0;
  }

  function initGame() {
    map = deepCopy(MAP);
    dotsLeft = countDots();
    score = 0;
    lives = 3;
    level = 1;
    state = "ready";
    resetPositions();
  }

  function resetLevel() {
    map = deepCopy(MAP);
    dotsLeft = countDots();
    resetPositions();
  }

  /* ─── main loop ─── */
  function update() {
    animFrame++;

    if (state !== "playing") return;

    movePac();

    // fright timer
    if (frightTimer > 0) {
      frightTimer -= 1000 / FPS;
      if (frightTimer <= 0) {
        for (var i = 0; i < ghosts.length; i++) {
          if (ghosts[i].mode === "frightened") {
            ghosts[i].mode = "chase";
          }
        }
      }
    }

    for (var j = 0; j < ghosts.length; j++) {
      moveGhost(ghosts[j]);
    }

    checkCollisions();

    // win check
    if (dotsLeft <= 0) {
      state = "won";
    }
  }

  function draw() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, W, H);

    drawMap();

    if (state === "ready") {
      drawPac();
      for (var i = 0; i < ghosts.length; i++) drawGhost(ghosts[i]);
      drawHUD();
      drawOverlay("PAC-MAN", "Press ENTER to start");
      return;
    }

    drawPac();
    for (var k = 0; k < ghosts.length; k++) drawGhost(ghosts[k]);
    drawHUD();

    if (state === "won") {
      drawOverlay("YOU WIN!", "Score: " + score + "  |  Press ENTER to restart");
    } else if (state === "lost") {
      drawOverlay("GAME OVER", "Score: " + score + "  |  Press ENTER to restart");
    }
  }

  function gameLoop() {
    update();
    draw();
  }

  /* ─── input ─── */
  function handleKey(e) {
    var key = e.key;
    if (key === "ArrowUp" || key === "w" || key === "W") { pac.nextDir = UP; e.preventDefault(); }
    else if (key === "ArrowDown" || key === "s" || key === "S") { pac.nextDir = DOWN; e.preventDefault(); }
    else if (key === "ArrowLeft" || key === "a" || key === "A") { pac.nextDir = LEFT; e.preventDefault(); }
    else if (key === "ArrowRight" || key === "d" || key === "D") { pac.nextDir = RIGHT; e.preventDefault(); }
    else if (key === "Enter") {
      e.preventDefault();
      if (state === "ready") {
        state = "playing";
      } else if (state === "won" || state === "lost") {
        initGame();
        state = "playing";
      }
    }
    else if (key === "r" || key === "R") {
      initGame();
      state = "playing";
    }
  }

  /* ─── bootstrap ─── */
  function start() {
    canvas = document.getElementById("gameCanvas");
    ctx = canvas.getContext("2d");
    canvas.width = W;
    canvas.height = H;

    document.addEventListener("keydown", handleKey);

    initGame();
    setInterval(gameLoop, 1000 / FPS);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
