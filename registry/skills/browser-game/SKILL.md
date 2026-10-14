---
name: browser-game
description: Build a small browser game (Tetris, Pac-Man, Snake, Breakout…) with an HTML5 canvas and plain JavaScript, and check that it works without opening a browser.
---
# Browser canvas game

## Order of work (time is limited)
1. Write a playable version first: index.html plus the JS files, all of them, then
   `node --check` and `browser_check`. Keep planning short; the code is the plan.
2. Only then add node tests (below) and polish. A game that runs beats a test suite
   for a game that does not exist.
3. No helper scripts or generators (maze builders, asset tools): hand-write data such
   as the maze and check it with one `node -e` line.
4. When browser_check reports ok with `changed_after_keys: true` and no warnings,
   the game works: finish with the summary instead of rewriting it.

## Files (no build step, no frameworks, no CDN)
- `index.html` — a `<canvas id="game" width=… height=…>` and `<script src="game.js"></script>`.
- `game.js` — the game. If it grows past ~300 lines, split it: `logic.js` (pure rules,
  no DOM) + `game.js` (drawing, input, loop), loaded in that order. Smaller files mean
  smaller write_file calls and fewer broken JSON strings.
- Check it in a headless browser with `browser_check` (below). Never start a web server in
  the foreground; if the page needs one, use bash with `"background": true`.

## Structure
1. Constants first: grid/cell size, colors, speeds.
2. All state in one object made by `createState()`; restart = `state = createState()`.
3. Pure rule functions that only touch `state` — `canMove(state, piece, dx, dy)`,
   `clearLines(grid)`, `step(state, dtMs)` — so node can test them.
4. `draw(ctx, state)` only reads state. Draw the HUD (score, level, lives) with
   `ctx.fillText`, and "Game over — press R" when `state.over`.
5. Loop with a fixed timestep:
   ```js
   const STEP = 1000 / 60;
   let last = performance.now(), acc = 0;
   function frame(now) {
     acc += Math.min(now - last, 250); last = now;
     while (acc >= STEP) { step(state, STEP); acc -= STEP; }
     draw(ctx, state);
     requestAnimationFrame(frame);
   }
   requestAnimationFrame(frame);
   ```
   Grid games move on a timer inside `step`: `state.dropMs += dt; if (state.dropMs >= state.speed) { …; state.dropMs = 0; }`.
6. Input: one `keydown` listener using `e.key` (`ArrowLeft`, `ArrowUp`, `' '`, `p`, `r`);
   `e.preventDefault()` for arrows/space. Discrete actions on press (Tetris rotate/drop);
   for continuous movement (Pac-Man) store the wanted direction and apply it when legal.
   Pause with P, restart with R. Add listeners once, not on every restart.

## Self-check (do all of these before saying it works)
- `node --check game.js` (and logic.js) after every edit.
- Make the rules loadable in node — at the end of logic.js / game.js:
  ```js
  if (typeof module !== 'undefined') module.exports = { createState, canMove, clearLines, step };
  ```
  and guard DOM code with `if (typeof document !== 'undefined') { … }`.
- Write `test_logic.js` with `const assert = require('node:assert');` covering: walls
  block movement, a full row clears and rows above drop, rotation near a wall, eating a
  pellet adds score, collision with an enemy costs a life, game over triggers. Run
  `node test_logic.js` and fix until it passes.
- Re-read index.html: script names/order, canvas id and size match the JS.
- Last and mandatory: `browser_check {"target": "index.html"}`. It loads the page, presses
  Enter, Space and the arrows, and reports JS errors (file:line), freezes (infinite loops),
  a blank canvas and "Game Over" at load. `ok: false` means the game is broken, even if
  node tests pass: fix it and run browser_check again. Pass your game's keys if they
  differ (`"keys": "Enter p ArrowLeft"`) and look at the screenshots it saves.

## Pitfalls
- Check collision before moving or rotating; out of bounds counts as a collision.
- Clearing rows: scan bottom-up and re-check the same row index after shifting down.
- Pac-Man: maze as an array of strings (`#` wall, `.` pellet, `o` power pellet), typed
  by hand, every row the same length (check: `node -e "const m=require('./logic.js').MAZE;
  console.log(new Set(m.map(r=>r.length)))"`); start Pac-Man and the ghosts on open
  tiles; turn only at tile centres; ghosts pick a legal direction at each intersection.
- Use integer grid coordinates for logic and multiply by cell size only when drawing.
