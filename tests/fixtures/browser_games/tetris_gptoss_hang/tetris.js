// Tetris implementation in vanilla JavaScript
// No external libraries or build steps needed.
// Attach this script via <script src="tetris.js"></script>.

const COLS = 10;
const ROWS = 20;
const BLOCK_SIZE = 30; // pixel size of each block when drawn on canvas
const COLORS = ["#77B5FE", "#FF6666", "#00FF00", "#FFD700", "#8A2BE2", "#FF4500", "#C41E3A"]; // Colors for 7 tetrominoes

// Tetromino shapes, each shape is an array of rotation states
const SHAPES = [
  // I
  [[1,1,1,1]],
  // J
  [[[0,0,1],[1,1,1]],
   [[1,0],[1,0],[1,1]]],
  // L
  [[[1,0,0],[1,1,1]],
   [[1,1],[0,1],[0,1]]],
  // O (treated as one rotation)
  [[[1,1],[1,1]]],
  // S
  [[[0,1,1],[1,1,0]],
   [[1,0],[1,1],[0,1]]],
  // T
  [[[0,1,0],[1,1,1]],
   [[1,0],[1,1],[1,0]]],
  // Z
  [[[1,1,0],[0,1,1]],
   [[0,1],[1,1],[1,0]]] 
];

class Board {
  constructor() {
    this.grid = Array.from({ length: ROWS }, () => Array(COLS).fill(0));
  }

  isInside(x, y) { return x >= 0 && x < COLS && y >= 0; }
  isValid(pos, shape) {
    for (let i = 0; i < shape.length; i++) {
      for (let j = 0; j < shape[i].length; j++) {
        if (!shape[i][j]) continue;
        const x = pos.x + j;
        const y = pos.y + i;
        if (!this.isInside(x, y) || (y < ROWS && this.grid[y][x])) return false;
      }
    }
    return true;
  }

  place(shape, pos, colorIndex) {
    for (let i = 0; i < shape.length; i++) {
      for (let j = 0; j < shape[i].length; j++) {
        if (!shape[i][j]) continue;
        this.grid[pos.y + i][pos.x + j] = colorIndex + 1; // 0 is empty
      }
    }
  }

  clearLines() {
    let linesCleared = 0;
    for (let y = ROWS - 1; y >= 0; y--) {
      if (this.grid[y].every(cell => cell !== 0)) {
        this.grid.splice(y, 1);
        this.grid.unshift(Array(COLS).fill(0));
        linesCleared++;
        y++; // recheck same row due to shift
      }
    }
    return linesCleared;
  }
}

class Piece {
  constructor(shapeIndex, colorIndex) {
    this.shapeIndex = shapeIndex;
    this.rotations = SHAPES[shapeIndex];
    this.rotation = 0; // index into rotations
    this.color = COLORS[colorIndex];
    this.colorIndex = colorIndex;
    this.pos = { x: Math.floor(COLS / 2) - 1, y: 0 };
  }

  get shape() { return this.rotations[this.rotation]; }
  rotateCW() {
    this.rotation = (this.rotation + 1) % this.rotations.length;
  }
  rotateCCW() {
    this.rotation = (this.rotation - 1 + this.rotations.length) % this.rotations.length;
  }
}

// Main game class
class TetrisGame {
  constructor(canvas, previewCanvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.previewCanvas = previewCanvas;
    this.previewCtx = previewCanvas.getContext('2d');
    this.board = new Board();
    this.score = 0;
    this.level = 1;
    this.linesClearedTotal = 0;
    this.moveDownInterval = 1000; // ms, decreases with level
    this.isPaused = false;
    this.gameOverFlag = false;
    this.currentPiece = null;
    this.nextPiece = this.randomPiece();
    this.initControls();
    this.loopStartTime = Date.now();
    this.lastDrop = Date.now();
    this.draw();
  }

  randomPiece() {
    const idx = Math.floor(Math.random() * SHAPES.length);
    return new Piece(idx, idx % COLORS.length);
  }

  start() { this.spawnPiece(); }

  spawnPiece() {
    this.currentPiece = this.nextPiece;
    this.currentPiece.pos = { x: Math.floor(COLS / 2) - 1, y: 0 };
    if (!this.board.isValid(this.currentPiece.pos, this.currentPiece.shape)) {
      this.gameOver();
      return;
    }
    this.nextPiece = this.randomPiece();
  }

  move(dx, dy) {
    const newPos = { x: this.currentPiece.pos.x + dx, y: this.currentPiece.pos.y + dy };
    if (this.board.isValid(newPos, this.currentPiece.shape)) {
      this.currentPiece.pos = newPos;
    }
  }

  hardDrop() {
    while (true) {
      const newPos = { x: this.currentPiece.pos.x, y: this.currentPiece.pos.y + 1 };
      if (!this.board.isValid(newPos, this.currentPiece.shape)) break;
      this.currentPiece.pos = newPos;
    }
    this.lockPiece();
  }

  rotate() {
    const oldRot = this.currentPiece.rotation;
    this.currentPiece.rotateCW();
    if (!this.board.isValid(this.currentPiece.pos, this.currentPiece.shape)) {
      // wall kick attempt: try moving left/right
      if (this.board.isValid({ x: this.currentPiece.pos.x - 1, y: this.currentPiece.pos.y }, this.currentPiece.shape)) {
        this.currentPiece.pos.x -= 1;
      } else if (this.board.isValid({ x: this.currentPiece.pos.x + 1, y: this.currentPiece.pos.y }, this.currentPiece.shape)) {
        this.currentPiece.pos.x += 1;
      } else {
        // revert
        this.currentPiece.rotation = oldRot;
      }
    }
  }

  lockPiece() {
    this.board.place(this.currentPiece.shape, this.currentPiece.pos, this.currentPiece.colorIndex ?? 0);
    const linesCleared = this.board.clearLines();
    if (linesCleared > 0) {
      this.linesClearedTotal += linesCleared;
      this.score += linesCleared * 100; // simple scoring
      if (this.linesClearedTotal >= this.level * 10) this.levelUp();
    }
    this.spawnPiece();
  }

  levelUp() {
    this.level++;
    // Increase speed: reduce interval by 5% per level, min 200ms
    this.moveDownInterval = Math.max(200, this.moveDownInterval * 0.95);
  }

  pauseToggle() { this.isPaused = !this.isPaused; }

  gameOver() { this.gameOverFlag = true; }

  drawGrid() {
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        const val = this.board.grid[y][x];
        if (val) {
          this.ctx.fillStyle = COLORS[val - 1] || '#FFFFFF';
          this.ctx.fillRect(x * BLOCK_SIZE, y * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE);
        }
      }
    }
  }

  drawPiece(piece) {
    if (!piece) return;
    const shape = piece.shape;
    for (let i = 0; i < shape.length; i++) {
      for (let j = 0; j < shape[i].length; j++) {
        if (!shape[i][j]) continue;
        const x = (piece.pos.x + j) * BLOCK_SIZE;
        const y = (piece.pos.y + i) * BLOCK_SIZE;
        this.ctx.fillStyle = piece.color;
        this.ctx.fillRect(x, y, BLOCK_SIZE, BLOCK_SIZE);
      }
    }
  }

  drawPreview() {
    const ssz = 4; // preview grid size 4x4
    this.previewCtx.clearRect(0, 0, 4 * BLOCK_SIZE, 4 * BLOCK_SIZE);
    const shape = this.nextPiece.shape;
    for (let i = 0; i < shape.length; i++) {
      for (let j = 0; j < shape[i].length; j++) {
        if (!shape[i][j]) continue;
        this.previewCtx.fillStyle = this.nextPiece.color;
        this.previewCtx.fillRect(j * BLOCK_SIZE, i * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE);
      }
    }
  }

  drawHUD() {
    const hudX = COLS * BLOCK_SIZE + 20;
    this.ctx.font = "16px Arial";
    this.ctx.fillStyle = "black";
    this.ctx.fillText(`Score: ${this.score}`, hudX, 30);
    this.ctx.fillText(`Level: ${this.level}`, hudX, 50);
    if (this.isPaused) {
      this.ctx.font = "40px Arial";
      this.ctx.fillStyle = "rgba(0,0,0,0.5)";
      this.ctx.fillRect(hudX - 20, 100, 200, 60);
      this.ctx.fillStyle = "white";
      this.ctx.fillText("PAUSED", hudX + 40, 150);
    }
    if (this.gameOverFlag) {
      this.ctx.font = "32px Arial";
      this.ctx.fillStyle = "rgba(255,0,0,0.8)";
      this.ctx.fillRect(hudX - 20, 250, 200, 80);
      this.ctx.fillStyle = "white";
      this.ctx.fillText("GAME OVER", hudX + 30, 310);
    }
  }

  draw() {
    // clear entire canvas
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.drawGrid();
    this.drawPiece(this.currentPiece);
    this.drawPreview();
    this.drawHUD();
  }

  loop() {
    if (this.gameOverFlag) { this.draw(); return; }
    const now = Date.now();
    if (!this.isPaused && now - this.lastDrop >= this.moveDownInterval) {
      const newPos = { x: this.currentPiece.pos.x, y: this.currentPiece.pos.y + 1 };
      if (this.board.isValid(newPos, this.currentPiece.shape)) {
        this.currentPiece.pos = newPos;
      } else {
        this.lockPiece();
      }
      this.lastDrop = now;
    }
    this.draw();
    requestAnimationFrame(() => this.loop());
  }

  initControls() {
    document.addEventListener('keydown', e => {
      if (this.gameOverFlag && e.key === 'Enter') { this.restart(); return; }
      if (e.key === ' ') { e.preventDefault(); this.hardDrop(); return; }
      if (e.key === 'ArrowLeft') { e.preventDefault(); this.move(-1, 0); } else
      if (e.key === 'ArrowRight') { e.preventDefault(); this.move(1, 0); } else
      if (e.key === 'ArrowDown') { e.preventDefault(); this.move(0, 1); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); this.rotate(); }
      else if (e.key.toLowerCase() === 'p') { e.preventDefault(); this.pauseToggle(); };
    });
  }

  restart() {
    this.board = new Board();
    this.score = 0; this.level = 1; this.linesClearedTotal = 0;
    this.moveDownInterval = 1000; this.isPaused = false; this.gameOverFlag = false;
    this.currentPiece = null; this.nextPiece = this.randomPiece();
    this.spawnPiece();
  }
}

// Initialize after DOM ready
function setup() {
  const canvas = document.getElementById('gameCanvas');
  const previewCanvas = document.getElementById('previewCanvas');
  if (!canvas || !previewCanvas) { console.error("Canvases not found"); return; }
  canvas.width = COLS * BLOCK_SIZE;
  canvas.height = ROWS * BLOCK_SIZE;
  game = new TetrisGame(canvas, previewCanvas);
  game.start();
  game.loop();
}

window.addEventListener('load', setup);
