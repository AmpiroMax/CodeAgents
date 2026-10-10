const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');

const TILE = 20;
const COLS = 21;
const ROWS = 23;

canvas.width = COLS * TILE;
canvas.height = ROWS * TILE;

// Simple maze (1 = wall, 0 = path)
const MAZE = [
  // 21 rows example, each row 21 elements
  // This is a minimal Pac-Man style maze
  "111111111111111111111",
  "100000000000000000001",
  "101111011111111111001",
  "101000010000000010001",
  "101011010111010010101",
  "100010000000010000101",
  "111011111011111111101",
  "100010001000000000001",
  "101111101111111111101",
  "100000000000000000001",
  "101111111111111111101",
  "100000000000000000001",
  "111111111111111111111",
  // Add more rows to reach ROWS count if needed
];

// Trim or repeat rows to match ROWS
while (MAZE.length < ROWS) MAZE.push("1".repeat(COLS));
MAZE = MAZE.slice(0, ROWS);

// Convert maze string rows to 2D array of numbers
const maze = MAZE.map(row => row.split('').map(ch => ch === '1'));

const DOT = 0.5; // value not used, just placeholder

// Player
const player = {
  x: 1 * TILE + TILE / 2,
  y: 1 * TILE + TILE / 2,
  dx: 0,
  dy: 0,
  speed: 2,
  radius: TILE * 0.4,
  lives: 3,
  score: 0,
  power: false,
  powerTimer: 0,
};

// Ghosts
const ghosts = [
  {
    x: 10 * TILE + TILE / 2,
    y: 10 * TILE + TILE / 2,
    dx: 0,
    dy: 0,
    speed: 1.5,
    radius: TILE * 0.4,
    mode: 'chase',
    vulnerable: false,
    color: 'red',
  },
  {
    x: 9 * TILE + TILE / 2,
    y: 11 * TILE + TILE / 2,
    dx: 0,
    dy: 0,
    speed: 1.2,
    radius: TILE * 0.4,
    mode: 'random',
    vulnerable: false,
    color: 'pink',
  },
];

// Dots on path
const dots = [];
for (let y = 0; y < ROWS; y++) {
  for (let x = 0; x < COLS; x++) {
    if (maze[y][x] === 0) {
      dots.push({ x: x * TILE + TILE / 2, y: y * TILE + TILE / 2 });
    }
  }
}

// Power-up positions
const powerUps = [
  { x: 10 * TILE + TILE / 2, y: 10 * TILE + TILE / 2 },
];

// Game state
let gameState = 'playing'; // playing, win, lose
let lastRender = 0;

// Input handling
const keys = {};
window.addEventListener('keydown', e => {
  keys[e.key] = true;
  if (e.key === 'r' && (gameState === 'win' || gameState === 'lose')) {
    restartGame();
  }
});
window.addEventListener('keyup', e => {
  keys[e.key] = false;
});

// Utility: check collision
function collide(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dist = Math.hypot(dx, dy);
  return dist < a.radius + b.radius;
}

// Update player direction based on pressed keys
function updatePlayerDirection() {
  const newDx = 0;
  const newDy = 0;
  if (keys['ArrowUp']) newDy = -1;
  if (keys['ArrowDown']) newDy = 1;
  if (keys['ArrowLeft']) newDx = -1;
  if (keys['ArrowRight']) newDx = 1;
  // Prevent moving into walls
  const newX = Math.round((player.x / TILE));
  const newY = Math.round((player.y / TILE));
  if (maze[newY] && maze[newY][newX] === 0) {
    player.dx = newDx * player.speed;
    player.dy = newDy * player.speed;
  }
}

// Move player and handle dot collection
function updatePlayer(dt) {
  player.x += player.dx * dt;
  player.y += player.dy * dt;

  const px = Math.round(player.x / TILE);
  const py = Math.round(player.y / TILE);
  if (maze[py] && maze[py][px] === 0) {
    // Remove dot if present
    dots.forEach((d, i) => {
      if (Math.hypot(d.x - player.x, d.y - player.y) < TILE * 0.4) {
        dots.splice(i, 1);
        player.score += 10;
      }
    });
    // Collect power-up
    powerUps.forEach(pu => {
      if (Math.hypot(pu.x - player.x, pu.y - player.y) < TILE * 0.5) {
        player.power = true;
        player.powerTimer = 300; // 5 seconds at 60fps
      }
    });
  }

  // Keep player inside maze
  player.x = Math.max(TILE, Math.min((COLS - 2) * TILE, player.x));
  player.y = Math.max(TILE, Math.min((ROWS - 2) * TILE, player.y));
}

// Move ghosts
function updateGhosts(dt) {
  ghosts.forEach(ghost => {
    // Simple AI: if vulnerable, random movement
    let nx = 0, ny = 0;
    if (ghost.vulnerable) {
      // Random direction
      const dirs = [
        { dx: 1, dy: 0 },
        { dx: -1, dy: 0 },
        { dx: 0, dy: 1 },
        { dx: 0, dy: -1 },
      ];
      const d = dirs[Math.floor(Math.random() * dirs.length)];
      nx = d.dx;
      ny = d.dy;
    } else {
      // Chase player or random for second ghost
      if (ghost.mode === 'chase') {
        const dx = player.x - ghost.x;
        const dy = player.y - ghost.y;
        const angle = Math.atan2(dy, dx);
        nx = Math.cos(angle) * ghost.speed;
        ny = Math.sin(angle) * ghost.speed;
      } else {
        // random wander
        const dirs = [
          { dx: 1, dy: 0 },
          { dx: -1, dy: 0 },
          { dx: 0, dy: 1 },
          { dx: 0, dy: -1 },
        ];
        const d = dirs[Math.floor(Math.random() * dirs.length)];
        nx = d.dx * ghost.speed;
        ny = d.dy * ghost.speed;
      }
    }

    // Propose new position
    const newX = ghost.x + nx;
    const newY = ghost.y + ny;
    const gx = Math.round(newX / TILE);
    const gy = Math.round(newY / TILE);
    if (maze[gy] && maze[gy][gx] === 0) {
      ghost.x = newX;
      ghost.y = newY;
    }

    // Collision with player
    if (collide(ghost, player)) {
      if (ghost.vulnerable) {
        // Eat ghost
        ghost.x = 9 * TILE + TILE / 2;
        ghost.y = 11 * TILE + TILE / 2;
        player.score += 50;
      } else {
        // Lose life
        player.lives--;
        if (player.lives <= 0) {
          gameState = 'lose';
        } else {
          // Reset positions
          player.x = 1 * TILE + TILE / 2;
          player.y = 1 * TILE + TILE / 2;
          player.dx = 0;
          player.dy = 0;
          ghosts.forEach(g => {
            g.x = (10 + Math.random() * 2) * TILE + TILE / 2;
            g.y = (10 + Math.random() * 2) * TILE + TILE / 2;
          });
        }
      }
    }

    // Apply power timer
    if (player.power) {
      ghost.vulnerable = true;
      player.powerTimer -= dt;
      if (player.powerTimer <= 0) {
        player.power = false;
        ghost.vulnerable = false;
      }
    }
  });
}

// Render everything
function render(timestamp) {
  if (!lastRender) lastRender = timestamp;
  const dt = (timestamp - lastRender) / 1000; // seconds
  lastRender = timestamp;

  // Clear
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Draw maze
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      if (maze[y][x]) {
        ctx.fillStyle = '#111';
        ctx.fillRect(x * TILE, y * TILE, TILE, TILE);
      }
    }
  }

  // Draw dots
  ctx.fillStyle = '#fff';
  dots.forEach(d => {
    ctx.beginPath();
    ctx.arc(d.x, d.y, 3, 0, Math.PI * 2);
    ctx.fill();
  });

  // Draw power-ups
  powerUps.forEach(pu => {
    ctx.fillStyle = '#ff0';
    ctx.beginPath();
    ctx.arc(pu.x, pu.y, TILE * 0.4, 0, Math.PI * 2);
    ctx.fill();
  });

  // Draw player
  ctx.fillStyle = '#ff0';
  ctx.beginPath();
  ctx.arc(player.x, player.y, player.radius, 0, Math.PI * 2);
  ctx.fill();

  // Draw ghosts
  ghosts.forEach(g => {
    ctx.fillStyle = g.color;
    ctx.beginPath();
    ctx.arc(g.x, g.y, g.radius, 0, Math.PI * 2);
    ctx.fill();
  });

  // Draw score and lives
  ctx.fillStyle = '#fff';
  ctx.font = '16px Arial';
  ctx.fillText(`Score: ${player.score}`, 10, 20);
  ctx.fillText(`Lives: ${player.lives}`, 10, 40);

  // Game state overlays
  if (gameState === 'win') {
    ctx.fillStyle = 'rgba(0,0,0,0.7)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#0f0';
    ctx.font = '48px Arial';
    ctx.textAlign = 'center';
    ctx.fillText('YOU WIN!', canvas.width / 2, canvas.height / 2);
  } else if (gameState === 'lose') {
    ctx.fillStyle = 'rgba(0,0,0,0.7)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#f00';
    ctx.font = '48px Arial';
    ctx.textAlign = 'center';
    ctx.fillText('GAME OVER', canvas.width / 2, canvas.height / 2);
  }
  checkWin();
  requestAnimationFrame(render);
}

// Restart game
function restartGame() {
  player.x = 1 * TILE + TILE / 2;
  player.y = 1 * TILE + TILE / 2;
  player.dx = 0;
  player.dy = 0;
  player.lives = 3;
  player.score = 0;
  player.power = false;
  player.powerTimer = 0;
  ghosts.forEach(g => {
    g.x = (9 + Math.random() * 3) * TILE + TILE / 2;
    g.y = (11 + Math.random() * 3) * TILE + TILE / 2;
    g.vulnerable = false;
  });
  dots = [];
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      if (maze[y][x] === 0) {
        dots.push({ x: x * TILE + TILE / 2, y: y * TILE + TILE / 2 });
      }
    }
  }
  powerUps = [{ x: 10 * TILE + TILE / 2, y: 10 * TILE + TILE / 2 }];
  gameState = 'playing';
}

// Start game loop
requestAnimationFrame(render);

// Handle power-up timer decrement even when not drawing?
// Already handled in ghost update.

// Check win condition: all dots collected
function checkWin() {
  if (dots.length === 0 && powerUps.length === 0) {
    gameState = 'win';
  }
}
// Hook win check into render loop
function render(timestamp) {
  // ... previous code ...
  // add at end of render function:
  checkWin();
  // then continue drawing...
}