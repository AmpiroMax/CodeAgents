// game.js
const canvas=document.getElementById("game");
const ctx=canvas.getContext("2d");
const CELL_SIZE=24;
const COLS=15; // width
const ROWS=17; // height
canvas.width=CELL_SIZE*COLS;
canvas.height=CELL_SIZE*ROWS;

// Map representation (rows of strings). W=wall, .=dot, E=energizer, 0=empty
const MAP=[
"WWWWWWWWWWWWWWW",
"W...E.........W",
"W.WWW.WWW.W.W.W",
"W.E...........W",
"W.WWW.WWW.W.W.W",
"W.......P.....W",
"W.WWW.WWW.W.W.W",
"W.E...........W",
"WWWWWWWWWWWWWWW"
];
// Adjust rows to ROWS
while(MAP.length<ROWS){MAP.push("W"+"0".repeat(COLS-2)+"W");}
const totalDots=MAP.reduce((acc,row)=>{return acc+ (row.match(/[\.E]/g)||[]).length;},0);
let score=0;
let lives=3;
// Entities
class Entity{constructor(x,y){this.x=x;this.y=y;}}
class PacMan extends Entity{}
class Ghost extends Entity{
  constructor(x,y,mode){super(x,y);this.mode=mode;this.frightTimer=0;}
}
const pac=new PacMan(7*CELL_SIZE,5*CELL_SIZE);
const ghosts=[new Ghost(3*CELL_SIZE,7*CELL_SIZE,"normal"), new Ghost(11*CELL_SIZE,7*CELL_SIZE,"normal")];
let frightened=false;
let gameOver=false; let win=false;
// input
const keys={};
document.addEventListener("keydown",e=>{keys[e.key]=true;});
document.addEventListener("keyup",e=>{delete keys[e.key];});
function input(){
  const dir={x:0,y:0};
  if(keys.ArrowUp||keys.w)dir.y=-1;
  else if(keys.ArrowDown||keys.s)dir.y=1;
  if(keys.ArrowLeft||keys.a)dir.x=-1;
  else if(keys.ArrowRight||keys.d)dir.x=1;
  return dir;
}
function cellAt(x,y){return MAP[y>>0][x>>0];}
function isWall(xc,yc){const ch=MAP[yc][xc];return ch==='W';}
function isDot(xc,yc){const ch=MAP[yc][xc];return ch=='.' || ch=='E';}
function removeDot(xc,yc){let row=MAP[yc];row=row.substr(0,xc)+ (row[xc]==='.'?'0':'O')+row.substr(xc+1);MAP[yc]=row;}
// collision in same cell
function checkCollisions(){
  const pcX=pac.x/CELL_SIZE|0;
  const pcY=pac.y/CELL_SIZE|0;
  // dot
  if(isDot(pcX,pcY)){
    const ch=MAP[pcY][pcX];
    removeDot(pcX,pcY);
    if(ch=='.'){score+=10;}
    else{score+=50;frightened=true;ghosts.forEach(g=>{g.frightTimer=600;});}
  }
  ghosts.forEach(g=>{
    const gx=g.x/CELL_SIZE|0, gy=g.y/CELL_SIZE|0;
    if(pcX===gx && pcY===gy){
      if(frightened){score+=200;g.x=(3*CELL_SIZE); g.y=(7*CELL_SIZE);}
      else{lives--;if(lives<=0){gameOver=true;}pac.x=7*CELL_SIZE; pac.y=5*CELL_SIZE;}}
  });
}
function moveEntity(e,dir){const nx=e.x+dir.x*CELL_SIZE; const ny=e.y+dir.y*CELL_SIZE;
  const xc=nx/CELL_SIZE|0, yc=ny/CELL_SIZE|0;if(nx<0||ny<0||nx>=canvas.width||ny>=canvas.height) return;
  if(!isWall(xc,yc)){
    e.x=nx; e.y=ny;
  }
}
function ghostMove(g){const px=pac.x/CELL_SIZE|0, py=pac.y/CELL_SIZE|0;
  const options=[];
  const dirs=[[1,0],[-1,0],[0,1],[0,-1]];
  for(const [dx,dy] of dirs){
    const nx=g.x+dx*CELL_SIZE, ny=g.y+dy*CELL_SIZE;
    const xc=nx/CELL_SIZE|0, yc=ny/CELL_SIZE|0;
    if(nx<0||ny<0||nx>=canvas.width||ny>=canvas.height)continue;
    if(!isWall(xc,yc))options.push({dx,dy});
  }
  let chosen=null;
  if(g.frightTimer>0){ // random
    chosen=options[Math.floor(Math.random()*options.length)];
  }else{ // chase
    const best=Math.min(...options.map(opt=>Math.abs((g.x+opt.dx*CELL_SIZE)/CELL_SIZE-px)+Math.abs((g.y+opt.dy*CELL_SIZE)/CELL_SIZE-py)));
    const bestOptions=options.filter(opt=>Math.abs((g.x+opt.dx*CELL_SIZE)/CELL_SIZE-px)+Math.abs((g.y+opt.dy*CELL_SIZE)/CELL_SIZE-py)===best);
    chosen=bestOptions[Math.floor(Math.random()*bestOptions.length)];
  }
  if(chosen){moveEntity(g,{x:chosen.dx,y:chosen.dy});}
}
function update(){
  const dir=input();
  moveEntity(pac,dir);
  ghosts.forEach(g=>ghostMove(g));
  ghosts.forEach(g=>{if(g.frightTimer>0){g.frightTimer--; if(g.frightTimer===0) frightened=false;}});
  checkCollisions();
  // win
  const remaining=MAP.reduce((acc,row)=>acc+(row.match(/[\.E]/g)||[]).length,0);if(remaining===0)win=true;
}
function draw(){ctx.fillStyle="black"; ctx.fillRect(0,0,canvas.width,canvas.height);
  // maze
  for(let y=0;y<ROWS;y++){
    for(let x=0;x<COLS;x++){
      const ch=MAP[y][x];
      if(ch==='W'){ctx.fillStyle='blue'; ctx.fillRect(x*CELL_SIZE,y*CELL_SIZE,CELL_SIZE,CELL_SIZE);}
      else if(isDot(x,y)){
        ctx.fillStyle='white'; ctx.beginPath(); ctx.arc((x+0.5)*CELL_SIZE,(y+0.5)*CELL_SIZE,2,0,Math.PI*2);
        ctx.fill();
      }
    }
  }
  // pac
  ctx.fillStyle='yellow'; ctx.beginPath(); ctx.arc(pac.x+CELL_SIZE/2,pac.y+CELL_SIZE/2,CELL_SIZE/2-4,0,Math.PI*2);ctx.fill();
  // ghosts
  ghosts.forEach(g=>{ctx.fillStyle=g.frightTimer>0?'cyan':'red'; ctx.beginPath(); ctx.arc(g.x+CELL_SIZE/2,g.y+CELL_SIZE/2,CELL_SIZE/2-4,0,Math.PI*2); ctx.fill();});
  // score
  ctx.fillStyle='white'; ctx.font='18px sans-serif';ctx.fillText(`Score: ${score}`,10,canvas.height-5);
}
function overlay(text){ctx.fillStyle='rgba(0,0,0,0.7)'; ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='white';ctx.font='48px sans-serif';ctx.textAlign='center';ctx.fillText(text,canvas.width/2,canvas.height/2);ctx.font='24px sans-serif';ctx.fillText('Press any key to restart',canvas.width/2,canvas.height/2+40);} 
let lastTime=0;
function loop(time){const delta=time-lastTime;lastTime=time;if(gameOver||win)overlay((lives<=0?'Game Over':'You Win'));else{update();draw();}requestAnimationFrame(loop);}
// restart
document.addEventListener("keydown",e=>{if(gameOver||win){init();}});
function init(){score=0;lives=3;gameOver=false;win=false;frightened=false;MAP[6]="W.......P.....W";ghosts[0].x=3*CELL_SIZE; ghosts[0].y=7*CELL_SIZE;ghosts[1].x=11*CELL_SIZE;ghosts[1].y=7*CELL_SIZE;}
init();requestAnimationFrame(loop);