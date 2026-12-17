'use strict';
const $ = id => document.getElementById(id);
const ctx = $('stage').getContext('2d'), atlas = new Map();
let x = 55, y = 320, ticks = 0, deaths = 0, best = 55, state = 'loading';
let step, reset, previous, accumulator;
const held = new Map();

function clearStage() {
  ctx.fillStyle = '#a0b4fa';
  ctx.fillRect(0, 0, 480, 420);
}
function paintSprite(name, x, y, flip) {
  const img = atlas.get(name);
  if (!flip) return ctx.drawImage(img, x, y);
  ctx.save();
  ctx.translate(x + img.width, y);
  ctx.scale(-1, 1);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}
function paintCircle(x,y,r,a,b,c) {
  ctx.fillStyle = `rgb(${a},${b},${c})`;
  ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fill();
}
function paintText(str,size,color,x,y) {
  ctx.fillStyle = color ? 'white' : 'black';
  ctx.font = size+'px sans-serif'; ctx.textBaseline = 'top';
  ctx.fillText(str,x,y);
}
function reportPosition(a,b) { x=a; y=b; }
async function sprite([name,data]) {
  const img = new Image();
  img.src = 'data:image/png;base64,'+data;
  await img.decode();
  const buffer = document.createElement('canvas');
  buffer.width = img.width; buffer.height = img.height;
  const g = buffer.getContext('2d');
  g.drawImage(img,0,0);
  const pixels = g.getImageData(0,0,img.width,img.height), d = pixels.data;
  const [r,gc,b] = name==='goal_pole' ? [160,180,250] : [153,255,255];
  for(let i=0;i<d.length;i+=4) if(d[i]===r && d[i+1]===gc && d[i+2]===b) d[i+3]=0;
  g.putImageData(pixels,0,0);
  atlas.set(name,buffer);
  return [name,[img.width,img.height]];
}
async function read(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url+' '+r.status);
  return r.text();
}
async function boot() {
  const [py,raw,adapter] = await Promise.all([
    loadPyodide({indexURL:'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/'}),
    read('stage1.json'),read('browser_game.py')
  ]);
  const data=JSON.parse(raw);
  const sizes=await Promise.all(Object.entries(data.images).map(sprite));
  for(const [name,src] of Object.entries(data.modules)) py.FS.writeFile(name+'.py',src);
  py.globals.set('sprite_sizes',JSON.stringify(Object.fromEntries(sizes)));
  py.globals.set('level_json',JSON.stringify(data.level));
  py.runPython(adapter);
  reset=py.globals.get('reset'); step=py.globals.get('step');
  reset(); show('ready');
}
function stats() {
  $('elapsed').textContent=(ticks/60).toFixed(2);
  $('deaths').textContent=deaths;
  $('distance').textContent=Math.round(best);
}
function show(next) {
  state=next;
  held.clear();
  document.querySelectorAll('[data-key]').forEach(el=>el.classList.remove('held'));
  $('status').textContent=({ready:'準備好了',running:'遊戲中',paused:'已暫停',dead:'挑戰失敗',won:'成功通關！',error:'無法載入，請檢查網路後重試'})[state];
  $('start').disabled=false;
  $('start').textContent=({ready:'開始遊戲',running:'暫停',paused:'繼續遊戲',dead:'再試一次',won:'再玩一次',error:'重新載入'})[state];
  $('restart').disabled=state==='error';
  stats();
}
function start(fresh=false) {
  if(state==='loading') return;
  if(state==='error') return location.reload();
  if(!fresh && state==='running') return show('paused');
  if(fresh || state!=='paused') {reset();ticks=0;}
  previous=performance.now(); accumulator=0;
  show('running');
}
function fail(err) { console.error(err);show('error'); }
function frame(now) {
  requestAnimationFrame(frame);
  if(state!=='running') return;
  accumulator+=Math.max(0,Math.min(100,now-previous))*0.06;
  previous=now;
  let mask=0;
  for(const bit of held.values()) mask|=bit;
  try {
    while(accumulator>=1) {
      accumulator--; ticks++;
      const result=step(mask);
      best=Math.max(x,best);
      if(result) {
        if(result===1) deaths++;
        show(result===1?'dead':'won');
        break;
      }
    }
    stats();
  } catch(err) { fail(err); }
}
$('start').onclick=()=>start();
$('restart').onclick=()=>start(true);
const keys={ArrowLeft:1,KeyA:1,ArrowRight:2,KeyD:2,ArrowUp:4,KeyW:4,KeyZ:4,Space:4,ArrowDown:8,KeyS:8};
window.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]') || e.metaKey||e.ctrlKey||e.altKey) return;
  if(e.code==='KeyR'||e.code==='KeyP') {if(!e.repeat) start(e.code==='KeyR');return;}
  if(!keys[e.code]) return;
  if(e.code==='Space' && state!=='running' && e.target.tagName==='BUTTON') return;
  e.preventDefault();
  if(e.repeat) return;
  if(state==='ready') start();
  if(state==='running') held.set(e.code,keys[e.code]);
});
window.addEventListener('keyup',e=>held.delete(e.code));
for(const el of document.querySelectorAll('[data-key]')) {
  el.onpointerdown=e=>{
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    if(state==='ready') start();
    if(state==='running') { held.set(e.pointerId,+el.dataset.key);el.classList.add('held'); }
  };
  el.onlostpointercapture=el.onpointerup=el.onpointercancel=e=>{
    held.delete(e.pointerId); el.classList.remove('held');
  };
}
function pause(){ if(state==='running') show('paused'); }
document.querySelector('header').addEventListener('click',e=>{if(e.target.closest('button'))pause();});
window.addEventListener('blur',pause);
document.addEventListener('visibilitychange',()=>{if(document.hidden) pause();});
requestAnimationFrame(frame);
boot().catch(fail);
