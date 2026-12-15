'use strict';
const $=s=>document.querySelector(s),canvas=$('#plot'),ctx=canvas.getContext('2d'),slider=$('#seek');
const labels={right:'→ 向右',left:'← 向左',right_jump:'↗ 右跳',left_jump:'↖ 左跳',wait:'等待',jump:'↑ 跳躍',down:'↓ 向下'};
const methods=['組合 DQN','衝刺混合模型','全程示範'];
const clips=[
 {src:'combined.mp4',...recordings.combined},
 {src:'sprint.mp4',...recordings.sprint},
 {src:'run.mp4',data:frames,events:{white:815,turn:1038,fish:1060,flag:1081,tower:1326,end:1583}}
];
const video=$('video'),buttons=[...$('#models').children];
let n=1,w,h,back,samples,events,marks,active=-1,raf,pendingFrame=null;
const X=x=>16+(w-32)*x/3800,Y=y=>h*(.12+.73*(y+65)/410);
function background(){
 w=canvas.clientWidth;h=canvas.clientHeight;
 const scale=devicePixelRatio||1;
 canvas.width=w*scale;canvas.height=h*scale;ctx.scale(scale,scale);
 function rect(x,y,a,b,c){ctx.fillStyle=c;ctx.fillRect(Math.round(x),Math.round(y),a,b)}
 for(let i=1;i<86;i++)rect(i*127%w,i*i*71%(h*.55),2,2,'#ffffff60');
 for(const [a,b] of [[.12,.29],[.48,.17],[.7,.35]]){
  const x=w*a,y=h*b;rect(x,y,56,7,'#bbb9fa55');rect(x+9,y-7,39,7,'#bbb9fa55');rect(x+16,y-14,15,7,'#bbb9fa55')
 }
 for(let l=0;l<2;l++)for(let x=0;x<w;x+=8){
  let y=h*(.72+.13*l+.08*Math.sin(x/42+2*l)+.055*Math.cos(x/19));
  rect(x,Math.floor(y/8)*8,8,h,l?'#303768':'#474a82')
 }
 for(let x=0;x<=3500;x+=500){rect(X(x),0,1,h,'#ffffff19');ctx.font='12px monospace';ctx.fillStyle='#ced7ff';if(w>600||x%1000===0)ctx.fillText(x,X(x),h-9)}
 back=document.createElement('canvas');back.width=canvas.width;back.height=canvas.height;back.getContext('2d').drawImage(canvas,0,0);draw()
}
function draw(){
 ctx.clearRect(0,0,w,h);ctx.drawImage(back,0,0,w,h);
 function line(end,color,width){
 ctx.beginPath();for(let i=0;i<end;i++)ctx.lineTo(X(samples[i][0]),Y(samples[i][1]));
 ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin='round';ctx.stroke()}
 line(samples.length,'#ffffff79',2);line(n,'#74ffd0',3);
 let [x,y,key]=samples[n-1];ctx.beginPath();ctx.arc(X(x),Y(y),7,0,Math.PI*2);ctx.fillStyle='#ffdc65';ctx.fill();ctx.strokeStyle='#1c1d37';ctx.stroke();
 $('#time').textContent=(n/60).toFixed(3);$('#frame').textContent=n.toLocaleString('en-US');$('#key').textContent=n>events.flag?'自動動畫':labels[key];$('#x').textContent=x.toFixed(1);slider.value=n;
 [...$('#jumps').children].forEach((b,i)=>b.setAttribute('aria-pressed',n===marks[i][0]))
}
function toggle(on){$('#play').textContent=on?'Ⅱ 暫停':n===events.end?'↺ 重播':'▶ 播放'}
function jump(i){
 video.pause();cancelAnimationFrame(raf);
 n=i;toggle(false);
 pendingFrame=video.readyState<1?i:null;
 if(pendingFrame===null)video.currentTime=(i-.5)/60;
 draw();
}
function tick(){
 if(video.paused)return;
 const now=Math.min(events.end,Math.floor(video.currentTime*60)+1);
 if(n!==now){n=now;draw()}
 raf=requestAnimationFrame(tick);
}
video.onplaying=()=>{cancelAnimationFrame(raf);toggle(true);raf=requestAnimationFrame(tick)};
video.onpause=()=>toggle(!video.paused);
video.onended=()=>{if(video.ended){n=events.end;toggle(false);draw()}};
video.onloadedmetadata=()=>{
 if(pendingFrame!==null){
  if(pendingFrame>1)video.currentTime=(pendingFrame-.5)/60;
  pendingFrame=null;
 }
 video.playbackRate=parseFloat($('#rate').value);
};
$('#rate').onchange=()=>{video.defaultPlaybackRate=video.playbackRate=parseFloat($('#rate').value)};
async function playClip(){
 try{await video.play()}catch(e){if(e.name!=='AbortError')$('#play').textContent='重試播放'}
}
video.onclick=$('#play').onclick=()=>{
 if(!video.paused)return video.pause();
 if(n===events.end)jump(1);
 playClip();
};
slider.oninput=()=>jump(+slider.value);
canvas.onclick=e=>{let i=0,best=Infinity;samples.forEach(([x,y],j)=>{let d=Math.hypot(X(x)-e.offsetX,Y(y)-e.offsetY);if(d<best){best=d;i=j}});jump(i+1)};
function selectClip(index,start=1,resume=!video.paused){
 const clip=clips[index];
 video.pause();cancelAnimationFrame(raf);
 samples=clip.data;events=clip.events;
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',j===index));
 slider.max=events.end;
 $('#total').textContent=events.end.toLocaleString('en-US');
 video.setAttribute('aria-label',methods[index]+'最佳通關實錄');
 marks=[[1,'起點'],[events.white,'白怪']];
 if(events.turn)marks.push([events.turn,'開始折返']);
 marks.push([events.fish,'觸發魚'],[events.flag,'碰旗'],[events.tower,'進屋'],[events.end,'結束']);
 $('#jumps').replaceChildren(...marks.map(([i,label])=>{
  const b=document.createElement('button');
  b.textContent=i===1?label:label+' '+(i/60).toFixed(3)+'s';
  b.onclick=()=>jump(i);
  return b;
 }));
 if(video.getAttribute('src')!==clip.src){video.src=clip.src;video.load()}
 active=index;
 n=start;
 if(!back)background();
 jump(start);
 if(resume)playClip();
}
buttons.forEach((b,i)=>b.onclick=()=>{if(i!==active)selectClip(i)});
window.addEventListener('resize',background);
selectClip(2);
function tabs(id,fn){const bs=[...$(id).children];bs.forEach((b,i)=>b.onclick=()=>{bs.forEach(a=>a.setAttribute('aria-pressed',a===b));fn(i)});bs[0].click()}
tabs('#modes',i=>{
 const rows=clips.map(({events},j)=>[methods[j],events.flag,events.end]);
 $('#bars').innerHTML=rows.map(r=>'<div class="bar">'+r[0]+'<i style="width:'+r[i+1]/rows[0][i+1]*100+'%"></i><b>'+(r[i+1]/60).toFixed(3)+' 秒</b></div>').join('');
 $('#delta').textContent='以'+(i?'動畫結束':'首次碰旗')+'為準，全程示範比衝刺混合模型快 109 幀（1.817 秒），比組合 DQN 快 498 幀（8.300 秒）。'
});
tabs('#filters',i=>{
 const rows=batches.filter(r=>!i||r[0]===(i===1?'演化式':'DQN 與組合訓練'));
 $('#summary').textContent=rows.length+' 批，共 '+rows.reduce((s,r)=>s+Number(r[2]),0).toLocaleString('en-US')+' 筆紀錄';
 $('tbody').innerHTML=rows.map(([type,id,...nums])=>'<tr><td>'+id+'</td><td>'+type+'</td>'+nums.map(a=>'<td>'+a+'</td>').join('')+'</tr>').join('');
 $('.scroll').scrollTop=0
});

// Keep the same model order as the timing chart for each comparison.
const comparisons=[
 [
  ['每一步都重新選','前段、樓梯和終點由三套網路接力。每次看角色和地形，從 14 種操作中選一種，例如向右跳 8 幀。'],
  ['先選時機，再執行一串動作','四套網路分工。前段決定跑多久再跳，接近白怪時選擇轉向和助跑時機，最後交給終點網路。'],
  ['模仿成功路線的按鍵','行為克隆模型從一條成功路線的 28 個決策點學習，看到當前狀態後，預測該按哪個鍵、按多久。'],
  '同樣是一次跳躍，組合 DQN 會反覆選擇短動作，衝刺混合模型先選起跳時機，全程示範則模仿成功路線的操作。'
 ],
 [
  ['樓梯網路逐步調整','到達 X = 3,224 時換樓梯網路接手，逐步選擇前進、跳躍或後退。抵達 X ≥ 3,391 並著地後，再換終點網路。'],
  ['先煞車，再抓助跑距離','模型在 14.650 秒觸發白怪。銜接網路從 48 組方案選出一組，先向左 39 幀，再右跳 82 幀，落地後調整助跑。'],
  ['照學到的節奏折返','模型在 13.583 秒觸發白怪。模型先向左移動，接著右跳 62 幀，再向左 44 幀，為越桿留出助跑距離。'],
  '全程示範比衝刺混合模型早 64 幀觸發白怪。按下慢速播放鍵，觀察角色何時從向左移動改成向右跳。'
 ],
 [
  ['樓梯與終點使用示範','這兩段除了從遊戲獎勵學習，也用示範動作引導模型，練習調整助跑、越桿和折返碰旗。'],
  ['前段自己練，終點沿用','前段以 15 秒內觸發白怪為目標，自行試跑，沒有外部示範。後段沿用組合 DQN 已從示範學過的終點網路。'],
  ['從起點一路模仿到碰旗','參考速通影片的路標，在模擬器中試出可行的按鍵與時機，再用最快成功路線訓練。碰旗後由遊戲接管。'],
  '前兩種方法都會根據遊戲回報學習。全程示範用監督式學習預測動作，訓練時沒有更新 DQN。'
 ],
 [
  ['24.783 秒交給終點網路','第 1,487 幀完成交接，再花 92 幀碰旗。從起點到碰旗共 26.317 秒。'],
  ['提早 6.483 秒交接','第 1,098 幀交給同一套終點網路，同樣花 92 幀碰旗。省下的 389 幀都來自交接前的路段。'],
  ['再省 1.817 秒','與衝刺混合模型相比，觸發白怪前少用 64 幀，白怪到碰旗再少用 45 幀，合計快 109 幀。'],
  '三次成功紀錄從碰旗到動畫結束都用掉 502 幀，所以切換上方計時方式時，三者的時間差保持不變。'
 ]
];
tabs('#questions',i=>{
 const topic=comparisons[i];
 const cards=methods.map((label,j)=>{
  const article=document.createElement('article');
  for(const [tag,value] of [['h4',label],['h5',topic[j][0]],['p',topic[j][1]]]){
   const node=document.createElement(tag);
   node.textContent=value;
   article.append(node);
  }
  return article;
 });
 $('#answers').replaceChildren(...cards);
 $('#takeaway').textContent=topic[3];
 if(i===1)cards.forEach((card,j)=>{
  const replay=document.createElement('button');
  replay.textContent='以 0.25 倍速看白怪段落 ↑';
  replay.setAttribute('aria-label',methods[j]+'慢速重播白怪段落');
  replay.onclick=()=>{
   $('#rate').value='0.25×';
   $('#rate').onchange();
   selectClip(j,clips[j].events.white,true);
   $('#models').scrollIntoView({block:'start'});
   $('#play').focus({preventScroll:true});
  };
  card.append(replay);
 });
});
