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
 $('#history tbody').innerHTML=rows.map(([type,id,...nums])=>'<tr><td>'+id+'</td><td>'+type+'</td>'+nums.map(a=>'<td>'+a+'</td>').join('')+'</tr>').join('');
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

// Each column follows the order of the three replay buttons.
const modelGroups=[
 ['實測成績',[
  ['觸發白怪','white'],
  ['觸發終點魚','fish'],
  ['首次碰旗','flag'],
  ['進入房屋','tower'],
  ['完整通關','end'],
  ['白怪到碰旗',...clips.map(({events:e})=>((e.flag-e.white)/60).toFixed(3)+' 秒')],
  ['相較組合 DQN',...clips.map(({events:e},i)=>i?'快 '+((clips[0].events.end-e.end)/60).toFixed(3)+' 秒':'比較基準')]
 ]],
 ['學習方式',[
  ['訓練目標','讓三段策略順利接力，完成整關後再縮短時間。','15 秒內觸發白怪，再盡快接上終點模型。','從重建的速通路線中選出最快成功示範，學會重現它。'],
  ['核心方法','分段 DQN、示範學習與自動課程。','DQN 搭配路線搜尋與人工設計的巨集動作。','監督式模仿學習，也稱為行為克隆。'],
  ['學習依據','根據遊戲回報估計動作價值，示範協助調整選擇。','依前進距離、耗時與通關結果評估動作組合。','根據示範標籤計算分類誤差，訓練時不更新 DQN。'],
  ['示範範圍','樓梯與終點使用人工示範。','前段靠自行試跑，終點沿用受過示範訓練的網路。','從起點到碰旗都使用示範，共 28 個決策點。'],
  ['怎麼找路','隨機探索並回放經驗，增加卡關路段的練習。','從存下的落點試不同跳法，再測試轉向與交接時機。','參考速通影片的路標，在模擬器試跑 22 條候選路線。'],
  ['回報與更新','一般 DQN 用 8 步回報，示範訓練另加動作分數差距的要求。','衝刺段使用整條試跑路徑的回報，轉向與交接各評估一次選擇的結果。','使用交叉熵學習示範動作，通關時間用於挑選示範。']
 ]],
 ['動作與路線',[
  ['基本決策','7 種按鍵操作，各按 1 或 8 幀，共 14 種選擇。','依路段選起跳延遲、轉向時機或銜接方案。終點有 14 種選擇。','每次預測一種按鍵及持續時間，共 19 種組合。'],
  ['人工巨集動作','執行時逐步選短動作，示範會拆成短動作學習。','有。人先設計動作順序，模型再選各段的時機與距離。','人先重建示範，模型學習單次按鍵與時長，不選整套銜接方案。'],
  ['前段助跑','前段網路反覆觀察狀態，決定要跑、跳或等待。','從 20 種助跑時長選一種，再向右跳到落地或路段結束。','根據狀態重現示範，例如開局向右跑 56 幀，再右跳 53 幀。'],
  ['白怪與樓梯','到 X ≥ 3,224 時，樓梯網路接手並逐步調整。','從 256 組轉向時機選一組，再從 48 組交接方案中選一組。','在白怪附近向左 40 幀、右跳 62 幀，再向左 44 幀。'],
  ['終點交接','X ≥ 3,391 且著地後切換到終點網路。實錄在第 1,487 幀完成交接。','完成煞車與助跑後沿用同一個終點網路。實錄在第 1,098 幀完成交接。','同一套網路負責到碰旗，沒有交接。'],
  ['旗桿與落魚','終點網路用 92 幀完成最後一段，觸發魚後碰旗。','終點同樣用 92 幀。比組合 DQN 省下的 389 幀都在交接前。','最後右跳 44 幀、左跳 44 幀，從旗桿另一側折返碰旗。'],
  ['碰旗後','遊戲自動播放 502 幀。','遊戲自動播放 502 幀。','遊戲自動播放 502 幀。']
 ]],
 ['網路架構',[
  ['控制網路','3 套。前段、樓梯、終點。','4 套。衝刺、轉向、交接、終點。','1 套。全程使用同一個分類器。'],
  ['輸入特徵','32 項，包含角色、地形、附近敵人與終點狀態。','前三套用 142 項，含 110 項位置編碼。終點用 32 項。','142 項，包含位置編碼。輸入先依示範資料標準化。'],
  ['隱藏層','每套兩層，各 64 個神經元，使用 ReLU。','每套兩層，各 64 個神經元，使用 ReLU。','一層，128 個神經元，使用 tanh。'],
  ['輸出層','每套輸出 14 個動作的 Q 值。','依序輸出 20、256、48、14 個選項的 Q 值。','輸出 19 個類別的分數，取最高分的按鍵與時長。'],
  ['參數總數','21,546','68,178','20,608'],
  ['模型檔案','combined.npz','full.npz','model.npz']
 ]]
];
const matrix=$('#matrix');
const groups=modelGroups.map(([title,rows])=>{
 const body=matrix.createTBody();
 const group=document.createElement('th');
 group.colSpan=4;
 group.scope='rowgroup';
 group.textContent=title;
 body.insertRow().append(group);
 for(const [label,...values] of rows){
  const row=body.insertRow();
  const name=document.createElement('th');
  name.scope='row';
  name.textContent=label;
  row.append(name);
  clips.forEach((clip,j)=>{
   const cell=row.insertCell();
   if(values.length===3){
    cell.textContent=values[j];
    return;
   }
   const frame=clip.events[values[0]];
   const button=document.createElement('button');
   button.type='button';
   const time=(frame/60).toFixed(3)+' 秒';
   button.textContent=time;
   button.setAttribute('aria-label','查看'+methods[j]+label+'的畫面，'+time);
   const count=document.createElement('small');
   count.textContent='第 '+frame.toLocaleString('en-US')+' 幀';
   button.append(count);
   button.onclick=()=>{
    selectClip(j,frame,false);
    $('#models').scrollIntoView({block:'start'});
    $('#play').focus({preventScroll:true});
   };
   cell.append(button);
  });
 }
 return body;
});
tabs('#topics',choice=>{
 groups.forEach((body,i)=>{body.hidden=choice!==0&&choice!==i+1});
 $('#matrix-help').hidden=choice>1;
});
