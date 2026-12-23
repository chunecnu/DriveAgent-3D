// Unlabelled selection. Only prediction-derived statistics and acquisition metadata enter rank().
export const modes={mix:'综合信号',vote:'多模型分歧',time:'跨帧变化',aux:'框与轨迹',uncertain:'低置信度'};
const pct=(a,b)=>b?+(100*a/b).toFixed(2):null;
const bounded=(n,lo,hi)=>{if(!Number.isInteger(n)||n<lo||n>hi)throw Error('预算为 1–1000，每场上限为 0–1000。');return n};
function choose(pool,k,cap){
 const used=new Map(),picked=[];
 for(const w of pool){
  const n=used.get(w.scene)||0;
  if(cap&&n>=cap)continue;
  used.set(w.scene,n+1);picked.push(w);
  if(picked.length>=k)break;
 }
 return picked;
}
function feature(counts,adj,box,mode,confidence,modelCount){
 const [points,votes,split,seen,change,weak,unique,absent]=counts;
 const [tracks,inside,conflicts,links,jumps,flips]=box||[0,0,0,0,0,0];
 const vote=.8*Math.max(unique/(points+15),absent/(points+absent+15))+.2*(votes+.5*split)/(points+30)/1.5;
 const parts={vote,time:adj?change/(seen+20):0,
  aux:Math.max(conflicts/(inside+1),adj?Math.max(jumps,flips)/(links+1):0),uncertain:confidence?weak/(points+30):0};
 // Two-model disagreement has no majority witness. Saturate its contribution
 // and keep motion-only and votes-only ablations available without re-ranking by GT.
 const merged=1-(1-(modelCount===2 ? .5 : .8)*vote)*(1-.70*parts.time)*(1-.4*parts.aux)*(1-parts.uncertain);
 const score=mode==='mix'?merged:parts[mode];
 return {score:+(100*score).toFixed(4),points,votes,split,unique,absent,seen:adj?seen:0,change:adj?change:0,
  tracks,inside,conflicts,links:adj?links:0,jumps:adj?jumps:0,flips:adj?flips:0,weak:confidence?weak:null,
  reason:Object.keys(parts).filter(k=>parts[k]>0&&(mode==='mix'||mode===k)).sort((a,b)=>parts[b]-parts[a])};
}
export function rank(meta,frames,ids,classes,mi,signals,aux,options={}){
 const {budget=100,cap=0,mode='mix'}=options;
 bounded(budget,1,1000);bounded(cap,0,1000);
 if(!Object.hasOwn(modes,mode)||mode==='aux'&&!aux||mode==='uncertain'&&!signals.confidence||mode==='vote'&&meta.models.length<2)throw Error('当前归档没有所需信号。');
 if(signals.schema!==2||signals.dataset!==meta.dataset||signals.version!==meta.version||
   JSON.stringify(signals.names)!==JSON.stringify(meta.names)||JSON.stringify(signals.models)!==JSON.stringify(meta.models)||
   signals.rows.length!==frames.length||aux&&aux.length!==frames.length)throw Error('预测特征与当前归档版本、模型或帧数不一致。');
 if(!classes.length)throw Error("所选归档无交通参与者类别。请单独选择类别。");
 const blocks=[];let q,last,prev=-2;
 for(const f of ids){
  const [scene,n,t]=frames[f];
  const adj=f===prev+1&&scene===last?.[0]&&n===last[1]+1&&t>last[2]&&t-last[2]<=meta.gap;
  if(!adj||t-q.t>=2){
   q={scene,first:n,a:f,t,peak:null};blocks.push(q);
  }
  q.last=n;q.b=f;
  for(const c of classes){
   const u=signals.rows[f]?.[mi]?.[c];
   if(!Array.isArray(u)||u.length!==8||!u.every((x,i)=>Number.isSafeInteger(x)&&x>=0&&x<=(i===7?frames[f][3]-u[0]:u[0]))||u[2]>u[1]||u[4]>u[3]||u[0]>frames[f][3])throw Error('候选特征不完整。');
   const stats=feature(u,adj,aux?.[f]?.[c],mode,signals.confidence,meta.models.length);
   if(!q.peak||stats.score>q.peak.score)q.peak={...stats,c,category:meta.names[c],frame:n,f};
  }
  last=frames[f];prev=f;
 }
 const order=blocks.filter(q=>q.peak.score>0).sort((x,y)=>y.peak.score-x.peak.score||x.a-y.a);
 const selected=choose(order,budget,cap),windows=selected.map(({scene,first,last,peak})=>({scene,first,last,...peak}));
 const info={masked:signals.masked||0,budget,cap,mode,classes:classes.map(c=>meta.names[c]),model:meta.models[mi],models:meta.models.length,
  frames:ids.length,blocks:blocks.length,candidates:order.length,scenes:new Set(selected.map(w=>w.scene)).size,
  aux:!!aux,confidence:!!signals.confidence,windows};
 return {blocks,selected,info,classes,at(index,n){
  const w=selected[index],f=w&&w.a+n-w.first;
  if(!w||!Number.isInteger(f)||f<w.a||f>w.b)throw Error('当前片段没有这一帧，请在本段范围内切换。');
  const c=w.peak.c,prev=frames[f-1],row=frames[f];
  const adj=prev&&prev[0]===row[0]&&prev[1]+1===row[1]&&row[2]>prev[2]&&row[2]-prev[2]<=meta.gap&&ids.includes(f-1);
  return {frame:n,category:meta.names[c],...feature(signals.rows[f][mi][c],adj,aux?.[f]?.[c],mode,signals.confidence,meta.models.length)};
 }};
}
// Only after locking the ranking. A positive is ANY supported failure in the chosen classes in the clip.
// Separately count exact matches on the proposed peak frame AND class, without giving those labels to rank().
export function checkFrame(a,f,c){
 const k=a.k,h=a.frameMat(f);
 let gt=0,pred=0;
 const tp=h[c*k+c];
 for(let j=0;j<k;j++){gt+=h[c*k+j];pred+=h[j*k+c]}
 const fn=gt>=20&&5*tp<=gt,fp=pred>=20&&5*tp<=pred;
 return {frame:a.frames[f][1],category:a.m.names[c],gt,pred,tp,hit:fn||fp,fn,fp};
}
export function reveal(run,a){
 const {blocks,selected,classes}=run,check=(f,c)=>checkFrame(a,f,c);
 const positives=new Map();
 for(const w of blocks)outer:for(let f=w.a;f<=w.b;f++)for(const c of classes){
  const item=check(f,c);if(item.hit){positives.set(w,item);break outer}
 }
 const details=selected.map(w=>({peak:check(w.peak.f,w.peak.c),firstHit:positives.get(w)||null}));
 const hits=details.filter(v=>v.firstHit).length,exact=details.filter(v=>v.peak.hit).length,n=selected.length;
 let seed=1224;const rng=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
 const samples=[];
 for(let r=0;r<100&&n;r++){
  const pool=blocks.slice();
  for(let i=pool.length-1;i;i--){const j=Math.floor(rng()*(i+1));[pool[i],pool[j]]=[pool[j],pool[i]]}
  samples.push(choose(pool,n,run.info.cap).filter(w=>positives.has(w)).length);
 }
 const mean=n?samples.reduce((s,v)=>s+v,0)/samples.length:null;
 return {positives:positives.size,hits,exact,n,precision:pct(hits,n),recall:pct(hits,positives.size),random:pct(mean,n),
  lift:mean?+(hits/mean).toFixed(3):null,seed:1224,draws:samples.length,details};
}
