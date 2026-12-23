// Fixed-anchor retrospective path. Positions are transformed in 3D before XY projection.
import {aligned} from './analysis.js?v=122306';
import {pct} from './archive.js?v=122306';
export const defaults={seconds:3,width:2,cut:5,span:.5,target:90};
export function settings(p={}){
 const s={...defaults,...p};
 if(![1,2,3,5].includes(s.seconds)||![1.5,2,2.5].includes(s.width)||
  !Number.isInteger(s.cut)||s.cut<1||s.cut>10000||!Number.isFinite(s.span)||s.span<0||s.span>60||
  !Number.isFinite(s.target)||s.target<1||s.target>100)throw Error('请核对路径窗口、半宽、点数、时长和召回目标。');
 return s;
}
const origin={4:0,5:0,13:0};
const poseOK=p=>p?.length===12&&p.every(Number.isFinite);
const length=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1]);
export function pathAt(a,f,H,chosen){
 const b=a.frames[f],way=[[0,0,0,0]];
 if(!poseOK(b[4]))return null;
 let distance=0;
 for(let j=f+1;j<a.frames.length;j++){
  const r=a.frames[j];
  if(!chosen.has(j)||!a.continuous(j-1,j)||!poseOK(r[4]))return null;
  const prev=way.at(-1),dt=r[2]-b[2],xyz=aligned(origin,r[4],b[4]);
  const u=Math.min(1,(H-prev[2])/(dt-prev[2]));
  const pt=[0,1,2].map(k=>{const before=prev[k===2?3:k];return before+(xyz[k]-before)*u});
  distance+=length(prev,pt);
  way.push([pt[0],pt[1],Math.min(dt,H),pt[2]]);
  if(dt>=H)return {way,distance};
 }
 return null;
}
export function project(x,y,way){
 let d=Infinity,t=null,px,py;
 const candidates=[];
 for(let j=1;j<way.length;j++){
  const [ax,ay,at]=way[j-1],[bx,by,bt]=way[j],u=bx-ax,v=by-ay,L=u*u+v*v;
  const z=L?Math.max(0,Math.min(1,((x-ax)*u+(y-ay)*v)/L)):0;
  const X=ax+u*z,Y=ay+v*z,r=Math.hypot(x-X,y-Y),s=at+z*(bt-at);
  if(r<d){d=r;t=s;px=X;py=Y}
  candidates.push([r,s]);if(!L)candidates.push([r,bt]);
 }
 const ambiguous=candidates.some(([r,s])=>r<=d+.01&&Math.abs(t-s)>.1);
 return {d,t,px,py,ambiguous,interior:!ambiguous&&t>0&&t<way.at(-1)[2]};
}
function environment(a,r){
 let n=0;
 for(const v of r[7][a.mi])if(!a.actors.has(v%a.k))n+=Math.floor(v/a.k);
 return n;
}
// Always retain the original event ID. A longest duration of zero is valid for one frame.
export function gateSpan(a,e,cut,span){
 let begin=null,best=-1,first=null,last=null,breakAt=null;
 for(let i=e.a;i<=e.b;i++){
  const r=a.at(i,e.c,e.id);
  if(r&&r[6]>=cut&&environment(a,r)*2>r[6]){
   begin??=i;
   const dt=a.frames[i][2]-a.frames[begin][2];
   if(dt>best){best=dt;first=begin;last=i}
  }else{
   breakAt??={frame:a.frames[i][1],reason:!r?'缺观测':r[6]<cut?'真值点不足':'错入环境未过半'};
   begin=null;
  }
 }
 return {pass:best>=span,seconds:best<0?null:best,first:first==null?null:a.frames[first][1],
  last:last==null?null:a.frames[last][1],breakAt:best>=span?null:breakAt??{frame:a.frames[e.b][1],reason:'连续时长不足'}};
}
export function pathFacts(a,e,route,options,chosen){
 const {width,seconds}=options,F=a.frames,b=F[e.a];
 if(!route)return {reason:'window'};
 if(route.distance<1)return {reason:'stopped'};
 const rows=[];
 let streak=0,stable=null,confirmed=null,entry=null,nearest=null,when=null,end=e.b,seen=false;
 for(let f=e.a;f<F.length&&chosen.has(f);f++){
  const stamp=F[f][2]-b[2];
  if(stamp>seconds||f>e.a&&!a.continuous(f-1,f))break;
  const r=a.at(f,e.c,e.id);
  if(!r||!Number.isFinite(r[13]))break;
  const tp=a.hits(r),gt=r[6],p=aligned(r,F[f][4],b[4]);
  const q=project(p[0],p[1],route.way);
  const v={f,n:F[f][1],gt,tp,at:stamp,dist:Math.hypot(r[4],r[5]),offset:q.d,
   delta:q.interior?q.t-stamp:null,ambiguous:q.ambiguous,x:p[0],y:p[1],px:q.px,py:q.py,env:environment(a,r)};
  rows.push(v);
  if(f<=e.b){
   seen=true;
   if(q.d<=width){
    entry??=v;
    if(!nearest||v.dist<nearest.dist)nearest=v;
    if(v.delta!=null&&(!when||Math.abs(v.delta)<Math.abs(when.delta)))when=v;
   }
  }
  if(tp*2<gt){streak=0;stable=confirmed=null}
  else if(++streak===3){stable=rows.at(-3);confirmed=v}
  if(f>=e.b&&confirmed){end=f;break}
  if(f>e.b)end=f;
 }
 if(!seen)return {reason:'unobserved'};
 const near=when!=null&&Math.abs(when.delta)<=.5;
 return {reason:entry?'inside':'outside',entry:entry?.n,initial:entry?.f===e.a,nearest:nearest?.n,nearest_m:nearest?.dist,
  timing:when?.n,delta:when?.delta,near,ambiguous:rows.some(r=>r.ambiguous),stable:stable?.n,confirmed:confirmed?.n,
  delay:confirmed&&entry?confirmed.at-entry.at:null,focus:(near?when:entry)?.f,end,rows,way:route.way};
}
const bins=[10,20,30,40,50,70,Infinity],dens=[5,10,20,50,100,Infinity];
const cell=()=>({gt:0,tp:0,n:0,miss:0,ids:new Set(),blocks:new Map()});
function add(cell,a,r,h){
 const f=r[0],key=a.ds==='semantickitti'?Math.floor(a.frames[f][1]/100):a.frames[f][0];
 const b=cell.blocks.get(key)||[0,0];b[0]+=h;b[1]+=r[6];cell.blocks.set(key,b);
 cell.n++;cell.tp+=h;cell.gt+=r[6];cell.miss+=Number(!h);cell.ids.add(a.key(f,r[1],r[2]));
}
export function summarize(z,target){
 const {gt,tp,n,miss}=z,k=z.blocks.size,targets=z.ids.size;
 let lo=null,hi=null,status=n?'不足':'空';
 if(n>=30&&targets>=5&&k>=5){
  const values=[...z.blocks].sort(([x],[y])=>String(x).localeCompare(String(y))).map(e=>e[1]);
  const a=new Float64Array(1000);let seed=1287;
  for(let i=0;i<a.length;i++){
   let t=0,g=0;
   for(let j=0;j<k;j++){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    const pair=values[Math.floor(seed*k/4294967296)];t+=pair[0];g+=pair[1];
   }
   a[i]=t/g*100;
  }
  a.sort();lo=a[24];hi=a[974];
  status=lo>=target&&100*tp/gt>=target?'通过':hi<target&&100*tp/gt<target?'未达':'不确定';
 }
 return {n,miss,gt,tp,targets,blocks:k,lo,hi,status,recall:pct(tp,gt),missPct:pct(miss,n)};
}
function dist(r){return Math.hypot(r[4],r[5])}
export function boundary(a,chosen,classes,q,target){
 const M=Array.from({length:42},cell),B=Array.from({length:7},cell);
 const approach={segments:0,insufficient:0,unconfirmed:0,fromStart:0},first=[],third=[];
 for(const track of a.tracks.values()){
  if(!classes.includes(track[0][1]))continue;
  let prev=null,run=[];
  const flush=()=>{
   if(!run.length)return;
   if(run.length<3)approach.insufficient++;
   else{
    approach.segments++;let n=0,found=false;
    for(const r of run){
     n=a.hits(r)*2>=r[6]?n+1:0;
     if(n===3){const b=run[run.indexOf(r)-2];first.push(dist(b));third.push(dist(r));found=true;
      if(b===run[0])approach.fromStart++;break}
    }
    if(!found)approach.unconfirmed++;
   }
   run=[];
  };
  for(const r of track){
   const f=r[0];if(!chosen.has(f)||!a.match(r,q)){flush();prev=null;continue}
   const h=a.hits(r),d=bins.findIndex(x=>dist(r)<x),j=dens.findIndex(x=>r[6]<=x);
   add(M[d*6+j],a,r,h);add(B[d],a,r,h);
   if(prev&&a.continuous(prev[0],f)&&dist(r)<dist(prev)){
    if(!run.length)run.push(prev);run.push(r);
   }else flush();
   prev=r;
  }
  flush();
 }
 function quantiles(xs){
  xs.sort((a,b)=>a-b);
  return [.1,.5,.9].map(p=>{
   if(!xs.length)return null;
   const i=(xs.length-1)*p,l=Math.floor(i);return xs[l]+(xs[Math.ceil(i)]-xs[l])*(i-l);
  });
 }
 approach.start=quantiles(first);approach.confirm=quantiles(third);
 const cells=M.map(z=>summarize(z,target)),bands=B.map(z=>summarize(z,target));
 const constrained=q.near>0||q.far!=null;
 let pass=0;
 for(const [i,b] of bands.entries()){
  if(pass===i&&b.status==='通过')pass++;
  const line=cells.slice(i*6,i*6+6);let k=6;
  while(k&&line[k-1].status==='通过')k--;
  b.minPoints=k<=4&&!(q.points>1||q.maxPoints!=null)?[1,6,11,21,51][k]:null;
 }
 return {target,bands,cells,approach,supported:constrained?null:pass};
}
// Sample the full track population as a separate control. Contiguous successes
// are collapsed per identity. Do not divide these by the anchored low-recall events.
export function analyzeRoad(a,ids,classes,filters,low,input={}){
 const opts=settings(input),chosen=new Set(ids),routes=new Map(),F=a.frames;
 const route=f=>{
  if(!routes.has(f))routes.set(f,pathAt(a,f,opts.seconds,chosen));
  return routes.get(f);
 };
 const lists={sensitive:[],path:[],timely:[],short:[],outside:[],unavailable:[],both:[],onlyPath:[],onlyOld:[],
  added:[],removed:[],retained:[],control:[],recovered:[],initial:[],apart:[]};
 const counts={window:0,stopped:0,unobserved:0,outside:0,inside:0,ambiguous:0,below:0};
 const identities=new Set(),trialTimes=[];
 for(const e of low){
  const p=pathFacts(a,e,route(e.a),opts,chosen);
  const {rows,way,focus,end,...detail}=p;
  const trial=gateSpan(a,e,opts.cut,opts.span);
  trialTimes.push(trial.seconds);
  const old=e.sustained>=.5;
  const entry={...e,path:detail,gate:{trial,baseline:gateSpan(a,e,10,.5)},reviewEnd:end};
  if(trial.seconds>=.48&&trial.seconds<.52)lists.sensitive.push(entry);
  if(trial.pass||old)lists[trial.pass?(old?'retained':'added'):'removed'].push(entry);
  counts[p.reason]++;
  if(p.reason==='inside'){
   const hit={...entry,f:focus};
   lists.path.push(hit);identities.add(a.key(e.a,e.c,e.id));
   if(p.ambiguous)counts.ambiguous++;
   if(rows.filter(r=>r.f<=e.b&&r.offset<=opts.width).every(r=>r.gt<10))counts.below++;
   if(p.near)lists.timely.push(hit);
   if(p.delta!=null&&!p.near)lists.apart.push(hit);
   if(p.initial)lists.initial.push(hit);
   if(e.duration<.5)lists.short.push(hit);
   lists[old?'both':'onlyPath'].push(hit);
  }else if(p.reason==='outside'){
   lists.outside.push(entry);if(old)lists.onlyOld.push(entry);
  }else lists.unavailable.push(entry);
 }
 const all={observations:0,eligible:0,inside:0,miss:0,tp:0,gt:0};
 for(const tr of a.tracks.values()){
  const [,c,id]=tr[0];if(!classes.includes(c)||!a.traffic.has(c))continue;
  let prev,segment,priorFail=false,streak=0;
  for(const r of tr){
   const f=r[0];
   if(!chosen.has(f)||!a.match(r,filters)){prev=null;continue}
   if(prev==null||!a.continuous(prev,f)){segment=null;priorFail=false;streak=0}
   prev=f;all.observations++;
   const u=route(f),gt=r[6],tp=a.hits(r);
   if(tp*2<=gt){priorFail=true;streak=0}else streak++;
   if(!u||u.distance<1||!Number.isFinite(r[13])){segment=null;continue}
   all.eligible++;
   const v=project(r[4],r[5],u.way);
   if(v.d>opts.width){segment=null;continue}
   all.inside++;all.gt+=gt;all.tp+=tp;
   if(tp*2<=gt){all.miss++;segment=null;continue}
   if(!segment){
    segment={a:f,b:f,c,id,f,gt:0,err:0,duration:0,path:{reason:'control',entry:F[f][1],recovered:priorFail&&streak>=3}};
    lists.control.push(segment);
    if(segment.path.recovered)lists.recovered.push(segment);
   }
   segment.gt+=gt;segment.err+=gt-tp;segment.b=f;segment.duration=F[f][2]-F[segment.a][2];
  }
 }
 const listCounts=Object.fromEntries(Object.entries(lists).map(([name,arr])=>[name,arr.length]));
 const durations=[.48,.50,.52].map(t=>[t,trialTimes.filter(v=>v>=t).length]);
 const road={opts,counts,durations,all,ids:identities.size,listCounts,low:low.length,eligible:counts.inside+counts.outside,
  disabledOld:lists.unavailable.filter(e=>e.gate.baseline.pass).length,
  trial:lists.retained.length+lists.added.length,original:lists.retained.length+lists.removed.length};
 return {lists,road};
}
export function overlay(a,e,f,chosen,opts){
 const b=a.frames[e.a],here=a.frames[f],u=pathAt(a,e.a,opts.seconds,chosen);
 if(!u||u.distance<1||!poseOK(here[4]))return null;
 const projectHere=(x,y,z)=>aligned({4:x,5:y,13:z},b[4],here[4]);
 const way=u.way.map(([x,y,t,z])=>[...projectHere(x,y,z),t]);
 const r=a.at(f,e.c,e.id),pos=r&&Number.isFinite(r[13])?aligned(r,here[4],b[4]):null;
 const foot=pos&&project(...pos.slice(0,2),u.way);
 return {way,foot:foot?projectHere(foot.px,foot.py,0):null,offset:foot?.d,
  elapsed:here[2]-b[2],width:opts.width,anchor:b[1],inside:foot?foot.d<=opts.width:null,
  delta:foot?.interior?foot.t-(here[2]-b[2]):null,ambiguous:foot?.ambiguous??null};
}
// Any associated object can be chosen, including successful controls.
export function anchored(a,run,{scene,uid,anchor}){
 const prefix=String(uid||'').trim().toLowerCase();
 if(!prefix||!Number.isInteger(anchor))throw Error('请填写实例 ID 和起始帧。');
 const f=run.ids.find(i=>a.frames[i][0]===scene&&a.frames[i][1]===anchor);
 if(f==null)throw Error('起点不在当前场景帧段内，请扩大选择范围。');
 const matches=a.byFrame[f]?.filter(r=>String(a.obj.uids[r[2]]).toLowerCase().startsWith(prefix)&&run.summary.scope.categories.includes(a.m.names[r[1]]));
 if(matches?.length!==1)throw Error('所选真值类别和起始帧内未找到唯一实例，请核对编号。');
 const [,c,id]=matches[0],opts=run.summary.road.opts,e={a:f,b:f,f,c,id,gt:0,err:0,duration:0};
 for(let j=f;run.chosen.has(j)&&a.frames[j][2]-a.frames[f][2]<=opts.seconds;j++){
  if(j>f&&!a.continuous(j-1,j))break;
  const r=a.at(j,c,id);if(!r)break;
  e.gt+=r[6];e.err+=r[6]-a.hits(r);e.b=j;e.duration=a.frames[j][2]-a.frames[f][2];
 }
 const {rows,way,focus,end,...path}=pathFacts(a,e,pathAt(a,f,opts.seconds,run.chosen),opts,run.chosen);
 return {...e,path};
}
