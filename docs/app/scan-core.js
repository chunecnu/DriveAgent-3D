// Counts and motion are computed entirely on the loaded validation snapshot.
import {pct,bands,bandName,tagName} from './archive.js?v=122306';
import {responseAudit} from './response-core.js';
import {analyzeRoad,boundary} from './road-core.js?v=122407';
import {levels} from './analysis.js?v=122306';

const sum=(items,fn)=>items.reduce((n,v)=>n+fn(v),0);
const xyzBins=[10,20,30,40,50,70,Infinity],densityBins=[5,10,20,50,100,Infinity];
const dense=['1–5','6–10','11–20','21–50','51–100','101+'];
const sortVolume=(a,b)=>b.fn-a.fn||b.gt-a.gt;
const empty=()=>({gt:0,tp:0,observations:0,allMissed:0});
const count=(rec,gt,tp)=>{
 rec.gt+=gt;rec.tp+=tp;rec.observations++;if(!tp)rec.allMissed++;
};
const totals=r=>({...r,fn:r.gt-r.tp,recall:pct(r.tp,r.gt),missRate:pct(r.allMissed,r.observations)});
const unique=(a,rows)=>({count:rows.length,targets:new Set(rows.filter(e=>e.id>=0).map(e=>a.key(e.f,e.c,e.id))).size,
 scenes:new Set(rows.map(e=>a.frames[e.f][0])).size});
const f1=x=>pct(2*x.tp,x.gt+x.predicted);
export function classify(a,c,j){
 if(a.actors.has(c))return a.actors.has(j)?'参与者内部':'参与者 → 环境';
 if(a.actors.has(j))return '环境 → 参与者';
 return '环境内部';
}
export function oneCase(a,e){
 const d=a.describe(e),r=a.at(e.f,e.c,e.id);
 const v=a.one(e.f,e.c,e.id);
 const pred=v.predictions?.filter(([name])=>name!==d.category)??[];
 return {...d,...(e.response?{response:e.response}:{}),...(e.path?{path:e.path,gate:e.gate}:{}),focusGT:v.gt,focusHits:v.tp,focusFN:v.fn,focusRecall:v.recall,
  wrong:pred.slice(0,4),speed:r?.[8]??null,distance:r?+Math.hypot(r[4],r[5]).toFixed(3):null,
  closing:r?.[9]??null,behavior:r?a.tags(r).map(k=>tagName[k]||k):[],
  ...(e.recovery?{recovery:e.recovery}:{}),...(e.pair?{pair:e.pair}:{}),...(e.ghost?{ghost:e.ghost}:{}),
  ...(e.sustained!=null?{priority:levels[e.priority],exposure_s:e.exposure>=0?+e.exposure.toFixed(4):null}:{})};
}
function globalCounts(a,ids,categories,stat){
 const {k}=a,names=a.m.names;
 const classes=stat.rows.map((r,c)=>({...r,c,name:names[c],f1:f1(r),wrong:a.distribution(Array.from(stat.matrix.slice(c*k,c*k+k))).filter(([v])=>v!==names[c]).slice(0,3)}));
 const selected=classes.filter(x=>categories.includes(x.c));
 const pairs=[],impact={},sceneMap=new Map(),peaks=new Uint32Array(k*k),where=new Int32Array(k*k);
 for(const f of ids){
  const s=a.frames[f][0],mat=a.frameMat(f);
  if(!sceneMap.has(s))sceneMap.set(s,{scene:s,frames:0,gt:0,tp:0,fn:0,peak:0});
  const sc=sceneMap.get(s);sc.frames++;
  let worst=0,focus=-1,miss=0;
  for(const c of categories){
   let gt=0,tp=mat[c*k+c];
   for(let i=c*k;i<(c+1)*k;i++){
    gt+=mat[i];
    if(mat[i]>peaks[i]){peaks[i]=mat[i];where[i]=f}
   }
   sc.gt+=gt;sc.tp+=tp;sc.fn+=gt-tp;miss+=gt-tp;
   if(gt-tp>worst){worst=gt-tp;focus=c}
  }
  if(miss>sc.peak){sc.peak=miss;sc.peakFrame=a.frames[f][1];sc.e={a:f,b:f,f,c:focus,id:-1,err:worst,gt:a.one(f,focus).gt,duration:0}}
 }
 for(const c of categories)for(let j=0;j<k;j++){
  const i=c*k+j,v=stat.matrix[i];
  if(!v||j===c)continue;
  const direction=classify(a,c,j),f=where[i];
  impact[direction]=(impact[direction]||0)+v;
  pairs.push({from:names[c],to:names[j],points:v,share:pct(v,classes[c].fn),direction,
   e:{a:f,b:f,f,c,id:-1,gt:a.one(f,c).gt,err:peaks[i],duration:0,pair:{to:names[j],count:peaks[i]}}});
 }
 const grouped=stat.grouped.slice(0,15).map((group,g)=>{
  const part=categories.map(c=>group[c]),gt=sum(part,r=>r.gt),tp=sum(part,r=>r.tp);
  return {label:a.m.groups[g],gt,tp,fn:gt-tp,recall:pct(tp,gt)};
 });
 const scenes=[...sceneMap.values()].sort(sortVolume);
 return {classes,selected,grouped,impact,scenes,pairs:pairs.sort((x,y)=>y.points-x.points)};
}
// For each candidate count collapse, stop following it at the next collapse, track break or window end.
function observations(a,chosen,classes,q){
 const joint=new Map(),counts=empty(),targets=new Set(),behavior=new Map(),recovery=[],pred=new Map();
 for(const track of a.tracks.values()){
  const [,c,id]=track[0];
  if(!classes.includes(c))continue;
  let last,episode,streak=0;
  for(const r of track){
   const f=r[0];if(!chosen.has(f)){episode=null;last=null;continue}
   if(last==null||!a.continuous(last,f))episode=null;
   last=f;
   const gt=r[6],tp=a.hits(r),tags=a.tags(r),ok=a.match(r,q);
   if(tags.includes('occlusion')){
    episode=null;
    if(ok){
     episode={a:f,b:f,f,c,id,gt,err:gt-tp,duration:0,recovery:{drop:a.frames[f][1],restored:null,stable:null,confirmed:null,delay_s:null}};
     recovery.push(episode);streak=0;
    }
   }else if(episode){
    const u=episode.recovery;
    if(u.restored==null&&tags.includes('reappear')){u.restored=a.frames[f][1];episode.restored=f}
    episode.b=f;episode.duration=a.frames[f][2]-a.frames[episode.a][2];
    episode.gt+=gt;episode.err+=gt-tp;
    if(u.restored!=null){
     streak=tp*2>=gt?streak+1:0;
     if(streak===3){
      u.stable=a.frames[f-2][1];u.confirmed=a.frames[f][1];
      u.delay_s=+(a.frames[f-2][2]-a.frames[episode.restored][2]).toFixed(4);
      episode=null;
     }
    }
   }
   if(!ok)continue;
   targets.add(a.key(f,c,id));count(counts,gt,tp);
   const d=xyzBins.findIndex(v=>Math.hypot(r[4],r[5])<v),z=densityBins.findIndex(v=>gt<=v);
   const key=[c,d,r[11],z].join('/');
   if(!joint.has(key))joint.set(key,{category:a.m.names[c],distance:a.m.groups[d],speed:bandName[bands.indexOf(r[11])]??'未知',density:dense[z],...empty()});
   const b=joint.get(key);count(b,gt,tp);
   if(gt>tp&&(!b.e||gt-tp>b.e.err))b.e={a:f,b:f,f,c,id,gt,err:gt-tp,duration:0};
   for(const num of r[7][a.mi]){
    const to=num%a.k;
    if(to===c)continue;
    const name=a.m.names[c]+' → '+a.m.names[to];
    pred.set(name,(pred.get(name)||0)+Math.floor(num/a.k));
   }
   for(const tag of tags){
    if(!behavior.has(tag))behavior.set(tag,{tag,behavior:tagName[tag]||tag,...empty()});
    count(behavior.get(tag),gt,tp);
   }
  }
 }
 const jointRows=[...joint.values()].map(totals).sort(sortVolume);
 return {cohort:{...totals(counts),targets:targets.size,confusion:[...pred].sort((x,y)=>y[1]-x[1])},
  joint:jointRows,behavior:[...behavior.values()].map(totals).sort(sortVolume),
  recovery:recovery.sort((e,t)=>(t.recovery.delay_s??-1)-(e.recovery.delay_s??-1)||t.err-e.err)};
}
export function scan(a,input,notify=()=>{}){
 const {range={},filters={},categories=[]}=input,ids=a.scope(range);
 if(!ids.length)throw Error('选定场景和帧段没有可评测帧。');
 const classes=categories.length?[...new Set(categories)]:a.m.names.map((_,i)=>i);
 if(classes.some(c=>!Number.isInteger(c)||!a.m.names[c]))throw Error('此归档缺少所选类别。');
 if((filters.near??0)>=(filters.far??Infinity)||(filters.points??1)>(filters.maxPoints??Infinity)||
    (filters.minSpeed??0)>=(filters.maxSpeed??Infinity))throw Error('距离、速度或点数区间无交集。');
 const chosen=new Set(ids),q={...filters,classes,strict:true};
 notify('汇总逐帧混淆矩阵与场景分布',35);
 const stat=a.aggregate(ids),global=globalCounts(a,ids,classes,stat);
 const {grouped,impact,selected,pairs,scenes}=global;
 const names=classes.map(c=>a.m.names[c]);
 const metrics={dataset:a.ds,model:a.model,revision:a.m.version,models:a.m.models,scope:{range,filters,categories:names},
  scenes:scenes.length,frames:ids.length,totalFrames:a.frames.length,points:stat.points,miou:stat.miou,accuracy:stat.accuracy,
  gt:sum(selected,r=>r.gt),fn:sum(selected,r=>r.fn),classes:global.classes,grouped,impact};
 metrics.recall=pct(metrics.gt-metrics.fn,metrics.gt);
 notify('归并重叠区间，按实例帧去重',47);
 const events=a.search(ids,{...q,tab:'events'});
 const rawCount=sum(events,e=>e.raw),missed=sum(events,e=>e.err);
 const contribution=new Map();
 for(const e of events){const k=a.key(e.f,e.c,e.id);contribution.set(k,(contribution.get(k)||0)+e.err)}
 const top=[...contribution.values()].sort((x,y)=>y-x);
 metrics.incidents={...unique(a,events),rawCount,missed,coverage:pct(missed,metrics.fn),reduction:pct(rawCount-events.length,rawCount),
   topFiveShare:pct(sum(top.slice(0,5),v=>v),missed)};
 const raw=a.search(ids,{...q,tab:'raw'});
 const rules=a.m.rules.map((name,i)=>({name,rule:i+1,count:0}));
 for(const e of raw)for(let i=0;i<16;i++)if(e.bits&(1<<i))rules[i].count++;
 // BC-17 is evaluated on observations, never summed into the 16 archived rules.
 const any=a.search(ids,{...q,tab:'events',rule:17});
 rules[16].count=any.length;
 metrics.rules=rules;
 notify('核对速度、密度、行为与恢复时间',60);
 const {cohort,joint,behavior,recovery}=observations(a,chosen,classes,filters);
 metrics.cohort=cohort;metrics.behavior=behavior;
 const delays=recovery.map(e=>e.recovery.delay_s).filter(v=>v!=null).sort((x,y)=>x-y);
 metrics.recovery={possible:recovery.length,restored:recovery.filter(e=>e.recovery.restored!=null).length,
  confirmed:delays.length,median_s:delays.length?+(0.5*(delays[(delays.length-1)>>1]+delays[delays.length>>1])).toFixed(4):null};
 notify('筛查持续漏分、动静态错分与跨模型共性',78);
 const severity=a.search(ids,{...q,tab:'severity',order:'priority'});
 const sustained=severity.filter(e=>e.sustained>=.5);
 const complete=a.search(ids,{...q,tab:'motion',complete:true,order:'frames'});
 const motion=a.search(ids,{...q,tab:'motion',order:'priority'});
 const shared={...q,tab:'common',far:filters.far??30,minFrames:filters.minFrames??3,order:'frames'};
 const common=a.m.models.length>1?a.search(ids,shared):[];
 metrics.risk={low:severity.length,sustained:sustained.length,priority:levels.map((name,i)=>[name,severity.filter(e=>e.priority===i).length])};
 metrics.common=a.m.models.length>1?{...unique(a,common),far:shared.far,minFrames:shared.minFrames}:null;
 metrics.complete=unique(a,complete);
 metrics.motion=unique(a,motion);
 notify('投影实驶路径，核对筛选差集与感知边界',87);
 const data=analyzeRoad(a,ids,classes,filters,severity,input.road);
 metrics.road=data.road;
 const targets=classes.filter(c=>a.traffic.has(c));
 const subject=targets.includes(input.subject)?input.subject:targets.find(c=>/^(person|pedestrian)$/.test(a.m.names[c]))??targets[0];
 if(subject!=null){
  metrics.boundary={...boundary(a,chosen,[subject],filters,data.road.opts.target),category:a.m.names[subject],c:subject,gt:global.classes[subject].gt};
 }
 const responses=responseAudit(a,severity,chosen,data.road.opts);
 metrics.response=responses.summary;
 const lists={...responses.lists,...data.lists,sustained,severity,events,motion,complete,common,recovery,raw,any,
  frames:scenes.filter(r=>r.e).map(r=>r.e),pairs:pairs.map(r=>r.e),joint:joint.filter(r=>r.e).map(r=>r.e)};
 const without=({e,...r})=>r;
 const summary={...metrics,scenesTable:scenes.map(without),pairs:pairs.map(without),joint:joint.map(without),
  counts:Object.fromEntries(Object.entries(lists).map(([k,v])=>[k,v.length]))};
 return {summary,lists,ids,chosen};
}
export function evidence(a,e,f=e.f,lower=0,upper=a.m.count-1){
 const v=a.one(f,e.c,e.id);
 const frames=[];
 for(let i=Math.max(e.a-2,f-8,lower);i<=Math.min(upper,(e.reviewEnd??e.b)+2,f+8);i++){
  if(a.frames[i][0]!==a.frames[f][0])continue;
  const r=a.one(i,e.c,e.id);frames.push([r.frame,r.gt??null,r.tp??null,r.recall??null]);
 }
 return {case:oneCase(a,e),current:v,frames,comparison:e.id<0?null:a.m.models.map((name,i)=>{
  const u=a.one(f,e.c,e.id,i);return [name,u.tp??null,u.gt??null,u.predictions??[]];
 })};
}
