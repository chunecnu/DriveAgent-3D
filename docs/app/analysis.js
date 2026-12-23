import {pct} from './archive.js?v=122301';
export const levels=['前向持续暴露','过半错入环境','跨类别族混淆','同类族混淆'];
export const gate='召回率 ≤ 50% 形成同实例低召回片段。其中连续每帧至少 10 个真值点、超过一半错入环境，首末时间差 ≥ 0.5 秒，记为持续失效。';
export const topGate='在持续失效条件上，还要连续满足前方 0–30 米、左右各 2 米、自车行驶且接近速度 ≥ 0.5 m/s 达 0.5 秒。仅用于复核排序。';
export function incidentSummary(a,ids,rows,c){
 const keys=new Map(),seen=new Set();
 let raw=0,missed=0;
 for(const e of rows){
  if(e.id<0)continue;
  raw+=e.raw;missed+=e.err;
  const key=a.key(e.f,e.c,e.id);keys.set(key,(keys.get(key)||0)+e.err);seen.add(a.frames[e.f][0]);
 }
 const all=a.aggregate(ids),fn=c>=0?all.rows[c].fn:all.rows.reduce((v,r)=>v+r.fn,0),largest=Array.from(keys.values()).sort((x,y)=>y-x);
 const inScope=new Set(ids.map(f=>a.frames[f][0])).size;
 return {raw,events:rows.length,distinctTargets:keys.size,affectedScenes:seen.size,selectedScenes:inScope,validFrames:ids.length,points:all.points,
  missed,totalMissedInClass:fn,coveragePct:pct(missed,fn),top1SharePct:pct(largest[0]||0,missed),top5SharePct:pct(largest.slice(0,5).reduce((v,x)=>v+x,0),missed),
  reductionPct:pct(raw-rows.length,raw),scopeNote:'分母为选定帧范围内该类别的全部漏分点，未按实例筛选缩小分母。重复帧不作为独立样本。'};
}
export function severitySummary(a,ids,filters={}){
 const rows=a.search(ids,{...filters,tab:'severity',c:-1});
 const groups=new Map();
 let sustained=0;
 const priorities=Object.fromEntries(levels.map(k=>[k,0]));
 for(const e of rows){
  priorities[levels[e.priority]]++;
  if(e.sustained<.5)continue;
  sustained++;
  const name=a.m.names[e.c],key=name+' → '+e.major;
  const group=groups.get(key)??{name:key,events:0,ids:new Set(),scenes:new Set(),lost:0,example:e};
  group.events++;group.ids.add(a.key(e.f,e.c,e.id));group.scenes.add(a.frames[e.f][0]);group.lost+=e.lost;
  const b=group.example;
  if(e.sustained>b.sustained||e.sustained===b.sustained&&e.lost>b.lost)group.example=e;
  groups.set(key,group);
 }
 const topics=Array.from(groups.values(),g=>({...g,ids:g.ids.size,scenes:g.scenes.size})).sort((x,y)=>y.ids-x.ids||y.events-x.events);
 return {lowRecall:rows.length,sustained,priorities,topics,thresholds:gate,highest:topGate};
}
export function evidenceSummary(a,res){
 return {...res,topics:res.topics.slice(0,6).map(t=>({...t,example:a.describe(t.example)}))};
}
export function frameComparison(a,f,cloud,c,ref=-1){
 if(!cloud||cloud[0].length!==a.frames[f][3])return null;
 const gt=cloud[4],cur=cloud[5+a.mi],output=[];
 for(let m=0;m<a.m.models.length;m++){
  if(m===a.mi||ref>=0&&ref!==m)continue;
  const other=cloud[5+m];
  const r={reference:a.m.models[m],repaired:0,regressed:0,remainWrong:0,bothCorrect:0,referenceTP:0,selectedTP:0,categoryGT:0};
  for(let j=0;j<gt.length;j++){
   if(gt[j]<0)continue;
   const now=gt[j]===cur[j],before=gt[j]===other[j];
   if(now&&before)r.bothCorrect++;else if(now)r.repaired++;else if(before)r.regressed++;else r.remainWrong++;
   if(gt[j]===c){r.categoryGT++;r.referenceTP+=before;r.selectedTP+=now}
  }
  output.push(r);
 }
 return output;
}
export function aligned(row,source,here){
 if(!source||!here||row[13]==null)return null;
 const [x,y,z]=[row[4],row[5],row[13]];
 const d=[0,4,8].map(i=>source[i]*x+source[i+1]*y+source[i+2]*z+source[i+3]-here[i+3]);
 return [0,1,2].map(i=>here[i]*d[0]+here[i+4]*d[1]+here[i+8]*d[2]);
}
export function longestMiss(a,f,c,id,mi){
 const tr=a.track(f,c,id);let start=null,best=null,last=null;
 for(const r of tr){
  const i=r[0];
  if(a.hits(r,mi)){start=null;continue}
  if(start==null||!a.continuous(last,i))start=i;
  last=i;
  if(!best||best.frames<i-start+1)best={first:a.frames[start][1],last:a.frames[i][1],frames:i-start+1,span_s:+(a.frames[i][2]-a.frames[start][2]).toFixed(4)};
 }
 return best;
}
