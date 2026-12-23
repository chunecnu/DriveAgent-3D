import {pct} from './archive.js?v=122306';
// Match semantics explicitly, never pool mIoU across incompatible class sets.
export const equivalents={pedestrian:'行人',car:'汽车',truck:'卡车',bicycle:'自行车',motorcycle:'摩托车'};
export const canonical=(ds,name)=>ds==='semantickitti'&&name==='pedestrian'?'person':name;
const cuts=[10,20,30,40,50,70,Infinity],bins=[5,10,20,50,100,Infinity];
function quantile(x,p){
 if(!x.length)return null;
 const at=p*(x.length-1),i=Math.floor(at);
 return +(x[i]+(x[Math.ceil(at)]-x[i])*(at-i)).toFixed(4);
}
function describe(list){
 list.sort((x,y)=>x-y);
 return {n:list.length,p10:quantile(list,.1),p50:quantile(list,.5),p90:quantile(list,.9)};
}
// Simulate the visibility of observed zero-hit runs when reviewing every k-th
// evaluated frame. Average all k possible starts, without rerunning inference.
export function sampleReview(lengths){
 return [1,2,3,5,10].map(stride=>{
  const retained=lengths.reduce((s,n)=>s+Math.min(stride,n),0);
  return {stride,episodes:lengths.length,visiblePct:pct(retained,stride*lengths.length),
   hiddenPct:pct(stride*lengths.length-retained,stride*lengths.length)};
 });
}
export function acquisition(a,ids,cls,filters={}){
 const sizes=[],interval=[],rows=[],keys=new Set(),scenes=new Set();
 const c=a.m.names.indexOf(canonical(a.ds,cls));
 if(c<0)throw Error('当前归档缺少共同类别 '+cls);
 const runs=new Map(),lengths=[];
 let last;
 for(const i of ids){
  if(last!=null&&a.continuous(last,i))interval.push(a.frames[i][2]-a.frames[last][2]);
  sizes.push(a.frames[i][3]);last=i;
  for(const r of a.byFrame[i]){
   if(c!==r[1]||!a.match(r,filters))continue;
   const d=cuts.findIndex(v=>Math.hypot(r[4],r[5])<v),z=bins.findIndex(v=>r[6]<=v);
   const key=a.key(i,c,r[2]),tp=a.hits(r);
   rows.push({d,z,gt:r[6],tp});
   keys.add(key);scenes.add(a.frames[i][0]);
   if(!tp){
    const run=runs.get(key);
    if(run&&a.continuous(run.last,i)){lengths[run.j]++;run.last=i}
    else runs.set(key,{last:i,j:lengths.push(1)-1});
   }
  }
 }
 function group(rs){
  const gt=rs.reduce((s,r)=>s+r.gt,0),tp=rs.reduce((s,r)=>s+r.tp,0),miss=rs.filter(r=>!r.tp).length;
  return {n:rs.length,gt,tp,miss,missPct:pct(miss,rs.length),recall:pct(tp,gt),size:describe(rs.map(r=>r.gt)),sparsePct:pct(rs.filter(r=>r.gt<=10).length,rs.length)};
 }
 const distance=cuts.map((_,i)=>({label:a.m.groups[i],...group(rows.filter(r=>r.d===i))}));
 const cells=cuts.flatMap((_,i)=>bins.map((z,j)=>{
  const rs=rows.filter(r=>r.d===i&&r.z===j);
  return {distance:a.m.groups[i],density:['1–5','6–10','11–20','21–50','51–100','101+'][j],...group(rs)};
 }));
 return {category:a.m.names[c],framePoints:describe(sizes),interval_s:describe(interval),targets:keys.size,scenes:scenes.size,
  review:sampleReview(lengths.filter(n=>n>=(filters.minFrames||1))),total:group(rows),distance,cells};
}
export function compare(results,cls,min=30){
 if(results.length<2||!Object.hasOwn(equivalents,cls)||!Number.isInteger(min)||min<1)throw Error('需要至少两套有共同类别的验证归档。');
 if(new Set(results.map(v=>v.dataset)).size!==results.length)throw Error('每个数据集仅选一份预测。');
 const sources=results.map(v=>v.acquisition[cls]);
 const match=sources[0].cells.map((b,j)=>{
  const cells=sources.map(s=>s.cells[j]),weight=Math.min(...cells.map(x=>x.n));
  return {distance:b.distance,density:b.density,weight:weight>=min?weight:0,cells};
 });
 const weight=match.reduce((s,x)=>s+x.weight,0);
 const scope=results.map((v,i)=>{
  const s=sources[i];let missed=0,covered=0;
  for(const {weight:w,cells} of match)if(w){missed+=w*cells[i].miss/cells[i].n;covered+=cells[i].n}
  return {dataset:v.dataset,model:v.model,frames:v.frames,points:v.points,miou:v.miou,category:s.category,
   framePoints:s.framePoints,interval_s:s.interval_s,targets:s.targets,scenes:s.scenes,total:s.total,distance:s.distance,review:s.review,
   covered,coverage:pct(covered,s.total.n),adjustedMissPct:pct(missed,weight)};
 });
 const total=k=>results.reduce((s,x)=>s+x[k],0);
 return {cls,min,scope,frames:total('frames'),points:total('points'),bins:match.filter(x=>x.weight).length,weight,match};
}
// Use complete cells only. Returning estimates for a partial bin would mix
// unseen observations into the requested filter.
export function crossSlice(result,{near=0,far=Infinity,points=1,maxPoints=Infinity}){
 const d=[0,...cuts],p=[0,...bins],a=d.indexOf(near),b=d.indexOf(far),x=p.indexOf(points-1),y=p.indexOf(maxPoints);
 if(a<0||b<=a||x<0||y<=x)throw Error('跨库查询请按热力图分档边界指定范围。单库可输入任意距离和点数。');
 const cells=result.match.filter((_,i)=>Math.floor(i/6)>=a&&Math.floor(i/6)<b&&i%6>=x&&i%6<y);
 return {near,far:far===Infinity?null:far,points,maxPoints:maxPoints===Infinity?null:maxPoints,
  basis:'当前跨库热力图指定分组。水平距离左闭右开，点数含上下限，全漏率按实例帧计算。未做重加权。',
  groups:result.scope.map((v,i)=>{
   const total=k=>cells.reduce((n,j)=>n+j.cells[i][k],0);
   const gt=total('gt'),tp=total('tp'),n=total('n'),miss=total('miss');
   return {dataset:v.dataset,model:v.model,gt,tp,recall:pct(tp,gt),n,miss,missPct:pct(miss,n)};
  })};
}
