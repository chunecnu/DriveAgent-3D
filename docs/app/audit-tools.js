import {cached,bands,bandName,pct} from './archive.js?v=122304';

export function extremes(a,rows,matrix){
 const all=rows.flatMap((r,i)=>{
  if(!r.gt)return [];
  const name=a.m.names[i];
  const wrong=a.distribution(Array.from(matrix.slice(i*a.k,(i+1)*a.k))).filter(([v])=>v!==name);
  return [{name,...r,wrongTop3:wrong.slice(0,3)}];
 });
 return {lowestIoU:all.slice().sort((a,b)=>a.iou-b.iou||b.gt-a.gt).slice(0,3),
  mostMissed:all.sort((a,b)=>b.fn-a.fn).slice(0,3),classesWithGT:all.length};
}
const dist=['0–10','10–20','20–30','30–40','40–50','50–70','70+'];
const dens=['1–5','6–10','11–20','21–50','51–100','101+'];
export function joint(groups){
 const data=[];
 let observations=0,gt=0,miss=0,tp=0;
 for(const [i,d] of dist.entries())for(const [j,n] of dens.entries())for(const [k,v] of bands.entries()){
  const g=groups['joint/'+i+'/'+j+'/'+v];
  if(!g)continue;
  gt+=g.gt;tp+=g.tp;observations+=g.observations;miss+=g.allMissed;
  data.push([d,bandName[k],n,g.observations,g.allMissed,g.missRate,g.recall,g.gt,g.fn]);
 }
 return {fields:['水平距离 m','目标速度档','实例点数','实例帧','全漏帧次','全漏率%','点级召回%','真值点','漏点'],data,
  groups:data.length,small:data.filter(r=>r[3]<30).length,smallThreshold:'实例帧 < 30，描述性提示',observations,gt,tp,allMissed:miss,
  missRate:pct(miss,observations),recall:pct(tp,gt)};
}
async function extra(a){
 const ctx=await cached('./archive/'+a.ds+'/context.dap');
 if(ctx.version!==a.m.version)throw Error('archive_context');
 return ctx;
}
export async function environments(a,ids){
 const scenes=new Set(ids.map(f=>a.frames[f][0]));
 const {description}=await extra(a);
 return {selectedScenes:scenes.size,source:'nuScenes 原始 scene.description 描述文本关键词。未提及和无描述均为未知，不根据轨迹推断。标签可重叠。',
  positives:Object.fromEntries(Object.entries(description).map(([k,v])=>[k,v.filter(s=>scenes.has(s)).length]))};
}
// Use the exact same sequence of PCG64 draws and integer mapping as the local block bootstrap.
export async function cohort(a,ids,c,filters){
 const blocks=new Map(),keys=new Set(),scenes=new Set(),frames=new Set();
 let gt=0,tp=0,observations=0;
 for(const f of ids)for(const r of a.byFrame[f]){
  if(r[1]!==c||!a.match(r,filters))continue;
  observations++;keys.add(a.key(f,c,r[2]));frames.add(f);
  const [scene,n]=a.frames[f];scenes.add(scene);
  const key=scene+'/'+(a.ds==='semantickitti'?String(Math.floor(n/100)).padStart(6,'0'):'');
  const v=blocks.get(key)||[0,0],hit=a.hits(r);
  gt+=r[6];tp+=hit;v[0]+=hit;v[1]+=r[6];blocks.set(key,v);
 }
 const values=[...blocks.keys()].sort().map(k=>blocks.get(k)),n=values.length;
 const out={observations,targets:keys.size,scenes:scenes.size,frames:frames.size,gt,tp,fn:gt-tp,pointRecall:pct(tp,gt),independentBlocks:n,
  basis:'含成功及失败观测。侧方为 |y| > |x|，左 y>0，右 y<0，水平距离左闭右开。事件另计受影响目标。'};
 if(n>=5&&observations>=20&&n<=150){
  const u=new Uint32Array(await cached('./app/resample.dap',true));
  const samples=[],base=2**32;
  let j=0;
  for(let b=0;b<1000;b++){
   let x=0,y=0;
   for(let i=0;i<n;i++){
    let v;do{if(j>=u.length)throw Error('resample');v=u[j++]*n}while(v%base<base%n);
    const pair=values[Math.floor(v/base)];x+=pair[0];y+=pair[1];
   }
   samples.push(100*x/y);
  }
  samples.sort((a,b)=>a-b);
  out.recallCI95=[.025,.975].map(p=>{const pos=p*999,i=Math.floor(pos);return +(samples[i]+(samples[i+1]-samples[i])*(pos-i)).toFixed(4)});
  out.method='按场景（SemanticKITTI 每100帧一块）整体有放回重采样 1000 次，点级召回率百分位区间。';
 }
 return out;
}
export async function nearestSeries(a,ids,c,filters){
 const {nearest}=await extra(a);
 if(nearest.length&&nearest.length!==a.obj.rows.length)throw Error('archive_context');
 const min=nearest.length?new Map(a.obj.rows.map((r,i)=>[r,nearest[i]])):null;
 const colors=['#62e5ba','#ff935f','#86b8ff','#f7d86a','#d9a4ff','#60e7ff'];
 const track=new Map(),palette=new Map(),runs=[];
 for(const f of ids){
  let chosen=null,d=Infinity;
  for(const row of a.byFrame[f]){
   if(row[1]!==c||!a.match(row,filters))continue;
   const dist=min?min.get(row):Math.hypot(row[4],row[5]);
   if(dist<d){d=dist;chosen=row}
  }
  const id=chosen?.[2]??-1,key=a.key(f,c,id);
  if(id>=0&&!palette.has(key)){
   let n=palette.size%colors.length;
   if(colors[n]===runs.at(-1)?.color)n=(n+1)%colors.length;
   palette.set(key,colors[n]);
  }
  const color=palette.get(key),[scene,n]=a.frames[f],last=runs.at(-1);
  track.set(f,{id,color,distance:id<0?null:d});
  if(last&&last.scene===scene&&last.end+1===n&&last.id===id)last.end=n;
  else runs.push({scene,start:n,end:n,id,uid:id<0?null:a.obj.uids[id],color,firstDistance:id<0?null:+d.toFixed(3)});
 }
 return {track,evidence:{definition:min?'每帧按 GT 实例最近点水平距离':'每帧按标注框中心水平距离',frames:ids.length,
  runs:runs.length,objects:palette.size,segments:runs.slice(0,40).map(({id,...rest})=>rest)}};
}
