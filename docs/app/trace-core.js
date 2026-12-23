// Diagnostic counterfactuals on a fixed set of consecutive observations.
// Never feed ground truth into the production tracker or count missing pairs as matches.
export const cuts=[.10,.25,.45,.60,.75];
export const branches={covered:'分割弱 · 框与 ID 保留',unseen:'分割弱 · 框与 ID 均缺失',
 soft:'分数低于检出线',broken:'前帧有框 · 当前漏框且丢 ID',isolated:'连续检出 · 仅换号'};
export function startTrace(){
 return {known:0,unknown:0,weak:0,retained:0,noBox:0,lowSupport:0,lowTrack:0,missing:0,
  preserved:0,blind:0,threshold:cuts.map(cut=>({cut,hits:0,weak:0})),classes:{},counter:null};
}
export function updateTrace(out,o,h,prev,track,v,name){
 const score=o[v+6]?.[0],low=!h.hit&&score!=null,weak=h.low;
 const row=out.classes[name]??={known:0,weak:0,retained:0,noBox:0,soft:0,missing:0};
 const add=k=>{out[k]++;if(Object.hasOwn(row,k))row[k]++};
 if(o[3])add('known');else add('unknown');
 if(weak){
  add('weak');add(h.hit?'retained':'noBox');
  if(track&&h.id)add('preserved');
  if(track&&!h.hit&&!h.id)add('blind');
 }
 if(low){add('lowSupport');row.soft++;if(h.id)add('lowTrack')}
 else if(!h.hit)add('missing');
 for(const c of out.threshold)if(score>=c.cut){c.hits++;if(weak)c.weak++}
 const pair=!!(prev?.id&&h.id&&track);
 return {covered:weak&&h.hit&&!!h.id&&track,unseen:weak&&!h.hit&&!h.id&&track,soft:low,
  broken:!!(track&&prev?.hit&&prev.id&&!h.hit&&!h.id),isolated:pair&&prev.hit&&h.hit&&h.id!==prev.id&&h.high&&prev.high};
}
function world(b,p){return [0,4].map(i=>p[i]*b[0]+p[i+1]*b[1]+p[i+2]*b[5]+p[i+3])}
// Match all cars, including unmatched prediction boxes. Apply query restrictions only
// to scoring. A link to an unrelated prediction is not considered a correct match.
function nodes(frame,p,v,mode){
 const a=[];
 for(const o of frame[4]){
  const b=o[6+v];
  if(o[0]!==3||mode!==2&&!(b?.[0]>=.45))continue;
  a.push({uid:o[1],xy:world(mode?o[2]:b.slice(1),p)});
 }
 if(mode!==2)for(const [c,b] of frame[5+v])if(c===3)a.push({uid:null,xy:world(b.slice(1),p)});
 return a;
}
function link(previous,next,gate){
 const candidates=[],taken=new Set(),used=new Set(),picked=new Map();
 for(const [i,a] of previous.entries())for(const [j,b] of next.entries()){
  const d=Math.hypot(a.xy[0]-b.xy[0],a.xy[1]-b.xy[1]);
  if(d<=gate)candidates.push([d,i,j]);
 }
 for(const [,i,j] of candidates.sort((a,b)=>a[0]-b[0]||a[1]-b[1]||a[2]-b[2])){
  if(taken.has(i)||used.has(j))continue;
  taken.add(i);used.add(j);
  if(next[j].uid!=null)picked.set(next[j].uid,previous[i].uid);
 }
 return picked;
}
const zero=()=>({correct:0,other:0,unlinked:0});
export function replay(db,frames,v,eligible,gate=5){
 if(![3,5,8].includes(gate))throw Error('关联门限仅支持 3、5、8 米。');
 const z={gate,all:0,common:0,runs:[zero(),zero(),zero()],allGT:zero(),restored:0,lost:0,examples:[],lossExamples:[]};
 let last=-5,previous;
 const count=(r,t)=>r[t===1?'correct':t===0?'unlinked':'other']++;
 for(const [f,indices] of eligible){
  const before=db.frames[f-1],now=db.frames[f];
  if(!before||before[0]!==now[0]||now[1]!==before[1]+1||now[2]<=before[2]||now[2]-before[2]>.8)continue;
  for(const j of [f-1,f]){
   const row=frames[j],obj=db.frames[j];
   if(row?.[0]!==obj[0]||row[1]!==obj[1]||Math.abs(row[2]-obj[2])>1e-4||row[4]?.length!==12)throw Error('联合帧与位姿不匹配');
  }
  const build=i=>[0,1,2].map(m=>nodes(db.frames[i],frames[i][4],v,m));
  if(last!==f-1)previous=build(f-1);
  const next=build(f),links=next.map((a,m)=>link(previous[m],a,gate));
  const all=new Set(previous[2].map(r=>r.uid)),u=new Set(previous[0].map(r=>r.uid));
  for(const j of indices){
   const o=now[4][j],id=o[1];
   if(!all.has(id))continue;
   const values=links.map(g=>!g.has(id)?0:g.get(id)===id?1:-1);
   z.all++;count(z.allGT,values[2]);
   if(!u.has(id)||!(o[6+v]?.[0]>=.45))continue;
   z.common++;
   values.forEach((t,i)=>count(z.runs[i],t));
   const example=()=>{
    const distance=next.map((rows,k)=>{
     const b=rows.find(q=>q.uid===id).xy,p=previous[k].find(q=>q.uid===id).xy;
     return +Math.hypot(b[0]-p[0],b[1]-p[1]).toFixed(4);
    });
    return {scene:now[0],n:now[1],uid:db.uids[id],values,distance};
   };
   if(values[0]!==1&&values[1]===1){
    z.restored++;
    if(z.examples.length<8)z.examples.push(example());
   }
   if(values[0]===1&&values[1]!==1){z.lost++;if(z.lossExamples.length<8)z.lossExamples.push(example())}
  }
  last=f;previous=next;
 }
 return z;
}
export function diagnosis(d,v){
 if(!d?.models)return null;
 const m=d.models[v],flags=d.association;
 const notes=[];
 if(!m.hit)notes.push(m.score!=null?'存在 '+m.score.toFixed(3)+' 分支持框。降低检出线可改变这项计数，还需检查新增误报。':'没有同类匹配框。可排查异类候选和筛选前框，无法从现有归档判定 NMS 原因。');
 if(d.gt&&m.low)notes.push('语义只命中 '+m.tp+'/'+d.gt+' 点，'+(m.hit?'检测框仍在。':'同时未过检测线。')+(m.id?'在线仍有 ID。':''));
 if(flags&&flags[0]!==flags[2])notes.push('冻结同一批框后，双阈值'+(flags[2]?'新增':'消除')+'换号。已定位到关联策略差异，具体竞争关系需复查代价矩阵。');
 if(d.gt&&m.high&&m.hit&&!notes.length)notes.push('检测过线且语义命中过半。沿轨迹检查 ID 和定位精度。');
 return notes.join(' ')||'缺少足够语义点，不推断分割质量。';
}
