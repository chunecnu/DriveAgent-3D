// This audit tracks local failure evidence, independently of official nuScenes scores.
import {pct} from './archive.js?v=122306';
import {startTrace,updateTrace,branches} from './trace-core.js';
export const topics={
 added:'固定检测 · 新增换号',fixed:'固定检测 · 已消除换号',persistent:'固定检测 · 两版均换号',pair:'冻结检测匹配对',
 failure:'漏检或检出后低召回',miss:'检测漏检',wrong:'异类近邻候选',fp:'未匹配预测框',dup:'重复框候选',position:'中心偏差',yaw:'朝向偏差',
 confused:'检出但分割低召回',blind:'检测与分割同时失效',segOnly:'语义命中但漏框',segDrop:'多帧分割退化',
 lost:'多帧新增漏框',gain:'多帧恢复检出',switch:'相邻帧换号',gap:'跟踪断裂后恢复',late:'首次建轨延迟',
 confirm:'在线有轨迹但未确认',absent:'检出未建轨',all:'全部真值目标',...branches};
export const auditText={
 pair:'仅汽车，冻结单帧检测，分数 ≥ 0.45，连续两帧均用 1 m 内匈牙利匹配。对比旧版、V2 高分与 V2 双阈值关联。子组按后帧属性筛选。',
 detect:'分数 ≥ 0.45，按分数降序与 2 m 内最近未用同类真值一对一匹配。重复指附近已有同类匹配，异类候选为未匹配框距漏检真值小于 1 m。',
 seg:'只统计落在唯一真值框内且语义一致的点。低召回 ≤ 50%，无点留空。分割退化要求多帧召回下降至少 20 个百分点。中心偏差 ≥ 1 m，朝向差 ≥ 45°，护栏按 180° 周期，交通锥不评朝向。',
 track:'7 类可跟踪目标。检查与分数 ≥ 0.10 框关联的在线 ID，连续可见且两帧都有 ID 才统计换号。断裂须同一真值丢失在线 ID 后恢复。建轨延迟从当前筛选内连续观测的首帧算起。'
};
const tracking=new Set([1,2,3,5,6,8,9]);
const metric=()=>({tp:0,gt:0,hit:0,miss:0,position:0,yaw:0,fp:0,dup:0,wrong:0,confused:0,blind:0,segOnly:0,absent:0,trackable:0,edges:0,switch:0,gap:0,late:0,confirm:0});
const frozen=()=>({pairs:0,legacy:0,high:0,dual:0,added:0,fixed:0,persistent:0,scenes:new Set(),ids:new Set(),changed:new Map()});
const cell=()=>({n:0,uids:new Set(),scenes:new Set(),s:[metric(),metric()],lost:0,gain:0,segDrop:0});
const finite=x=>Number.isFinite(x);
const pass=(x,lo,hi,closed=false)=>(lo==null&&hi==null)||(finite(x)&&(lo==null||x>=lo)&&(hi==null||(closed?x<=hi:x<hi)));
export function score(o,v){
 const d=o[6+v],hit=d?.[0]>=.45,b=o[2],c=o[0];
 const tp=Math.floor((o[4+v].find(x=>x%16===c)||0)/16);
 const yaw=d?Math.abs(d[5]-b[4]):null;
 const delta=yaw==null||c===7?null:Math.acos(Math.cos(yaw*(c===0?2:1)))*180/Math.PI/(c===0?2:1);
 return {hit,tp,dist:d?Math.hypot(d[1]-b[0],d[2]-b[1]):null,yaw:delta,
  id:d?.[8][v?0:2]||0,wrong:!hit&&o[8][v]>=0,low:o[3]>0&&2*tp<=o[3],high:o[3]>0&&2*tp>o[3]};
}
function addPair(g,p,scene,uid){
 g.pairs++;g.legacy+=p[0];g.high+=p[1];g.dual+=p[2];g.scenes.add(scene);g.ids.add(uid);
 if(p[0]&&p[2])g.persistent++;
 else if(p[0])g.fixed++;
 else if(p[2]){g.added++;g.changed.set(scene,1+(g.changed.get(scene)||0))}
}
const finishPair=g=>({...g,ids:g.ids.size,scenes:g.scenes.size,addedScenes:g.changed.size,changed:[...g.changed].sort((a,b)=>b[1]-a[1]).slice(0,3)});
const finish=g=>({...g,uids:g.uids.size,scenes:g.scenes.size});
export function review(db,q={}){
 const trace=startTrace(),eligible=new Map();
 const frames=db.frames,tot=cell(),pair=frozen(),groups=new Map(),cells=new Map(),buckets=new Map(),cases=[];
 const focus=q.v===0?0:1,key=q.topic||'added',counts=Object.fromEntries(Object.keys(topics).map(k=>[k,0]));
 if(!Object.hasOwn(topics,key))throw Error('未知联合复核条件。');
 for(const [l,h,closed] of [['near','far'],['minSpeed','maxSpeed'],['lo','hi',true],['points','maxPoints',true]]){
  if(q[l]!=null&&(!finite(q[l])||q[l]<0)||q[h]!=null&&(!finite(q[h])||q[h]<0)||
    q[l]!=null&&q[h]!=null&&(closed?q[l]>q[h]:q[l]>=q[h]))throw Error('请核对帧段、距离、点数和速度范围。');
 }
 const get=(m,id,make=cell)=>{if(!m.has(id))m.set(id,make());return m.get(id)};
 const history={},seen=new Set(),gtOnly=['points','maxPoints','minSpeed','maxSpeed','near','far','neighbor','uid','tail'].some(k=>q[k]!=null&&q[k]!=='');
 let nframes=0,prev=new Map(),last=-2;
 const sceneOK=s=>(!q.scene||s===q.scene)&&(!q.scenes?.length||q.scenes.includes(s));
 const acceptClass=c=>q.c==null||q.c===-1||q.c===c;
 const add=(kind,f,j,risk,extra=null)=>{
  counts[kind]++;if(kind===key)cases.push({f,j,risk,extra});
 };
 for(let f=0;f<frames.length;f++){
  const [s,n,t,past,objs]=frames[f];
  if(!sceneOK(s)||!pass(n,q.lo,q.hi,true)||q.history==='cold'&&past>0||q.history==='full'&&past<9)continue;
  nframes++;seen.add(s);history[past]=(history[past]||0)+1;
  const before=frames[last],cont=last===f-1&&before?.[0]===s&&n===before[1]+1&&t>before[2]&&t-before[2]<=.8;
  if(!cont)prev.clear();
  const now=new Map();
  for(let j=0;j<objs.length;j++){
   const o=objs[j],[c,id,,g]=o,dist=o[15],neighbor=o[9]<=6,track=tracking.has(c);
   if(!acceptClass(c)||q.uid&&!db.uids[id].startsWith(q.uid)||!pass(dist,q.near,q.far)||!pass(g,q.points,q.maxPoints,true)||
     !pass(o[10],q.minSpeed,q.maxSpeed)||q.neighbor&&neighbor!==(q.neighbor==='near'))continue;
   const band=dist<10?'0–10':dist<30?'10–30':dist<50?'30–50':'50+';
   const density=g===0?'无点':g<=10?'1–10':g<=50?'11–50':'51+';
   const tail=[db.names[c],band,density,neighbor?'邻近':'分离'].join(' / ');
   if(q.tail&&q.tail!==tail)continue;
   const b=get(groups,c),slice=get(cells,tail),set=[tot,b,slice];
   const pairFlags=cont&&o[14];
   if(pairFlags){
    const p=pairFlags;
    addPair(pair,p,s,id);addPair(get(buckets,band+' m · '+(neighbor?'邻近':'分离'),frozen),p,s,id);
    add('pair',f,j,g);if(p[0]||p[2])add(p[0]?(p[2]?'persistent':'fixed'):'added',f,j,g);
   }
   for(const u of set){u.n++;u.scenes.add(s);u.uids.add(id)}
   const scores=[score(o,0),score(o,1)];
   if(c===3&&prev.has(id))get(eligible,f,()=>[]).push(j);
   const prior=prev.get(id),state=prior||[{first:f},{first:f}];
   for(let v=0;v<2;v++){
    const h=scores[v],st=state[v],edge=!!(track&&h.id&&st.id);
    const flags=[];
    if(v===focus){
     const checks=updateTrace(trace,o,h,prior?.[v]?.previous,track,v,db.names[c]);
     for(const [k,yes] of Object.entries(checks))if(yes)flags.push(k);
     st.previous={id:h.id,hit:h.hit,high:h.high};
    }
    if(v===focus&&(!h.hit||h.low))add('failure',f,j,g-h.tp);
    if(!h.hit)flags.push('miss');
    if(h.wrong)flags.push('wrong');
    if(h.hit&&h.dist>=1)flags.push('position');
    if(h.hit&&h.yaw>=45)flags.push('yaw');
    if(h.low)flags.push(h.hit?'confused':'blind');
    if(h.high&&!h.hit)flags.push('segOnly');
    let event=null;
    if(track){
     if(h.hit&&!h.id)flags.push('absent');
     if(v&&h.id&&!o[7][8][1])flags.push('confirm');
     if(h.id){
      if(edge&&st.id!==h.id){flags.push('switch');event={from:st.id,to:h.id}}
      if(st.last==null&&st.first<f){flags.push('late');event={start:frames[st.first][1],seconds:t-frames[st.first][2]}}
      if(st.last!=null&&st.last<f-1){flags.push('gap');event={lastSeen:frames[st.last][1],missing:f-st.last-1,seconds:t-frames[st.last][2]}}
      st.last=f;
     }
     st.id=h.id;
    }
    for(const u of set){
     const m=u.s[v];m.tp+=h.tp;m.gt+=g;m.hit+=Number(h.hit);m.trackable+=Number(track);m.edges+=Number(edge);
     for(const k of flags)if(Object.hasOwn(m,k))m[k]++;
    }
    if(v===focus)for(const k of flags)add(k,f,j,k==='position'?h.dist:k==='yaw'?h.yaw:event?.seconds??(g-h.tp),event);
   }
   now.set(id,state);
   const [a,b2]=scores;
   if(a.hit!==b2.hit){
    const name=a.hit?'lost':'gain';for(const r of set)r[name]++;add(name,f,j,g);
   }
   if(g&&(a.tp-b2.tp)*5>=g){for(const r of set)r.segDrop++;add('segDrop',f,j,a.tp-b2.tp)}
   add('all',f,j,g);
  }
  if(!gtOnly)for(const v of [0,1])for(const [i,[c,d,dup]] of frames[f][5+v].entries()){
   if(!acceptClass(c))continue;
   for(const u of [tot,get(groups,c)]){u.s[v].fp++;if(dup)u.s[v].dup++}
   if(v===focus){add('fp',f,-i-1,d[0]);if(dup)add('dup',f,-i-1,d[0])}
  }
  last=f;prev=now;
 }
 if(!nframes)throw Error('没有符合场景、帧号和历史帧条件的记录。');
 const tails=[...cells].map(([key,g])=>{
  const v=g.s[focus],errors=v.confused+v.miss;
  const rate=pct(errors,g.n);
  return {key,n:g.n,uids:g.uids.size,scenes:g.scenes.size,errors,rate,miss:v.miss,confused:v.confused,
   lost:g.lost,segDrop:g.segDrop,supported:g.n>=30&&g.uids.size>=5&&g.scenes.size>=5};
 }).sort((a,b)=>Number(b.supported)-Number(a.supported)||b.rate-a.rate||b.n-a.n);
 cases.sort((a,b)=>q.order==='time'?a.f-b.f||a.j-b.j:b.risk-a.risk||a.f-b.f);
 return {eligible,summary:{trace,q,focus,key,counts,nframes,scenes:seen.size,history,gtOnly,overall:finish(tot),pair:finishPair(pair),tails,
  groups:[...groups].map(([c,v])=>({category:db.names[c],...finish(v)})),
  buckets:[...buckets].map(([label,g])=>({label,...finishPair(g)})).sort((x,y)=>x.label.localeCompare(y.label,'en',{numeric:true}))},cases};
}
export function identify(db,s,e){
 const [scene,n,,past,objects]=db.frames[e.f];
 if(e.j<0){
  const [c,d,dup]=db.frames[e.f][5+s.focus][-e.j-1];return {scene,n,past,category:db.names[c],score:d[0],duplicate:dup};
 }
 const o=objects[e.j];return {scene,n,past,category:db.names[o[0]],cls:o[0],uid:db.uids[o[1]],gt:o[3],distance:o[15],speed:o[10],closing:o[13],neighbor:o[9]===999?null:o[9],...e.extra};
}
export function observation(db,o){
 const b=o[2];
 return {truth:b,association:o[14],lidar:o[11],visibility:o[12],models:[0,1].map(v=>{
  const d=o[6+v],h=score(o,v);
  return {score:d?.[0]??null,box:d?.slice(1,8)??null,ids:d?.[8]??[],...h,alternative:db.names[o[8][v]]??null,
   recall:pct(h.tp,o[3]),predictions:o[4+v].map(n=>[db.names[n%16],Math.floor(n/16)]).sort((x,y)=>y[1]-x[1])};
 })};
}
export function details(db,s,e,frame=null){
 const {frames}=db,base=identify(db,s,e),src=frames[e.f],uid=src[4][e.j]?.[1],series=[];
 if(e.j<0)return {...base,f:e.f,series,box:src[5+s.focus][-e.j-1][1].slice(1,8)};
 const index=e.f-base.n+(frame??base.n);
 for(let f=e.f-base.n+1;f<frames.length&&frames[f]?.[0]===base.scene;f++){
  const r=frames[f],j=r[4].findIndex(v=>v[1]===uid&&v[0]===src[4][e.j][0]);
  if(j<0||!pass(r[1],s.q.lo,s.q.hi,true))continue;
  const o=r[4][j],a=score(o,0),b=score(o,1);
  series.push({f,n:r[1],j,gt:o[3],a:a.id,b:b.id,old:o[6]?.[8][0]||0,high:o[6]?.[8][1]||0,
   r0:pct(a.tp,o[3]),r1:pct(b.tp,o[3]),pair:o[14],
   scores:[o[6]?.[0]??null,o[7]?.[0]??null],tp:[a.tp,b.tp],neighbor:o[9]===999?null:o[9]});
 }
 const part=series.find(r=>r.f===index);
 if(!part)throw Error('该帧没有同一目标观测，或超出所选帧段。');
 const row=frames[index],o=row[4][part.j];
 return {...identify(db,s,{f:index,j:part.j,extra:index===e.f?e.extra:null}),f:index,series,classes:db.names,base:base.n,...observation(db,o)};
}
export function decodeObject(objects,data,j){
 let offset=0;
 for(let k=0;k<j;k++)offset+=7*objects[k][3];
 const o=objects[j],n=o[3],view=new DataView(data.buffer,data.byteOffset,data.length);
 const coords=[];
 for(let axis=0;axis<3;axis++){
  let x=0;const values=new Int16Array(n);
  for(let i=0;i<n;i++,offset+=2){x+=view.getInt16(offset,true);values[i]=x}
  coords.push(values);
 }
 const packed=data.slice(offset,offset+n);
 if(packed.length!==n)throw Error('点序不完整');
 for(let v=0;v<2;v++){
  const hist=Array(16).fill(0);
  for(const value of packed)hist[v?value&15:value>>4]++;
  if(o[4+v].some(a=>hist[a%16]!==Math.floor(a/16))||o[4+v].reduce((a,b)=>a+Math.floor(b/16),0)!==n)throw Error('局部点云与分类统计不符。');
 }
 return [...coords,packed];
}
