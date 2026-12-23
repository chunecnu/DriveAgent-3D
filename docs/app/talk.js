import {names,short,pct,pc,fmt,bands,bandName,tagName} from './archive.js';
import {boxes} from './cloud.js';
const $=id=>document.getElementById(id);
const host='https://driveagent-gpt.driveagent-3d.workers.dev';
const post=async path=>{
 const r=await fetch(host+'/agent',{method:'POST',credentials:'omit',headers:{'Content-Type':'application/json'},body:JSON.stringify(path),signal:AbortSignal.timeout(84000)});
 const body=await r.json();if(!r.ok)throw Error(body.error);
 if(!body.model?.startsWith('gpt-6.3-astra'))throw Error('model_mismatch');
 return body;
};
export async function checkService(){
 try{const r=await fetch(host+'/health',{credentials:'omit',signal:AbortSignal.timeout(12500)}).then(r=>r.json());
 $('dvmark').textContent=r.ready?'GPT-6.3 Astra':'云端暂不可用';
 }catch{$('dvmark').textContent='连接待确认'}
}
function named(list,str){
 const clean=s=>s.toLowerCase().replace(/[ ··\-_.]/g,'');
 const matches=list.map(clean).map((v,i)=>[v,i]).filter(([v])=>v.includes(clean(str)));
 if(matches.length===1)return matches[0][1];
 const exact=list.map(clean).indexOf(clean(str));if(exact>=0)return exact;
 return -1;
}
function category(a,name){
 const values={person:'pedestrian',pedestrian:'person',vegetation:'vegetation',building:'manmade',road:'driveable_surface'};
 return a.m.names.indexOf(a.m.names.includes(name)?name:values[name]);
}
function listEvidence(a,rows,limit){
 const selected=rows.slice(0,Math.min(limit||5,15)).map(e=>a.describe(e));
 return {count:rows.length,rawCount:rows.reduce((s,r)=>s+r.raw,0),differentSceneObjects:new Set(rows.filter(e=>e.id>=0).map(e=>a.key(e.f,e.c,e.id))).size,
  entries:selected,limit:limit||5};
}
const relativeFrames=(a,f,c,id)=>{
 const out=[];
 for(let i=Math.max(0,f-2);i<=Math.min(a.frames.length-1,f+2);i++){
  if(a.frames[i][0]===a.frames[f][0])out.push(a.one(i,c,id));
 }
 return out;
};
export async function execute(plan,S,ops,stamp){
 if(plan.action==='out_of_scope')return {note:'此工作台只处理当前已公开的自动驾驶感知数据。'};
 if(stamp!==ops.stamp())return {issue:'用户切换了画面，原请求已取消。'};
 let a=S.a;
 if(plan.dataset&&plan.dataset!==a.ds){
  await ops.change(plan.dataset);a=S.a;
 }
 if(plan.model){
  const mi=named(a.m.models,plan.model);
  if(mi===-1)return {issue:'模型名不唯一或不在归档，请先确认',available:a.m.models};
  if(mi!==a.mi){await ops.change(a.ds,mi,{...ops.context(),range:S.range,filter:S.filter});a=S.a}
 }
 const c=plan.category?category(a,plan.category):S.c;
 if(c===-1)return {issue:'数据集缺少这个独立类别。',classes:a.m.names};
 const scene=plan.scene||a.frames[S.frame][0];
 const action=plan.action;
 const range=plan.scope==='all'?{}:plan.scene||plan.scope==='scene'?{scenes:[scene]}:{...S.range};
 if(plan.first!=null)range.lo=plan.first;
 if(plan.last!=null)range.hi=plan.last;
 const ids=a.scope(range);
 if(!ids.length)return {issue:'归档中没有符合条件的场景或帧。',range};
 let f=plan.frame!=null?a.frames.findIndex(x=>x[0]===scene&&x[1]===plan.frame):
  plan.scene&&scene!==a.frames[S.frame][0]?ids[0]:S.frame;
 f+=plan.relative??0;
 if(!a.frames[f]||a.frames[f][0]!==scene)return {issue:'该场景没有请求帧，不得跨场景替代。',scene};
 let uid=c===S.c&&scene===a.frames[S.frame][0]?S.id:-1;
 if(plan.uid){
  const exact=a.obj.uids.indexOf(String(plan.uid));
  const possibilities=a.obj.uids.map((v,i)=>v.startsWith(plan.uid)?i:-1).filter(i=>i>=0);
  if(exact<0&&possibilities.length!==1)return {issue:'实例 ID 缺失或不唯一，请使用完整 ID'};
  uid=exact<0?possibilities[0]:exact;
 }
 let evidence={action,dataset:a.ds,model:a.model,range,selectedFrames:ids.length,category:a.m.names[c]};
 const filters={};
 for(const key of ['order','near','far','points','maxPoints','minFrames','behavior','rule','speed','front','sustained','uid'])if(plan[key]!=null)filters[key]=plan[key];
 if(plan.to){filters.to=category(a,plan.to);if(filters.to<0||filters.to===c)return {issue:'错分类别不可用或与真值相同。'}}
 if(action==='search'){
  const tab=plan.tab||'events';
  if(tab==='common'){filters.far??=30;filters.minFrames??=3}
  Object.assign(S,{c,range,tab,filter:filters});
  $('category').value=c;
  ops.recompute(false);
  const rows=S.rows;
  Object.assign(evidence,{tab,filters,...listEvidence(a,rows,plan.limit)});
  if(tab==='events')evidence.deduplicatedFN=rows.reduce((s,x)=>s+x.err,0);
  if(!rows.length)return {...evidence,note:'条件下无结果，不引用原先打开的案例。'};
  const found=rows[0];
  f=plan.jump==='first'?found.a:plan.jump==='last'?found.b:found.f;
  uid=found.id;ops.pick(found,f);
 }else if(['summary','groups','confusion','speed'].includes(action)){
  const {rows,points,accuracy,miou,grouped,matrix}=a.aggregate(ids);
  const groupedObj=a.grouped(ids,c,{...filters,speed:undefined});
  const speeds=Object.fromEntries(bands.map((x,i)=>[bandName[i]+' '+x,groupedObj['speed'+x]||null]));
  Object.assign(evidence,{points,accuracy,miou,metrics:rows[c],
   distance3D:Object.fromEntries(grouped.slice(0,7).map((g,i)=>[a.m.groups[i],g[c]])),
   predictedFromThisGT:a.distribution(Array.from(matrix.slice(c*a.k,(c+1)*a.k))),
   speedBands:speeds,speedEdges_mps:/^(pedestrian|person)$/.test(a.m.names[c])?[.3,1,2,4]:/^(bicycle|bicyclist)$/.test(a.m.names[c])?[.5,2,5,8]:[.5,3,10,20],
   speedFilters:filters,frameTotals:'point metrics include all valid points. Speed uses matched instances only.'});
  if(action==='summary')evidence.classes=Object.fromEntries(rows.map((x,i)=>[a.m.names[i],x]));
  if(action==='groups')evidence.density=Object.fromEntries(Object.entries(groupedObj).filter(([k])=>k.startsWith('density')));
  if(action==='groups')evidence.densityBins=['1–5','6–10','11–20','21–50','51–100','101+'];
  if(c===S.c){S.tab=action==='summary'?'summary':'groups';S.dimension=action==='speed'?'speed':action==='confusion'?'matrix':'range';S.range=range;ops.recompute(false)}
  return evidence;
 }else{
  if(action==='nearest'){
   const sorted=a.byFrame[f].filter(r=>r[1]===c&&a.match(r,filters)).sort((x,y)=>Math.hypot(x[4],x[5])-Math.hypot(y[4],y[5]));
   if(!sorted.length)return {issue:'当帧无此类别的关联实例。',scene,frame:a.frames[f][1]};
   uid=sorted[0][2];evidence.distanceDefinition='目标中心到自车原点的水平距离';
  }
  if(uid!==S.id||c!==S.c||f!==S.frame){
   if(uid!==S.id||c!==S.c){
    S.current=null;S.id=uid;S.c=c;$('category').value=c;
    S.view=ids.filter(i=>a.frames[i][0]===scene);ops.recompute(false);
   }
   if(!S.view.includes(f))S.view=a.frames.flatMap((x,i)=>x[0]===scene?[i]:[]);
   await ops.setFrame(f);
  }
  if(plan.jump==='worst')await ops.worst();
  if(plan.jump==='first'||plan.jump==='last')await ops.setFrame(plan.jump==='first'?S.view[0]:S.view.at(-1));
  f=S.frame;
 }
 evidence.current=a.one(f,c,uid);
 evidence.adjacent=relativeFrames(a,f,c,uid);
 if(uid>=0){
  evidence.comparison=a.m.models.map((m,i)=>{const z=a.one(f,c,uid,i);return [m,z.gt,z.tp,z.predictions]});
  evidence.comparisonFields=['model','gt','hits','prediction_histogram'];
  const tr=a.track(f,c,uid).filter(r=>S.view.includes(r[0]));
  const every=tr.map(r=>a.one(r[0],c,uid)),gt=tr.reduce((s,r)=>s+r[6],0),tp=tr.reduce((s,r)=>s+a.hits(r),0);
  evidence.inReplay={observations:tr.length,gt,tp,fn:gt-tp,recall:pct(tp,gt),frames:every.length<=48?every.map(v=>[v.frame,v.gt,v.tp,v.predictions]):'window too long'};
  const old=a.track(f,c,uid).filter(r=>r[0]<f&&a.frames[f][2]-a.frames[r[0]][2]>=.4&&a.frames[f][2]-a.frames[r[0]][2]<=1.25).at(-1);
  if(old&&evidence.current.closing_mps!=null)evidence.speedReference=a.one(old[0],c,uid);
 }
 if(S.layer!=='off'&&a.ds==='nuscenes'){
  const b=await boxes(a,f);
  evidence.boxes=b.map(set=>set.filter(x=>x[1]>=S.threshold&&(!S.classes.length||S.classes.includes(x[0]))).reduce((counts,x)=>({...counts,[x[0]]:(counts[x[0]]||0)+1}),{}));
  evidence.layers=['GT','LitePT-S DetSeg'];evidence.confidence=S.threshold;
 }
 if(action==='report')evidence.report='已生成报告预览入口';
 return evidence;
}
function fit(result){
 const r=structuredClone(result);
 for(const field of ['adjacent','inReplay','distance3D','classes']){
  if(JSON.stringify(r).length<12500)break;
  delete r[field];
 }
 if(JSON.stringify(r).length>12500&&r.entries)r.entries=r.entries.slice(0,5);
 if(JSON.stringify(r).length>15000)throw Error('too_large');
 return JSON.stringify(r);
}
const errors={monthly_cap:'本月共用额度已达上限。',too_fast:'请求频繁，请稍后再试。',provider_429:'模型服务暂时限流。',provider_403:'当前地区的 API 服务不可用。',too_large:'证据范围过大，请缩小检索范围。',provider_401:'模型凭据失效。',upstream_timeout:'模型响应超时。'};
export function agent(S,ops){
 let busy=false;
 const turns=new Map();
 ops.stamp=()=>JSON.stringify([S.a?.ds,S.a?.mi,S.frame,S.id,S.c,S.range,S.filter,S.tab]);
 const line=(type,text)=>{const el=document.createElement('div');el.className=type;el.textContent=text;$('dvturn').append(el);el.scrollIntoView({block:'nearest'});return el};
 async function submit(question){
  if(busy||!question.trim()||!S.a)return;
  busy=true;ops.stop();$('dvtext').value='';$('dvsend').disabled=true;
  const a=S.a,snap=ops.stamp(),where=ops.context();
  const memory=turns.get(a.ds)||[];
  line('duser',question);
  line('dbasis',[names[a.ds],where.scene,where.focus,short(a.model),where.uid?.slice(0,8)].filter(x=>x!=null).join(' / '));
  const progress=line('dreply','① GPT-6.3 正在识别问题与筛选条件…');
  const body={question,history:JSON.stringify(memory.slice(-3)),context:JSON.stringify({...where,selectedModel:a.model,scope:S.range,filters:S.filter,models:a.m.models,classes:a.m.names,rules:a.m.rules.map((t,i)=>[i+1,t]),sceneFrames:a.frames.filter(x=>x[0]===where.scene).length,respondIn:ops.language()})};
  try{
   const first=await post({...body,phase:'plan'});
   if(ops.stamp()!==snap){progress.textContent='画面已切换，已取消上一帧的操作。';return}
   progress.textContent='② 正在检索归档，核对真值与预测…';
   const evidence=await execute(first.plan,S,ops,snap);
   const view=ops.stamp();
   progress.textContent='③ 正在根据实际统计撰写分析…';
   const answer=await post({...body,phase:'answer',evidence:fit(evidence)});
   if(view!==ops.stamp()){progress.textContent='画面已切换，以下是提问时的结果。\n'+answer.text}else progress.textContent=answer.text;
   line('dbasis',answer.model+'　·　'+first.plan.action+(evidence.current?'　·　'+evidence.current.scene+' / '+evidence.current.frame:''));
   const details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');
   summary.textContent='查看工具参数与数据依据';pre.textContent=JSON.stringify({plan:first.plan,evidence},null,2);
   details.append(summary,pre);$('dvturn').append(details);
   memory.push([question.slice(0,250),first.plan,answer.text.slice(0,400)]);turns.set(a.ds,memory.slice(-3));
   if(first.plan.action==='report'&&view===ops.stamp())ops.goto('report');
   $('dvmark').textContent='GPT-6.3 Astra';
  }catch(e){
   progress.textContent=(errors[e.message]||'云端分析未完成，请稍后重试。')+' 点云、条件检索和报告仍可直接使用。';
   if(!$('dvtext').value)$('dvtext').value=question;
  }finally{
   busy=false;$('dvsend').disabled=false;$('dvturn').scrollTop=$('dvturn').scrollHeight;
  }
 }
 $('dvform').onsubmit=e=>{e.preventDefault();submit($('dvtext').value.trim())};
 $('dvtext').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('dvform').requestSubmit()}};
 $('dvquick').onclick=e=>{if(e.target.closest('button'))submit(e.target.closest('button').textContent)};
}
