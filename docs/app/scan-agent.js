import {post} from './talk.js?v=122306';
import {canonical,equivalents,crossSlice} from './scan-compare.js?v=122306';
import {lists,definitions} from './scan-charts.js?v=122306';
import {names,fmt} from './archive.js?v=122306';
const $=id=>document.getElementById(id);
const keys=['speed','behavior','front','near','far','minSpeed','maxSpeed','minFrames','points','maxPoints','direction'];
const alias=name=>name==='person'?'pedestrian':name;
const clean=name=>name.toLowerCase().replace(/[· ._-]/g,'');
const subset=(obj,fields)=>Object.fromEntries(fields.map(k=>[k,obj[k]]));
export function planInput(state,p){
 const multi=p.dataset==='multi'||(!p.dataset&&(p.action==='compare'||state.multi));
 if(multi){
  const cat=p.category?alias(p.category):state.cat;
  if(!Object.hasOwn(equivalents,cat))throw Error('跨库共同类别为行人、汽车、卡车、自行车和摩托车。');
  const fields=['near','far','points','maxPoints'];
  const slice=fields.some(k=>p[k]!=null)?subset(p,fields):null;
  if(p.model&&!state.available.every(key=>clean(state.manifest(key).models[state.models[key]]).includes(clean(p.model)))||
     p.scene||p.first!=null||p.last!=null||keys.some(k=>!fields.includes(k)&&p[k]!=null))throw Error('跨库对照按各库完整验证集计算。可在顶部逐库切换模型，点选具体分组下钻。');
  return {multi,cat,slice};
 }
 const key=p.dataset||state.ds;
 if(!state.available.includes(key))throw Error('本机未打开 Waymo .dascan 文件。');
 const m=state.manifest(key),cfg=structuredClone(p.reset||key!==state.ds||state.multi?{}:state.config);
 let mi=state.models[key];
 if(p.model){
  const matches=m.models.map((s,i)=>clean(s).includes(clean(p.model))?i:-1).filter(i=>i>=0);
  if(matches.length>1&&matches.includes(mi))matches.splice(0,matches.length,mi);
  if(matches.length!==1)throw Error('模型名不存在或不唯一，请在顶部选择。');
  mi=matches[0];
 }
 if(p.category){
  cfg.categories=[p.category,p.also].filter(Boolean).map(v=>m.names.indexOf(canonical(key,alias(v))));
  if(cfg.categories.includes(-1))throw Error('该数据集没有此独立类别，请核对顶部的类别列表。');
 }else if(p.allClasses)cfg.categories=[];
 if(p.scope==='all')cfg.range={};
 if(p.scene){
  if(!m.scenes.includes(p.scene))throw Error('该场景不在所选验证归档。');
  cfg.range={scenes:[p.scene]};
 }
 if(p.first!=null||p.last!=null){cfg.range={scenes:cfg.range?.scenes||[],lo:p.first,hi:p.last}}
 for(const k of keys)if(p[k]!=null)(cfg.filters??={})[k]=p[k];
 return {key,mi,multi,config:cfg};
}
function context(state){
 const {ds,multi,current:s,frameData:v,result:r}=state,m=state.manifest(ds);
 if(multi)return {mode:'multi',available:state.available,commonClasses:Object.keys(equivalents),category:r.cls,
  instruction:'比较各库当前选择的模型。若请求单库分析填写 dataset。'};
 return {mode:'single',dataset:ds,available:state.available,models:m.models,classes:m.names,model:s.model,
  categories:s.scope.categories,range:{...s.scope.range,scenes:s.local?undefined:s.scope.range?.scenes?.slice(0,6)},filters:s.scope.filters,
  tab:state.tab,list:state.tab==='queue'?state.query.list:null,
  current:v?{rank:state.index+1,frame:v.current.frame,category:v.current.category}:null,
  rules:m.rules.map((n,i)=>[i+1,n])};
}
function anon(v,priv){
 if(!priv)return v;
 const {scene,uid,x,y,time,...rest}=v;return rest;
}
function caseFacts(state){
 const {frameData:v,current:s}=state;
 return {case:anon(v.case,s.local),current:anon(v.current,s.local),neighbors:v.frames,columns:'frame,gt,hits,recall%',comparison:v.comparison,
  sameObject:v.case.uid!=null,provenance:s.dataset==='waymo'?'Estimated trajectory, not GT ID':'Archived observations'};
}
function facts(state){
 if(state.multi){
  const {cls,scope,bins,weight,min,match,points,frames}=state.result;
  return {cls,frames,points,bins,min,weight,scope,
   comparable:match.filter(x=>x.weight).sort((x,y)=>y.weight-x.weight).slice(0,4).map(r=>[r.distance,r.density,r.cells.map(v=>[v.n,v.miss,v.missPct])]),
   note:'total 为关联实例观测。framePoints 是归档帧点数，interval_s 是评测帧间隔。adjustedMissPct 是共同距离×点数档，以每格跨库最小样本数为权的标准化全漏率。各库独立预测和标注口径，不能证明硬件因果。review 统计每 stride 帧抽查一帧，hiddenPct 是遍历起始偏移后完全跳过零命中原片段的平均比例，不是重推理。仅讨论 scope 列出的库。'};
 }
 const s=state.current;
 const rows=s.classes.filter(v=>s.scope.categories.includes(v.name)&&v.gt);
 const ev={...subset(s,['dataset','model','scenes','frames','totalFrames','points','miou','accuracy','gt','fn','recall','incidents','risk','common','complete','motion','recovery','impact']),
  categories:s.scope.categories,filters:s.scope.filters,
  classByLowestIoU:rows.slice().sort((x,y)=>x.iou-y.iou).slice(0,4),
  mostMissed:rows.slice().sort((x,y)=>y.fn-x.fn).slice(0,3),pairs:s.pairs.slice(0,4),pointGroups:s.grouped,
  matched:{...s.cohort,confusion:s.cohort.confusion.slice(0,4)},behavior:s.behavior,groupsByMissed:s.joint.slice(0,5),
  topSustained:s.examples.sustained.slice(0,2).map(v=>anon(v,s.local)),topEvents:s.examples.events.slice(0,2).map(v=>anon(v,s.local)),
  note:'miou及accuracy按全帧。gt,fn,recall,pointGroups 是选定类别的点级统计，不套用实例条件。matched、groupsByMissed、行为、事件才套用实例条件。实例用水平距离，点组用三维距离。missRate=实例帧全漏率。risk.low 是交通参与者召回≤50%的连续段；持续段要求连续每帧≥10点且过半错入环境≥0.5秒。'};
 if(s.sampling)ev.sampling={...subset(s.sampling,['category','framePoints','interval_s','total','distance','review']),
  note:'review 抽帧复核实验。stride=N 时每 N 帧取 1 帧，hiddenPct 是所有起始偏移平均完全跳过的零命中原片段比例，不是模型的漏分率。'};
 ev.ruleCounts=s.rules;
 return ev;
}
const packFacts=evidence=>{
 const v={...evidence};
 if(JSON.stringify(v).length>12500){
  for(const k of ['behavior','pointGroups','pairs','topSustained','topEvents','groupsByMissed']){
   if(JSON.stringify(v).length<=12500)break;delete v[k];
  }
 }
 // Keep whole objects instead of cutting JSON in the middle of a record.
 if(v.entries)while(v.entries.length>1&&JSON.stringify(v).length>16500)v.entries.pop();
 return JSON.stringify(v);
};
export function connect(read,ops){
 let memory=[],active=false,last=null,serial=0;
 const log=$('schatlog');
 function line(text,cls=''){
  const el=document.createElement('div');el.className=cls;el.textContent=text;log.append(el);log.scrollTop=log.scrollHeight;return el;
 }
 function refresh(){
  const s=read(),v=s.frameData;
  if(!s.current&&!s.result){
   $('sbound').textContent='等待有效评测范围';$('ssuggest').replaceChildren();
   return;
  }
  $('sbound').textContent=s.multi?s.available.length+' 库 · '+equivalents[s.cat]:names[s.ds]+' · '+(v?'第 '+v.current.frame+' 帧':fmt(s.current.frames)+' 帧');
  const choices=s.multi?['对比各库扫描条件、稀疏度和全漏率，哪些差异可以解释？','控制距离和点数分布后，各库还差多少？']:
   v?['这帧错成什么了？对比前后两帧。','下一帧呢？和刚才相比漏分变化多少？']:
   ['综合诊断当前验证集，先查哪些问题？','筛出连续至少 5 帧完全漏分的行人，打开最长的一段。','分析持续错入环境的案例并生成报告。'];
  $('ssuggest').replaceChildren(...choices.map(s=>{const b=document.createElement('button');b.textContent=s;b.onclick=()=>ask(s);return b}));
  if(!log.childElementCount)line('可以直接描述要排查的现象。结果来自当前模型的归档计算，切换案例或帧后可继续追问。');
  $('snotice').textContent=s.available.some(k=>s.manifest(k)&&k==='waymo')||s.local?'提问会发送文字与统计摘要给 GPT。本机归档、点云和私人轨迹编号不上传。':'提问只传检索条件和统计摘要，点云在浏览器绘制。';
 }
 async function ask(question){
  if(active||!question.trim()||(!read().current&&!read().result))return;
  active=true;$('ssend').disabled=true;$('squestion').value='';
  const initial=read(),session=serial;
  const body={workspace:'scan',question,context:JSON.stringify(context(initial)),history:JSON.stringify(memory.slice(-2))};
  line(question,'squestion');
  const reply=line('① 正在解析数据集、类别与筛选条件…');
  try{
   const {plan:p}=await post({...body,phase:'plan'});
   if(read().rev!==initial.rev||session!==serial)throw Error('分析范围已改变，上一问不会修改新结果。');
   if(p.action==='out_of_scope')throw Error('这里只分析已载入的感知评测数据。');
   if(!initial.available.includes('waymo')&&/三[个套]?数据集|三库|waymo/i.test(question)&&(p.dataset==='multi'||p.action==='compare'||!p.dataset&&initial.multi))
    throw Error('当前可分析两套公开数据。请先打开 Waymo .dascan 再进行三库对照。');
   reply.textContent='② 正在核对全量统计、筛选片段与定位帧…';
   const next=planInput(initial,p);
   if(next.multi&&p.action==='frame')throw Error('在热力图中选中一个数据集的分组后，可逐帧复核。');
   const update=next.multi!==initial.multi||(next.multi?next.cat!==initial.cat:
    next.key!==initial.ds||next.mi!==initial.models[initial.ds]||JSON.stringify(next.config)!==JSON.stringify(initial.config));
   if(update)await ops.apply(next);
   if(session!==serial)return;
   let state=read(),evidence;
   if(!state.current&&!state.result)throw Error('本轮分析已取消。');
   if(!state.multi&&p.action!=='frame'&&(p.action==='queue'||p.list||p.rank||p.rule)){
    const list=p.rule===17?'any':p.rule?'raw':p.list||(state.tab==='queue'?state.query.list:'events');
    const q={list,sort:p.order==='priority'?'':p.order||(!update&&state.query.list===list?state.query.sort:''),rule:p.rule??0};
    const page=await ops.call({kind:'page',...q,offset:0,count:Math.min(15,p.limit||5)});
    evidence={...subset(state.current,['model','dataset','frames','incidents','risk','common','complete','recovery']),
     categories:state.current.scope.categories,filters:state.current.scope.filters,condition:definitions[list],list,count:page.total,
     entries:page.items.map(v=>anon(v,state.local))};
    if(p.open||p.rank||p.action==='queue'&&p.open!==false&&!p.limit){
     await ops.queue(q,(p.rank||1)-1);state=read();
     if(state.frameData)evidence.opened=caseFacts(state);
    }
   }else if(p.action==='frame'&&!state.multi){
    if(!state.frameData)throw Error('请先在案例复核中打开目标，或指定要打开的清单与序号。');
    if(p.frame!=null||p.relative!=null)await ops.seek(p.frame??state.frameData.current.frame+p.relative);
    state=read();evidence={dataset:state.ds,model:state.current.model,...caseFacts(state)};
   }else if(state.multi&&next.slice){
    evidence={cls:state.cat,filtered:crossSlice(state.result,next.slice)};
   }else evidence=facts(state);
   const cur=state.frameData?.current;
   if(cur&&last&&cur.scene===last.scene&&cur.uid===last.uid&&cur.category===last.category&&cur.model===last.model&&cur.fn!=null&&last.fn!=null)
    evidence.delta={previous:last.frame,current:cur.frame,priorFN:last.fn,currentFN:cur.fn,fewer:last.fn-cur.fn};
   if(p.action==='report')evidence.report='将按本次筛查生成可导出的诊断报告';
   if(session!==serial)return;
   const token=state.rev;
   reply.textContent='③ 正在根据本轮证据撰写分析…';
   const {text,model}=await post({...body,phase:'answer',evidence:packFacts(evidence),context:JSON.stringify(context(state))});
   if(session!==serial)return;
   const changed=token!==read().rev;
   reply.textContent=(changed?'画面已切换。下文对应提问时的范围。\\n':'')+text.replaceAll('**','');
   $('smodelgpt').textContent=model.startsWith('gpt-6.3-astra')?'GPT-6.3 Astra':model;
   const details=document.createElement('details'),title=document.createElement('summary'),pre=document.createElement('pre');
   title.textContent='核对工具条件与数据';pre.textContent=JSON.stringify({plan:p,evidence},null,2);
   details.append(title,pre);log.append(details);
   if(changed)return;
   last=cur||null;memory.push([question.slice(0,160),p,text.slice(0,225)]);
   memory=memory.slice(-2);
   if(p.action==='report')await ops.show('report');
  }catch(e){
   const errors={too_fast:'提问过于频繁，请稍后重试。',monthly_cap:'已达到本月公共额度。',provider_429:'模型服务限流，请稍后重试。',upstream_timeout:'云端响应超时。'};
   reply.textContent=errors[e.message]||('本轮未完成。'+e.message+' 手动筛查和导出仍可用。');
   if(!$('squestion').value&&session===serial)$('squestion').value=question;
  }finally{active=false;$('ssend').disabled=false;log.scrollTop=log.scrollHeight;refresh()}
 }
 const notice=document.createElement('small');notice.id='snotice';$('sask').after(notice);
 $('sask').onsubmit=e=>{e.preventDefault();ask($('squestion').value.trim())};
 $('squestion').onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing&&!e.shiftKey){e.preventDefault();$('sask').requestSubmit()}};
 return {ask,refresh,clear(){serial++;log.replaceChildren();memory=[];last=null;$('squestion').value=''}};
}
