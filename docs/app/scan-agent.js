import {mineFacts} from './mine-view.js?v=122454';
import {framePlan,resolvedFrame,attachEvidence} from './frame-focus.js?v=122455';
import {post} from './talk.js?v=122407';
import {canonical,equivalents,crossSlice} from './scan-compare.js?v=122306';
import {lists,definitions} from './scan-charts.js?v=122451';
import {names,fmt} from './archive.js?v=122306';
import {settings} from './road-core.js?v=122407';
const $=id=>document.getElementById(id);
const keys=['speed','behavior','front','near','far','minSpeed','maxSpeed','minFrames','points','maxPoints','direction'];
const alias=name=>name==='person'?'pedestrian':name;
const clean=name=>name.toLowerCase().replace(/[· ._-]/g,'');
const subset=(obj,fields)=>Object.fromEntries(fields.map(k=>[k,obj[k]]));
export function planInput(state,p){
 const multi=p.dataset==='multi'||(!p.dataset&&(p.action==='compare'||state.multi&&!['road','boundary','response','mine','replay'].includes(p.action)));
 if(multi){
  const cat=p.category?alias(p.category):state.cat;
  if(!Object.hasOwn(equivalents,cat))throw Error('跨库共同类别为行人、汽车、卡车、自行车和摩托车。');
  const fields=['near','far','points','maxPoints'];
  const slice=fields.some(k=>p[k]!=null)?subset(p,fields):null;
  if(p.model&&!state.available.every(key=>clean(state.manifest(key).models[state.models[key]]).includes(clean(p.model)))||
     p.scene||p.first!=null||p.last!=null||keys.some(k=>!fields.includes(k)&&p[k]!=null))throw Error('跨库对照按各库完整验证集计算。可在顶部逐库切换模型，点选具体分组下钻。');
  const fieldsRoad=['seconds','width','cut','span','target'].filter(k=>p[k]!=null);
  const config=fieldsRoad.length?{road:settings({...state.config.road,...subset(p,fieldsRoad)})}:state.config;
  return {multi,cat,slice,config};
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
 if(p.anchor==null&&(p.first!=null||p.last!=null)){cfg.range={scenes:cfg.range?.scenes||[],lo:p.first,hi:p.last}}
 for(const k of keys)if(p[k]!=null)(cfg.filters??={})[k]=p[k];
 const changes=Object.fromEntries(['seconds','width','target','cut','span'].filter(k=>p[k]!=null).map(k=>[k,p[k]]));
 if(Object.keys(changes).length)cfg.road=settings({...cfg.road,...changes});
 return {key,mi,multi,config:cfg};
}
// Standalone requests for aggregate metrics do not require any local rows,
// previous turns, selected frames or model-by-class breakdowns.
function totalsTopic(s,text){
 if(!s.local||s.multi||s.ds!=='waymo'||s.frameData||s.current?.mine?.external)return null;
 if(/(分别按|按类|分组|分档|每类|各类|车型|各场景|哪个|哪类|第\s*[一二三四五六七八九十\d]|这段|这一段|前一|下一|当前帧|上次|刚才|上一|对比|比较|打开|跳转|清单|报告|导出|group by|per class|previous|next|open|case|breakdown)/i.test(text))return null;
 if(s.tab==='mine'&&s.current?.mine?.test&&/随机|峰值命中|整段命中|命中率|random|hit rate/i.test(text))return 'mine';
 if(s.tab==='response'&&/中位|分位|p\s*(?:50|90)|median|percentile/i.test(text)&&
    !/匀速|接近|横向|时延|延迟|时间差|带内|速度|投影|delay|speed|radius|velocity/i.test(text))return 'response';
 return null;
}
function totalsContext(s,topic){
 return {mode:'single',dataset:s.ds,tab:topic,model:s.current.model,
  ...(topic==='mine'?{mine:{validated:true,budget:s.current.mine.budget}}:
    {experiment:subset(s.current.response.opts,['seconds','width'])})};
}
function totalsFacts(topic,e){
 if(topic==='mine'&&e.validation&&!e.current&&!e.view)return {
  validation:subset(e.validation,['n','hits','exact','random']),
  note:'已揭盲。n 为预算内入选段数，hits 为整段命中数，exact 为推荐峰值同帧同类命中数，random 为同预算随机整段命中率均值（%）。'};
 if(topic==='response'&&e.response&&!e.case&&!e.opened)return {
  response:{counts:subset(e.response.counts,['response','pending']),...subset(e.response,['median','p90'])},
  note:'response 为已确认恢复段数，pending 为未确认段数。自车行程分位数单位为米，只统计已确认段，未确认段不补零。',recoveryRule};
 throw Error('本次仅请求汇总，未发送案例或明细。请确认当前统计页与筛选条件。');
}
function context(state){
 const {ds,multi,current:s,frameData:v,result:r}=state,m=state.manifest(ds);
 if(multi)return {mode:'multi',available:state.available,commonClasses:Object.keys(equivalents),category:r.cls,
  instruction:'比较各库当前选择的模型。若请求单库分析填写 dataset。'};
 return {mode:'single',dataset:ds,available:state.available,models:m.models,classes:m.names,model:s.model,
  categories:s.scope.categories,range:{...s.scope.range,scenes:s.local?undefined:s.scope.range?.scenes?.slice(0,6)},filters:s.scope.filters,
  mine:state.tab==='mine'&&s.mine?{external:s.mine.external,rank:s.mine.index+1,frame:s.local?undefined:s.mine.n,mode:s.mine.mode,budget:s.mine.budget,validated:!!s.mine.test}:null,
  experiment:state.tab==='response'||v?.case?.response?responseOptions(s):s.road?.opts,tab:state.tab,list:state.tab==='queue'?state.query.list:null,
  current:v?{rank:state.index+1,frame:v.current.frame,category:v.current.category}:null,
  rules:m.rules.map((n,i)=>[i+1,n])};
}
function anon(v,priv){
 if(v.response?.steps)v={...v,response:{...v.response,steps:undefined}};
 if(!priv)return v;
 const {scene,uid,x,y,time,ghost,...rest}=v;
 if(ghost)rest.ghost=subset(ghost,['to','peak','inside','eligible']);return rest;
}
function caseFacts(state){
 const {frameData:v,current:s}=state;
 return {projection:v.road?subset(v.road,['anchor','elapsed','width','offset','inside','delta','ambiguous']):null,projectionNote:'delta 单位秒，正为目标先到，负为自车先到，空值表示无唯一内部投影',testFrames:v.testFrames?.slice(0,24),testColumns:'frame,gt,tp,toEnvironment,oldPointPass,trialPointPass',mode:v.playback?'整帧指定类别':'案例',case:anon(v.case,s.local),current:anon(v.current,s.local),neighbors:v.frames,columns:'frame,gt,hits,recall%',comparison:v.comparison,
  sameObject:v.case.uid!=null,provenance:s.dataset==='waymo'?'Estimated trajectory, not GT ID':'Archived observations'};
}
// Keep the point-count trial cutoff out of proximity distances.
function responseOptions(s){
 const {seconds,width}=s.response.opts;
 return {seconds,width,entryRadiusMeters:width,passGapSeconds:0.5};
}
function responseFacts(s){
 const {opts,...stats}=s.response;
 return {dataset:s.dataset,model:s.model,frames:s.frames,response:{...stats,opts:responseOptions(s)},
  responseNote:'分母为低召回片段。inBand/eligible 是实驶带内，closePass/eligible 同时通过时间差≤0.5秒，forecast/velocities 为匀速进入圆域。实驶路径半宽与匀速圆域半径均为 width 米，路径全宽为其两倍。median、p90 为已确认恢复前的自车行程米，pending 不进入分位数。当前段只读 case.response，forecast.dca 是匀速最近距，ttc 是首次进入秒数，observedMin 是实际观测最近距。不可推断碰撞。'};
}
function facts(state){
 if(state.multi){
  const {cls,scope,bins,weight,min,match,points,frames}=state.result;
  return {cls,frames,points,bins,min,weight,scope,roadByDataset:state.result.rows.map(v=>({dataset:v.dataset,...v.road})),
   comparable:match.filter(x=>x.weight).sort((x,y)=>y.weight-x.weight).slice(0,4).map(r=>[r.distance,r.density,r.cells.map(v=>[v.n,v.miss,v.missPct])]),
   note:'total 为关联实例观测。framePoints 是归档帧点数，interval_s 是评测帧间隔。adjustedMissPct 是共同距离×点数档，以每格跨库最小样本数为权的标准化全漏率。各库独立预测和标注口径，不能证明硬件因果。review 统计每 stride 帧抽查一帧，hiddenPct 是遍历起始偏移后完全跳过零命中原片段的平均比例，不是重推理。仅讨论 scope 列出的库。'};
 }
 const s=state.current;
 if(state.tab==='mine'&&s.mine)return mineFacts(s);
 if(state.tab==='response')return responseFacts(s);
 if(state.tab==='road')return {dataset:s.dataset,model:s.model,frames:s.frames,road:s.road,
  reverse:s.reverse,examples:s.examples.path.slice(0,2).map(v=>anon(v,s.local)), note:'锚在片段首帧，位置接近不代表碰撞，时间差只看唯一非端点，all 为每观测重新起算。'};
 if(state.tab==='boundary'){
  const b=s.boundary;
  return {dataset:s.dataset,model:s.model,frames:s.frames,road:s.road,boundary:b?{category:b.category,bands:b.bands,supportedBands:b.supported,approach:b.approach}:null,
   note:'水平米分档0/10/20/30/40/50/70+。配对门槛以同一低召回片段为单位，原10点0.5秒，严格过半错入环境。置信区间按场景或百帧块重采样。只声明从近至远连续通过的有界档。'};
 }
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
 if(JSON.stringify(v).length>19000&&v.sampling)delete v.sampling.distance;
 if(JSON.stringify(v).length>19000&&v.selectedCell)delete v.boundary?.bands;
 if(JSON.stringify(v).length>19500)throw Error('该范围的证据较多，请缩小场景范围或指定一个分组。');
 return JSON.stringify(v);
};
const recoveryRule='驾驶影响以召回率 ≤ 50% 为低召回。连续 3 帧召回率均严格大于 50% 才确认稳定恢复，恰好 50% 不计入。start 是首帧，confirm 是第 3 帧。此规则与疑似遮挡恢复的含等号门槛不同。';
// A contradictory threshold changes whether a borderline frame can close a case.
export function checkedResponse(e,answer){
 if(!e.recoveryRule)return answer;
 const inclusive=/(?:不低于|至少|大于等于|大于或等于|≥|>=|at least)\s*(?:50(?:\.0+)?\s*[%％]|一半|0\.5\b(?!\s*(?:s|秒|米|m)))|50\s*[%％]\s*(?:及以上|以上)/i;
 // Other percentages and the occlusion metric can legitimately be inclusive.
 const invalid=answer.split(/[。！？；\n]/).some(line=>inclusive.test(line)&&
  /恢复|连续\s*[三3]\s*帧|recover/i.test(line)&&!/遮挡|occlusion/i.test(line));
 if(!invalid)return answer;
 const s=e.opened||e,c=s.current,v=s.case?.response;
 const current=c?.gt!=null&&c.tp!=null?'第 '+c.frame+' 帧真值 '+c.gt+' 点，命中 '+c.tp+' 点，漏分 '+(c.gt-c.tp)+' 点。':'';
 const when=v?.confirm!=null?'第 '+v.start+' 帧进入稳定恢复，第 '+v.confirm+' 帧确认。':v?'当前窗口尚未确认稳定恢复。':'';
 const summary=e.response?.counts?'本范围确认恢复 '+e.response.counts.response+' 段，未确认 '+e.response.counts.pending+' 段。':'';
 return current+when+summary+'工具核对后的恢复标准为连续 3 帧召回率均严格大于 50%，恰好 50% 仍属低召回。';
}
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
  if(s.tab==='mine'&&s.current?.mine)$('sbound').textContent=(s.current.mine.external?'本机自带预测':names[s.ds])+' · '+s.current.mine.frames+' 帧';
  const choices=s.multi?['对比各库扫描条件、稀疏度和全漏率，哪些差异可以解释？','控制距离和点数分布后，各库还差多少？']:
   s.tab==='response'?['从低召回到稳定恢复，自车行程中位数及 P90 是多少？','按恢复前自车行程排序，打开第一段，分别告诉我恢复和确认在哪帧。']:
   s.tab==='mine'?(s.current.mine?.external?['分析自带预测中当前候选的分歧，哪些证据还需人工看？']:['不使用真值，盲选 100 段优先复核的片段。','对刚才的盲选揭盲验收，比较同预算随机抽样和峰值命中。']):
   s.tab==='road'?['有多少低召回片段位于未来 3 秒实驶路径两侧 2 米内？其中时间也接近的有多少？','打开第一个路径内低召回片段，分析恢复情况。']:
   s.tab==='boundary'?['行人召回目标设为 90%，哪些距离档有证据支持？','把持续门槛从 10 点降到 5 点，新增了多少片段？']:
   v?['这帧错成什么了？对比前后两帧。','下一帧呢？和刚才相比漏分变化多少？']:
   ['综合诊断当前验证集，先查哪些问题？','筛出连续至少 5 帧完全漏分的行人，打开最长的一段。','分析持续错入环境的案例并生成报告。'];
  $('ssuggest').replaceChildren(...choices.map(s=>{const b=document.createElement('button');b.textContent=s;b.onclick=()=>ask(s);return b}));
  if(!log.childElementCount)line('可以直接描述要排查的现象。结果来自当前模型的归档计算，切换案例或帧后可继续追问。');
  $('snotice').textContent=s.current?.mine?.external||s.available.some(k=>s.manifest(k)&&k==='waymo')||s.local?'提问会发送文字与统计摘要给 GPT。本机归档、点云和私人轨迹编号不上传。':'提问只传检索条件和统计摘要，点云在浏览器绘制。';
 }
 async function ask(question){
  if(active||!question.trim()||(!read().current&&!read().result))return;
  ops.pause();active=true;$('ssend').disabled=true;$('squestion').value='';
  const initial=read(),session=serial;
  const priorView=initial.tab==='mine'?initial.current?.mine?.view:null;
  const topic=totalsTopic(initial,question);
  const body={workspace:'scan',question,context:JSON.stringify(topic?totalsContext(initial,topic):context(initial)),history:JSON.stringify(topic?[]:memory.slice(-2))};
  line(question,'squestion');
  const reply=line('① 正在解析数据集、类别与筛选条件…');
  try{
   const {plan:rawPlan}=await post({...body,phase:'plan'});
   const p=framePlan(rawPlan,priorView||initial.frameData?.current);
   if(read().rev!==initial.rev||session!==serial)throw Error('分析范围已改变，上一问不会修改新结果。');
   if(p.action==='out_of_scope')throw Error('这里只分析已载入的感知评测数据。');
   if(!initial.available.includes('waymo')&&/三[个套]?数据集|三库|waymo/i.test(question)&&(p.dataset==='multi'||p.action==='compare'||!p.dataset&&initial.multi))
    throw Error('当前可分析两套公开数据。请先打开 Waymo .dascan 再进行三库对照。');
   reply.textContent='② 正在核对全量统计、筛选片段与定位帧…';
   const next=planInput(initial,p);
   if(next.multi&&p.action==='frame')throw Error('在热力图中选中一个数据集的分组后，可逐帧复核。');
   const update=next.multi!==initial.multi||(next.multi?next.cat!==initial.cat||JSON.stringify(next.config)!==JSON.stringify(initial.config):
    next.key!==initial.ds||next.mi!==initial.models[initial.ds]||JSON.stringify(next.config)!==JSON.stringify(initial.config));
   if(initial.tab==='mine'&&initial.current?.mine?.external&&(update||!['mine','overview','frame'].includes(p.action)))throw Error('自带预测仅支持当前清单分析。请通过本页报告导出，或返回归档再切换条件。');
   if(update)await ops.apply(next);
   if(session!==serial)return;
   const keepCase=!update&&!next.multi&&p.action==='response'&&initial.tab==='queue'&&
    initial.frameData?.case?.response&&!p.list&&!p.rank&&!p.uid;
   if(!next.multi&&!keepCase&&(['road','response','boundary','replay'].includes(p.action)||update&&initial.tab==='replay'&&p.action==='frame'))
    await ops.show(p.action==='frame'?'replay':p.action);
   let state=read(),evidence;
   if(!state.current&&!state.result)throw Error('本轮分析已取消。');
   if(keepCase){
    if(p.frame!=null||p.relative!=null){
     await ops.seek(p.frame??state.frameData.current.frame+p.relative);state=read();
    }
    evidence={...responseFacts(state.current),...caseFacts(state)};
   }else if(!state.multi&&(p.action==='mine'||state.tab==='mine'&&['overview','frame'].includes(p.action)&&!p.list)){
    const validate=p.validate===true&&!/(不要|暂不|不做|不使用|先不|不看|不揭|勿|禁止|无需|without|do not)/i.test(question);
    // A reference to the already selected clip must not implicitly seek its peak.
    const r=state.current.mine,stay=state.tab==='mine'&&r&&p.rank===r.index+1;
    const peak=stay&&/(?:回到|定位到?|跳到|切到|打开|返回|go to|return to)\s*(?:推荐|峰值|peak)/i.test(question);
    const rank=stay&&!peak?undefined:p.rank;
    await ops.mine({budget:p.budget,cap:p.cap,mode:p.signal,validate,rank,frame:p.frame,relative:p.relative});
    state=read();
    const summaryOnly=state.local&&!state.current.mine.external&&p.rank==null&&p.frame==null&&p.relative==null&&p.action!=='frame'&&
     !/(?:当前帧|这[一段]*帧|这个案例|当前候选|当前片段|这一段|这段|this (?:case|clip|frame))/i.test(question);
    evidence=mineFacts(state.current,summaryOnly);
   }else if(!state.multi&&p.uid&&p.anchor!=null){
    await ops.anchor({scene:p.scene||state.current.scope.range?.scenes?.[0],uid:p.uid,anchor:p.anchor,frame:p.frame});state=read();
    evidence={dataset:state.ds,model:state.current.model,...caseFacts(state)};
   }else if(!state.multi&&p.action!=='frame'&&(p.action==='queue'||p.list||p.rank||p.rule)){
    const list=p.rule===17?'any':p.rule?'raw':p.list||(state.tab==='queue'?state.query.list:'events');
    if(list==='ghost')await ops.reverse();
    const q={list,sort:p.order==='priority'?'':p.order||(!update&&state.query.list===list?state.query.sort:''),rule:p.rule??0};
    const page=await ops.call({kind:'page',...q,offset:0,count:Math.min(15,p.limit||5)});
    evidence={...subset(state.current,['model','dataset','frames','incidents','risk','common','complete','recovery']),
     categories:state.current.scope.categories,filters:state.current.scope.filters,condition:definitions[list],list,count:page.total,
     entries:page.items.map(v=>anon(v,state.local))};
    if(p.uid||p.open||p.rank||p.action==='queue'&&p.open!==false&&!p.limit){
     const i=p.uid?await ops.call({kind:'locate',...q,uid:p.uid,scene:p.scene}):(p.rank||1)-1;
     await ops.queue(q,i);if(p.frame!=null)await ops.seek(p.frame);state=read();
     if(state.frameData)evidence.opened=caseFacts(state);
    }
   }else if(p.action==='frame'&&!state.multi){
    if(!state.frameData)throw Error('请先在案例复核中打开目标，或指定要打开的清单与序号。');
    if(p.frame!=null||p.relative!=null)await ops.seek(p.frame??state.frameData.current.frame+p.relative);
    state=read();evidence={dataset:state.ds,model:state.current.model,...caseFacts(state)};
   }else if(state.multi&&next.slice){
    evidence={cls:state.cat,filtered:crossSlice(state.result,next.slice)};
   }else evidence=facts(state);
   if(state.current?.boundary&&p.action==='boundary'&&p.near!=null){
    const row=[0,10,20,30,40,50,70].indexOf(p.near),col=[1,6,11,21,51,101].indexOf(p.points);
    if(row>=0&&col>=0)evidence.selectedCell=state.current.boundary.cells[row*6+col];
    else if(row>=0)evidence.selectedBand=state.current.boundary.bands[row];
   }
   const cur=state.frameData?.current;
   if(evidence.view&&(p.action==='frame'||p.frame!=null||p.relative!=null)){
    evidence.resolvedFrame=resolvedFrame(priorView,evidence.view,{...p,action:'frame'});
   }else if(p.action==='frame')evidence.resolvedFrame=resolvedFrame(initial.frameData?.current,cur,p);
   if(cur&&last&&cur.scene===last.scene&&cur.uid===last.uid&&cur.category===last.category&&cur.model===last.model&&cur.fn!=null&&last.fn!=null)
    evidence.delta={previous:last.frame,current:cur.frame,priorFN:last.fn,currentFN:cur.fn,fewer:last.fn-cur.fn};
   if(!state.multi&&(p.action==='road'||p.action==='boundary'||p.list&&Object.hasOwn(state.current.road.listCounts,p.list)))evidence.road=state.current.road;
   if(!state.multi&&['response','pending','closePass','inBand','forecast'].includes(state.query.list)&&state.frameData?.case?.response){
    const stats=responseFacts(state.current);
    evidence.experiment=stats.response.opts;
    if(evidence.case?.response||evidence.opened?.case?.response){
     evidence.response=stats.response;evidence.responseNote=stats.responseNote;
    }
   }
   if(evidence.response||evidence.case?.response||evidence.opened?.case?.response||
      ['response','pending','closePass','inBand','forecast'].includes(evidence.list))evidence.recoveryRule=recoveryRule;
   if(p.action==='report')evidence.report='将按本次筛查生成可导出的诊断报告';
   if(session!==serial)return;
   if(topic){
    if(state.ds!==initial.ds||state.tab!==topic||state.multi||!state.local||state.current.model!==initial.current.model)
     throw Error('已切换范围，未发送汇总。请在新范围重新提问。');
    evidence=totalsFacts(topic,evidence);
   }
   const token=state.rev;
   reply.textContent='③ 正在根据本轮证据撰写分析…';
   const {text,model}=await post({...body,phase:'answer',evidence:packFacts(evidence),context:JSON.stringify(topic?totalsContext(state,topic):context(state))});
   if(session!==serial)return;
   const changed=token!==read().rev;
   // The mining 'current' record is the ranked peak, not necessarily the displayed scan.
   const frameEvidence=evidence.view?{...evidence,current:evidence.view.evaluation||evidence.view}:evidence;
   reply.textContent=(changed?'画面已切换。下文对应提问时的范围。\\n':'')+attachEvidence(reply,frameEvidence,checkedResponse(evidence,text.replaceAll('**','')));
   $('smodelgpt').textContent=model.startsWith('gpt-6.3-astra')?'GPT-6.3 Astra':model;
   const details=document.createElement('details'),title=document.createElement('summary'),pre=document.createElement('pre');
   title.textContent='核对工具条件与数据';pre.textContent=JSON.stringify({plan:p,...(rawPlan===p?{}:{rawPlan}),evidence},null,2);
   details.append(title,pre);log.append(details);
   if(changed)return;
   last=cur||null;memory.push([question.slice(0,160),p,reply.textContent.slice(0,225)]);
   memory=memory.slice(-2);
   if(p.action==='report')await ops.show('report');
  }catch(e){
   const errors={'Failed to fetch':'网络连接中断，未自动重发以免重复计费。提问已保留，请检查连接后再发送。',too_fast:'提问过于频繁，请稍后重试。',monthly_cap:'已达到本月公共额度。',provider_429:'模型服务限流，请稍后重试。',upstream_timeout:'云端响应超时。'};
   reply.textContent=errors[e.message]||('本轮未完成。'+e.message+' 手动筛查和导出仍可用。');
   if(!$('squestion').value&&session===serial)$('squestion').value=question;
  }finally{active=false;$('ssend').disabled=false;log.scrollTop=log.scrollHeight;refresh()}
 }
 const notice=document.createElement('small');notice.id='snotice';$('sask').after(notice);
 $('sask').onsubmit=e=>{e.preventDefault();ask($('squestion').value.trim())};
 $('squestion').onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing&&!e.shiftKey){e.preventDefault();$('sask').requestSubmit()}};
 return {ask,refresh,clear(){serial++;log.replaceChildren();memory=[];last=null;$('squestion').value=''}};
}
