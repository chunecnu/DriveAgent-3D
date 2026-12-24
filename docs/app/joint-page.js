import {traceView} from './trace-view.js';
import {cached,fmt} from './archive.js?v=122306';
import {points} from './cloud.js?v=122407';
import {options,download} from './scan-view.js?v=122451';
import {hint,btn,block} from './scan-charts.js?v=122451';
import {esc,table} from './report.js?v=122407';
import {topics,auditText} from './joint-core.js?v=122454';
import {headline,summaryView,association,tails,jpaint,frameText} from './joint-view.js?v=122407';
import {framePlan,resolvedFrame,attachEvidence} from './frame-focus.js?v=122455';
import {post} from './talk.js?v=122407';

const labels={summary:'联合概览',track:'关联对照',trace:'失效归因',tail:'长尾组合',review:'逐帧证据',report:'图文报告'};
const fields={near:'距离 ≥ m',far:'距离 < m',points:'最少点数',maxPoints:'最多点数',minSpeed:'速度 ≥ m/s',maxSpeed:'速度 < m/s',lo:'起始帧',hi:'结束帧'};
const choices={v:{0:'单帧输入',1:'多帧输入'},order:{risk:'优先复核',time:'按帧号'},neighbor:{'':'同类距离不限',near:'同类 ≤ 6 m',far:'同类 > 6 m'},history:{'':'全部历史长度',cold:'无历史扫描',full:'9 次历史扫描'}};
const select=(id,data,value)=>'<select aria-label="'+id+'" id="'+id+'">'+options(data,value)+'</select>';
const cases=[['近邻换号 · 0524','scene-0524','f9c646dc',34],['恢复关联 · 0559','scene-0559','509727ab',3]];
const settings=q=>Object.fromEntries(Object.entries(q).filter(([,v])=>v!==''&&v!=null));
// Ground truth identity stays fixed while predicted track IDs can change.
export function addFramePair(e,before,after){
 if(!before?.models||!after?.models||before.n===after.n)return;
 if(before.scene!==after.scene||before.uid!==after.uid||before.category!==after.category)
  throw Error('目标已变化，请重新选择同一实例。');
 const {scene,n,category,uid,gt,neighbor}=before;
 const models=before.models.map(({score,hit,id,ids,tp,predictions})=>({
  score,hit,id,ids,tp,topError:predictions.find(([name])=>name!==category)||null
 }));
 e.origin={scene,n,category,uid,gt,neighbor,models,multiMinusSingle:gt?models[1].tp-models[0].tp:null};
 e.frameRule='selected 是切换后的当前帧。origin 是提问时的原帧，保留原帧问到的单帧和多帧差异、错分类别。两帧均须逐帧核实检出与 ID。models[1].id 为多帧在线，0 表示无 ID，hit 为分数过线。按时间先后报变化，neighbor 是最近同类距离米，不能证明换号原因。';
}
function pairLine(v){
 const [a,b]=v.models,delta=v.multiMinusSingle;
 return '切换前第 '+v.n+' 帧　·　单帧 '+a.tp+' / '+v.gt+'　·　多帧 '+b.tp+' / '+v.gt+
  (delta?'（'+(delta>0?'多':'少')+Math.abs(delta)+' 点）':'')+
  (b.topError?'　·　主要错为 '+b.topError[0]+' '+b.topError[1]+' 点':'')+
  '　·　多帧'+(b.hit?'检出':'未检出')+'，在线 ID '+(b.id||'—');
}
export function jointPage(root,lang=()=>{}){
 const $=id=>root.querySelector('#'+id);
 let worker,serial=0,work=new Map(),job=0,turn=0,meta,archive,s,selection,drawn,observer,mode='diff',wide=false;
 let rerunning=null,tab='summary',rare=false,asking=false,history=[],timer,playing=false;
 const busy=(label='')=>{if($('jstatus'))$('jstatus').textContent=label};
 function fail(e){busy(e.message||'载入失败，请重试。');stop()}
 function call(p){
  const id=++serial;
  return new Promise((resolve,reject)=>{work.set(id,{resolve,reject});worker.postMessage({id,p})});
 }
 function stop(){
  clearTimeout(timer);playing=false;
  if($('jplay'))$('jplay').textContent='播放';
 }
 function pause(){
  job++;turn++;rerunning=null;stop();observer?.disconnect();worker?.terminate();worker=null;meta=null;s=null;
  selection=null;drawn=null;history=[];asking=false;
  for(const v of work.values())v.reject(Error('已切换页面'));work.clear();root.replaceChildren();
 }
 function header(){
  root.innerHTML='<div class="srow shead"><div><h1>检测 · 分割 · 跟踪联合诊断</h1><p>nuScenes　/　LitePT-S DetSeg　·　'+fmt(meta.count)+' 帧验证归档　·　两套模型</p></div>'+
   '<div class="srow spush"><a href="#scan/nuscenes" class="slink">返回全量分析</a>'+btn('生成报告','class="daction dprimary" data-jtab="report"')+'</div></div>'+
   '<div id="jform" class="sblock"></div><p role="status" id="jstatus"></p><div class="jgrid"><div><nav class="srow" id="jnav"></nav><div id="jbody"></div></div>'+
   '<aside id="jagent" class="sblock"><div class="srow"><h2>诊断 Agent</h2><small class="spush">GPT-6.3 Astra</small></div>'+
   '<div id="jlog" aria-live="polite"></div><div id="jasktips"></div><form id="jask"><textarea rows="3" maxlength="900" required id="jprompt" placeholder="追问当前案例，或描述要筛查的目标…"></textarea>'+
   '<div class="srow"><small id="jbound"></small><button id="jsend" class="daction dprimary spush">发送</button></div></form>'+hint('仅发送文字和本次分析的统计摘要，原始点云留在浏览器。')+'</aside></div>';
  $('jask').onsubmit=e=>{e.preventDefault();ask($('jprompt').value)};
  line('可按类别、距离、速度、点数和历史扫描筛选。打开案例后，可直接追问前后帧的检测框、语义和轨迹 ID。');
 }
 function controls(){
  const q=s.q;
  const inputs=Object.entries(fields).map(([k,l])=>'<label>'+l+'<input type="number" min="0" step="'+(['near','far','minSpeed','maxSpeed'].includes(k)?'any':1)+'" id="jf'+k+'" value="'+esc(q[k]??'')+'"></label>').join('');
  const sources=Object.fromEntries(meta.classes.map((k,i)=>[i,k]));
  const selected=q.scenes||[];
  $('jform').innerHTML='<div class="srow">'+select('jv',choices.v,s.focus)+select('jc',{'-1':'全部检测类',...sources},q.c??-1)+
   select('jscene',{'':selected.length?selected.length+' 个场景':'全部场景',...Object.fromEntries(meta.scenes.map(n=>[n,n]))},q.scene??'')+
   select('jneighbor',choices.neighbor,q.neighbor??'')+select('jhistory',choices.history,q.history??'')+
   btn('场景与条件','id="jexpand"')+btn('重置','id="jclear"')+'<small class="spush">'+fmt(s.nframes)+' 帧　·　'+fmt(s.counts.all)+' 个目标帧</small></div>'+
   '<div id="jadvanced" hidden><div class="sfields">'+inputs+'</div><div class="srow">'+btn('全选','id="jall"')+btn('清空','id="jnone"')+hint('各场景使用原始帧号。速度为真实中心跨帧水平位移 / 秒，未知速度不进入速度筛选。')+'</div>'+
   '<div class="schecks sscenegrid">'+meta.scenes.map(n=>'<label><input type="checkbox" value="'+esc(n)+'" '+((q.scene?q.scene===n:!selected.length||selected.includes(n))?'checked':'')+'>'+esc(n)+'</label>').join('')+'</div>'+btn('应用范围','id="japply" class="daction dprimary"')+'</div>'+
   (q.tail||q.uid||Object.keys(fields).some(k=>q[k]!=null)?hint('附加条件　'+esc([q.tail,q.uid,...Object.entries(fields).filter(([k])=>q[k]!=null).map(([k,n])=>n+' '+q[k])].filter(Boolean).join(' · '))):'')+
   '<div class="srow jshort"><small>重点复核</small>'+cases.map(([n],i)=>btn(n,'class="slink" data-jdemo="'+i+'"')).join('')+btn('多帧新增漏框','class="slink" data-jdemo="2"')+btn('近距同类聚集','class="slink" data-jdemo="3"')+hint('示例会重置范围')+'</div>';
 }
 function navigation(){
  $('jnav').innerHTML=Object.entries(labels).map(([k,v])=>btn(v,'data-jtab="'+k+'" aria-pressed="'+(tab===k)+'"')).join('');
  root.querySelector('.jgrid').classList.toggle('jreporting',tab==='report');
  const d=selection?.d;
  $('jbound').textContent=d?d.scene+' · '+d.n+' 帧':fmt(s.nframes)+' 帧 · '+(s.focus?'多帧':'单帧');
  const tips=tab==='trace'?['低召回时多少仍检出？降到0.25能恢复多少匹配？','做5米中心替换对照，校正后恢复和损失各多少？']:d?['这一帧是检测框不准、语义错分，还是关联换号？','上一帧呢？同一辆车的三列 ID 怎么变化？']:
   ['冻结检测结果对比三种关联策略，哪些分组反而变差？','查 10 米内有同类近邻的汽车，打开第一条新增换号。','找出多帧检出但分割低召回的行人，打开第一例。'];
  $('jasktips').innerHTML=tips.map(t=>btn(t,'class="slink" data-jask="1"')).join('');
 }
 function resetPaint(){
  stop();observer?.disconnect();observer=null;drawn=null;
 }
 function methods(){
  return block('复核口径',Object.values(auditText).map(hint).join('')+hint('GT 范围为检测类且至少有激光或雷达点，不套用官方类别距离范围。上方阈值统计仅供案例检索。未匹配框可能是范围边界、漏标或定位偏差。'));
 }
 async function run(q,target='summary',pick={}){
  const id=++job;resetPaint();busy('按帧核对检测、语义和跟踪记录…');
  // An old tab/case click must not supersede a worker run and leave a stale revision.
  rerunning=id;
  const panels=[$('jbody'),$('jnav'),$('jagent')];
  for(const el of panels)el.inert=true;
  try{
   const next=await call({kind:'run',q:settings(q)});
   if(id!==job)return;
   s=next;selection=null;rare=false;controls();return await show(target,pick);
  }finally{
   if(rerunning===id){rerunning=null;for(const el of panels)el.inert=false}
  }
 }
 function listBar(){
  const counts=Object.fromEntries(Object.entries(topics).map(([k,n])=>[k,n+'　'+fmt(s.counts[k])]));
  return '<div class="srow">'+select('jtopic',counts,s.key)+select('jorder',choices.order,s.q.order||'risk')+
   btn('CSV','data-jexport="csv" class="spush"')+btn('JSON','data-jexport="json"')+'</div>'+
   hint((['added','fixed','persistent','pair'].includes(s.key)?auditText.pair: ['switch','gap','late','confirm','absent'].includes(s.key)?auditText.track:auditText.detect)+
   ' 导出全部 '+fmt(s.counts[s.key])+' 条。')+
   '<div class="srow"><input placeholder="真值 ID 前缀" id="juid" maxlength="32"><input type="number" placeholder="帧号" min="1" id="jnum">'+btn('定位','id="jlocate"')+'</div>';
 }
 function tableView(){
  const start=Math.floor(selection.index/8)*8;
  return table(['序号','场景','帧','类别','真值 ID','点数','距离 m','速度 m/s'],selection.rows.map((r,i)=>[
   btn(start+i+1,'data-jpick="'+(start+i)+'" aria-pressed="'+(start+i===selection.index)+'"'),
   btn(r.scene,'data-jpick="'+(start+i)+'" class="slink"'),r.n,r.category,r.uid?.slice(0,8)??'—',fmt(r.gt),r.distance?.toFixed(2)??'—',r.speed?.toFixed(2)??'—']))+
   '<div class="srow sright">'+btn('上一页','data-jpick="'+(start-8)+'" '+(start?'':'disabled'))+fmt(selection.index+1)+' / '+fmt(s.counts[s.key])+
   btn('下一页','data-jpick="'+(start+8)+'" '+(start+8<s.counts[s.key]?'':'disabled'))+'</div>';
 }
 function visual(d,print=false){
  const list=d.models?[0,1]:[s.focus];
  return '<div class="srow"><h2>'+esc(d.scene)+'　/　'+d.n+' 帧　·　'+esc(d.category)+'</h2>'+
   (print?'':'<span class="spush"></span>'+select('jpaint',{diff:'语义正误',truth:'语义真值',pred:'预测分布'},mode)+btn(wide?'聚焦目标':'整帧 BEV','id="jwide"'))+'</div>'+
   hint(esc(d.uid||'未匹配预测框')+'　·　定位帧 '+(d.base??d.n))+'<div class="jpics">'+list.map(v=>'<canvas data-variant="'+v+'"></canvas>').join('')+'</div>'+
   hint('白虚线为真值，黄线为检出，紫线为低分支持框。'+(d.models?(!print&&mode==='pred'?'按预测类别着色，色标见下方。':!print&&mode==='truth'?'蓝色为该真值目标的可归属点。':'青色命中、橙色漏分，语义只绘制可归属目标的点。'):'该帧无匹配真值。')+'灰色为点云背景预览。')+
   (!print&&d.models?'<div class="srow">'+btn('‹ 上一帧','data-jstep="-1"')+btn('播放','id="jplay"')+btn('下一帧 ›','data-jstep="1"')+btn('定位帧','data-jframe="'+d.base+'"')+'<small class="spush">按同一真值核对，仅列可见观测</small></div>':'')+frameText(d,s,print,mode);
 }
 function draw(){
  if(!selection||!drawn)return;
  for(const can of root.querySelectorAll('canvas[data-variant]'))jpaint(can,selection.d,selection.cloud,drawn,+can.dataset.variant,mode,wide);
 }
 async function choose(pick={},auto=false){
  if(!auto)stop();
  const id=++job;observer?.disconnect();busy('正在校验当前目标的语义点和预测框…');
  const row=await call({kind:'case',revision:s.revision,index:pick.index??0,uid:pick.uid,frame:pick.frame});
  if(id!==job)return;
  const bg=await points({ds:'nuscenes',m:archive},row.d.f,false);
  if(id!==job)return;
  selection=row;drawn=bg;
  renderSelected(row);
 }
 function renderSelected(row){
  observer?.disconnect();
  $('jbody').innerHTML=block('失效清单',listBar())+block('逐帧对照',visual(row.d),'jcase')+block('同组记录',tableView())+methods();
  observer=new ResizeObserver(draw);observer.observe(root.querySelector('.jpics'));
  draw();navigation();busy('');lang();
  const trace=root.querySelector('.jtrace'),cur=trace?.querySelector('[aria-pressed=true]');
  if(trace&&cur)trace.scrollLeft=cur.offsetLeft-trace.offsetLeft-trace.clientWidth/2;
  if(playing&&$('jplay')){
   $('jplay').textContent='暂停';timer=setTimeout(()=>step(1,true).catch(fail),520);
  }
 }
 async function step(n,auto=false){
  const d=selection?.d;if(!d)return;
  if(!d.series.some(v=>v.n===d.n+n)){stop();if(!auto)busy('所选范围内该相邻帧没有同目标记录。');return}
  await choose({index:selection.index,frame:d.n+n},auto);
 }
 async function trace(gate=s.trace.counter?.gate||5){
  if(s.trace.counter?.gate===gate)return;
  const stamp=job,v=s;
  busy('对照固定汽车帧对，重放中心关联…');
  const counter=await call({kind:'trace',revision:v.revision,gate});
  if(stamp===job){v.trace.counter=counter;busy('')}
 }
 async function show(target,pick={}){
  job++;resetPaint();tab=target;navigation();busy('');
  const body=$('jbody');
  if(target==='review'){
   if(!s.counts[s.key]){
    selection=null;navigation();body.innerHTML=block('失效清单',listBar()+'<p class="sempty">此范围没有匹配记录。请切换清单或调整条件。</p>')+methods();return;
   }
   body.innerHTML=block('失效清单',listBar());
   return choose(Object.keys(pick).length?pick:selection?{index:selection.index,frame:selection.d.n}:{});
  }
  if(target==='trace'||target==='report'){
   const token=job;
   await trace(pick.gate);if(token!==job)return;
   if(target==='trace'){
    body.innerHTML=traceView(s,selection?.d)+methods();lang();return;
   }
  }
  if(target==='report'){await report();lang();return}
  body.innerHTML=target==='summary'?headline(s)+summaryView(s,meta)+methods():target==='track'?association(s)+methods():tails(s,false,rare);lang();
 }
 async function report(){
  const id=++job;
  const chosen=selection;
  $('jbody').innerHTML='<p class="sempty">正在准备图表、逐帧证据与复现条件…</p>';
  let row=chosen;
  if(!row&&s.counts[s.key])row=await call({kind:'case',revision:s.revision,index:0});
  if(id!==job)return;
  if(row)drawn=await points({ds:'nuscenes',m:archive},row.d.f,false);
  if(id!==job)return;
  const chapters=[['重点与全量评测',headline(s)+summaryView(s,meta,true)],['冻结检测对照',association(s,true)],['失效归因',traceView(s,row?.d,true)],['长尾条件',tails(s,true)+tails(s,true,true)],
   ['当前证据',row?block(topics[s.key],visual(row.d,true)):hint('未命中当前清单，未生成案例图。')],
   ['复现条件',methods()+hint('nuScenes · '+fmt(s.nframes)+' 帧 · 当前清单 '+esc(topics[s.key])+' · '+(s.focus?'多帧':'单帧'))+hint('筛选条件 '+esc(JSON.stringify(s.q)))+
    hint('单帧权重 '+esc(meta.reports[0].checkpoint_sha256)+'　多帧权重 '+esc(meta.reports[1].sha256))]];
  $('jbody').innerHTML='<div class="srow jrtools">'+btn('下载 HTML','id="jhtml"')+btn('打印 / PDF','id="jpdf"')+btn('CSV','data-jexport="csv"')+btn('JSON','data-jexport="json"')+'</div>'+
   '<article id="jpaper"><div class="sbrand">'+document.querySelector('.dlogo').innerHTML+'</div><h1>nuScenes · 联合诊断报告</h1><nav id="jtoc">'+
    chapters.map(([t],i)=>'<a href="#jchap'+i+'">0'+(i+1)+'　'+t+'</a>').join('')+'</nav>'+
    chapters.map(([,html],i)=>'<section class="schapter" id="jchap'+i+'">'+html+'<footer><a href="#jtoc">返回目录 ↑</a></footer></section>').join('')+'</article>';
  const paper=$('jpaper');
  paper.onclick=e=>{const a=e.target.closest('a');if(a){e.preventDefault();paper.querySelector(a.getAttribute('href'))?.scrollIntoView()}};
  for(const b of paper.querySelectorAll('button')){const tag=document.createElement('span');tag.append(...b.childNodes);b.replaceWith(tag)}
  for(const can of paper.querySelectorAll('canvas')){
   jpaint(can,row.d,row.cloud,drawn,+can.dataset.variant,'diff',false);
   const img=new Image();img.src=can.toDataURL('image/png');img.alt='目标点云 '+row.d.n;can.replaceWith(img);
  }
  $('jpdf').onclick=()=>window.print();
  $('jhtml').onclick=()=>{
   const css=Array.from(document.styleSheets).filter(x=>x.href?.startsWith(location.origin+'/')).map(x=>Array.from(x.cssRules,r=>r.cssText).join('\n')).join('\n');
   const html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>DriveAgent-3D · 联合诊断</title><style>'+css+'</style><div id="da-study-23"><div id="dvscan">'+paper.outerHTML+'</div></div></html>';
   download('DriveAgent-joint.html',new Blob([html],{type:'text/html;charset=utf-8'}));
  };
 }
function line(t,self=false){
  const tag=document.createElement('div');tag.textContent=t;if(self)tag.className='jme';
  $('jlog').append(tag);$('jlog').scrollTop=$('jlog').scrollHeight;return tag;
 }
 const snap=()=>({q:{...s.q,scenes:s.q.scenes?.slice(0,10),selectedScenes:s.q.scenes?.length},tab,focus:s.focus?'多帧':'单帧',categoryNames:meta.classes,current:selection?{scene:selection.d.scene,n:selection.d.n,uid:selection.d.uid,category:selection.d.category}:null});
 async function ask(question){
  if(!question.trim()||asking||!s||rerunning)return;
  asking=true;stop();const session=++turn;
  const prev=job,initialFrame=selection?.d;
  $('jsend').disabled=true;$('jprompt').value='';line(question,true);
  const reply=line('① 解析问题与当前帧…');
  try{
   const payload={workspace:'joint',question,history:JSON.stringify(history.slice(-2))};
   const {plan:rawPlan}=await post({...payload,phase:'plan',context:JSON.stringify(snap())});
   const p=framePlan(rawPlan,initialFrame);
   if(session!==turn||prev!==job)throw Error('复核范围已切换，请在新范围提问。');
   if(p.action==='out_of_scope')throw Error('当前模型仅提供 nuScenes 的检测、跟踪与分割联合诊断。');
   reply.textContent='② 核对配对记录、类别与实例数据…';
   if(p.action==='frame'){
    if(!selection)throw Error('请先打开一例。');
    const frame=p.frame??selection.d.n+(p.relative??0);
    if(frame!==selection.d.n)await choose({index:selection.index,frame});
   }else if(p.action!=='report'){
    const q=p.reset?{v:1}:structuredClone(s.q);
    const allowed=[...Object.keys(fields),'scene','v','neighbor','history','topic','order'];
    if(p.scene)delete q.scenes;
    if(p.category){
     const c=meta.classes.indexOf(p.category);if(c<0&&p.category!=='all')throw Error('没有这个检测类别。');q.c=c;
    }
    for(const k of allowed)if(p[k]!=null)q[k]=p[k];
    if(p.uid&&!p.topic)q.topic='all';
    if(p.scene||p.category)delete q.tail;
    if(p.category&&q.c!==3&&!p.topic&&!p.uid&&['fixed','added','persistent','pair'].includes(q.topic||'added'))q.topic='failure';
    const target=p.action==='case'?'review':p.action;
    const pick=p.action==='trace'?{gate:p.gate}:{index:(p.rank||1)-1,uid:p.uid,frame:p.frame};
    if(JSON.stringify(q)!==JSON.stringify(s.q))await run(q,target,pick);
    else await show(target,pick);
   }
   if(session!==turn)return;
   if(p.action==='report')await trace();
   const key=job,d=selection?.d;
   const evidence={scope:snap(),frameCount:s.nframes,scenes:s.scenes,metrics:s.overall,counts:s.counts,
    frozen:s.pair,buckets:s.buckets,tail:s.tails.slice(0,4),history:s.history,methods:auditText,
    fullValidationOnly:meta.reports,selected:d?{...d,series:d.series.filter(o=>Math.abs(o.n-d.n)<=3),columns:'模型0单帧，1多帧。ids顺序单帧旧版/高分V2/双阈值V2，多帧在线/确认。series r0/r1为单帧和多帧召回百分数，scores、tp分别为两版得分与命中数，neighbor为同类距离米，old/high/a/b分别旧版/高分/双阈值/多帧在线。association为汽车配对旧版/高分/双阈值是否换号。'}:null};
   if(p.action==='trace'||p.action==='report'){
    evidence.diagnostic={...s.trace,counter:s.trace.counter?{...s.trace.counter,examples:s.trace.counter.examples.slice(0,2),lossExamples:s.trace.counter.lossExamples.slice(0,2)}:null};
    evidence.rule='threshold 固定配对分数试验不含低分误报。counter 是独立相邻帧贪心关联，runs 顺序为预测、仅校正中心、完整真值，分母 common。examples 为恢复，lossExamples 为损失。distance 表示三组同车帧间位移米。values 中 1 正确，0 未连，-1 错连。不是原跟踪器指标。';
   }
   if(p.action==='frame'){
    evidence.resolvedFrame=resolvedFrame(initialFrame,d,p);
    // Use the pre-seek snapshot, not the row used to rank the case or a previous chat turn.
    addFramePair(evidence,initialFrame,d);
    // Current-frame requests need local evidence, not unrelated tables or training hashes.
    for(const name of ['buckets','tail','fullValidationOnly','history'])delete evidence[name];
   }
   reply.textContent='③ 正在根据工具返回的实测结果撰写回答…';
   const {text}=await post({...payload,phase:'answer',context:JSON.stringify(snap()),evidence:JSON.stringify(evidence)});
   if(session!==turn)return;
   reply.textContent=(key===job?'':'界面已切换，下文对应提问时的范围。\n')+attachEvidence(reply,evidence,text.replaceAll('**',''));
   if(evidence.origin){
    const row=document.createElement('div');
    row.className='dframefacts';row.textContent=pairLine(evidence.origin);
    reply.before(row);
   }
   const details=document.createElement('details');details.innerHTML='<summary>核对条件与返回证据</summary><pre></pre>';
   details.lastChild.textContent=JSON.stringify({plan:p,...(rawPlan===p?{}:{rawPlan}),evidence},null,2);$('jlog').append(details);
   if(key===job){
    history.push([question.slice(0,120),p,reply.textContent.slice(0,220)]);history=history.slice(-2);
    if(p.action==='report')await show('report');
   }
  }catch(e){
   reply.textContent=({monthly_cap:'公共额度本月已到上限，可继续使用上方工具。',too_fast:'请求过于频繁，请稍后再试。',upstream_timeout:'云端回复超时，当前分析仍可使用。'}[e.message]||e.message);
  }finally{if(session===turn){$('jsend').disabled=false;asking=false}}
 }
 async function action(event){
  const el=event.target.closest('button');if(!el||!s)return;
  const k=el.id,d=el.dataset;
  if(d.jask)return ask(el.textContent);
  if(k==='jexpand'){$('jadvanced').hidden=!$('jadvanced').hidden;return}
  if(k==='jall'||k==='jnone'){root.querySelectorAll('#jadvanced [type=checkbox]').forEach(c=>c.checked=k==='jall');return}
  if(k==='japply'){
   const q={...s.q};delete q.scene;delete q.tail;
   const list=[...root.querySelectorAll('#jadvanced :checked')].map(v=>v.value);
   if(!list.length)throw Error('请选择至少一个场景。');
   q.scenes=list.length<meta.scenes.length?list:null;
   for(const k of Object.keys(fields)){
    const el=$('jf'+k);
    if(!el.checkValidity())throw Error('请核对筛选值。');
    q[k]=el.value===''?null:el.valueAsNumber;
   }
   return run(q,tab);
  }
  if(k==='jclear')return run({v:1});
  if(d.jgate)return show('trace',{gate:+d.jgate});
  if(d.jprobe!=null){
   const item=s.trace.counter[d.jset][+d.jprobe];
   return run({...s.q,topic:'all'},'review',{uid:item.uid,frame:item.n});
  }
  if(d.jtab)return show(d.jtab);
  if(d.jexport){
   const file=await call({kind:'export',format:d.jexport,revision:s.revision});
   return download('nuScenes-'+s.key+'.'+d.jexport,file);
  }
  if(d.jdemo!=null){
   const i=+d.jdemo;
   if(i===2)return run({v:1,topic:'lost'},'review');
   if(i===3)return run({c:3,far:10,neighbor:'near',v:1,topic:'added'},'track');
   const [,scene,uid,frame]=cases[i];return run({scene,c:3,v:1,topic:i?'fixed':'added'},'review',{uid,frame});
  }
  if(d.jtopic)return run({...s.q,topic:d.jtopic},'review');
  if(d.jtail)return run({...s.q,tail:d.jtail,topic:'failure'},'review');
  if(k==='jrare'){rare=!rare;return show('tail')}
  if(d.jpick!=null)return choose({index:+d.jpick});
  if(d.jframe)return choose({index:selection.index,frame:+d.jframe});
  if(d.jstep)return step(+d.jstep);
  if(k==='jplay'){
   if(playing)return stop();
   playing=true;
   const v=selection.d;
   if(!v.series.some(r=>r.n===v.n+1))return choose({index:selection.index,frame:v.series[0].n},true);
   return step(1,true);
  }
  if(k==='jwide'){wide=!wide;el.textContent=wide?'聚焦目标':'整帧 BEV';draw()}
  if(k==='jlocate'){
   const uid=$('juid').value.trim(),frame=$('jnum').value;
   if(!uid&&!selection)throw Error('请输入实例编号。');
   return choose({index:selection?.index,uid,frame:frame?+frame:undefined});
  }
 }
 root.addEventListener('click',e=>action(e).catch(fail));
 root.addEventListener('change',e=>{
  if(!s)return;
  const el=e.target,k=el.id.slice(1);
  if(el.id==='jpaint'){stop();mode=el.value;renderSelected(selection);return}
  if(!['v','c','topic','order','neighbor','scene','history'].includes(k))return;
  const q={...s.q,[k]:k==='v'||k==='c'?+el.value:el.value};
  if(k==='scene')delete q.scenes;
  if(!['topic','order'].includes(k))delete q.tail;
  if(k==='c'&&q.c!==3&&['fixed','added','persistent','pair'].includes(s.key))q.topic='failure';
  run(q,tab).catch(fail);
 });
 async function open(){
  pause();
  const id=++job;
  root.innerHTML='<div class="sblock"><h2>联合诊断 · nuScenes</h2><p id="jstatus">正在载入两套预测、轨迹与真值，首次约 15 MB。全量聚合在浏览器工作线程执行。</p><a href="#scan/nuscenes">返回全量分析</a></div>';
  try{
   worker=new Worker(new URL('./joint-worker.js?v=122454',import.meta.url),{type:'module'});
   worker.onmessage=({data:{id,result,error}})=>{
    const m=work.get(id);if(!m)return;work.delete(id);if(error)m.reject(Error(error));else m.resolve(result);
   };
   worker.onerror=()=>{for(const v of work.values())v.reject(Error('联合分析进程异常，请刷新重试。'));work.clear()};
   const [info,m]=await Promise.all([call({kind:'init'}),cached('./archive/nuscenes/index.json')]);
   if(id!==job)return;
   meta=info;archive=m;header();await run({v:1});
  }catch(e){if(!root.hidden)fail(e)}
 }
 return {pause,open};
}
