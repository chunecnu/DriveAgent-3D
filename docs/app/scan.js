import {minePage,preview,exported} from './mine-view.js?v=122454';
import {cached,names,short,pc,fmt,bands,bandName,tagName} from './archive.js?v=122306';
import {compare,canonical,equivalents} from './scan-compare.js?v=122306';
import {overview,slices,temporal,sampling,compareCharts,scopeText,btn,hint,lists,recommendation,block} from './scan-charts.js?v=122451';
import {options,queueView,view,paintProof,download,listQuery} from './scan-view.js?v=122451';
import {openPack} from './scan-pack.js?v=122306';
import {esc} from './report.js?v=122407';
import {camera} from './cloud.js?v=122407';
import {connect} from './scan-agent.js?v=122456';
import {makeReport} from './scan-report.js?v=122454';

import {routePage,boundaryPage,cellDetail} from './road-view.js?v=122451';
import {responsePage} from './response-view.js';
import {settings} from './road-core.js?v=122407';
const $=id=>document.getElementById(id);
const pages={overview:'自动诊断',slices:'错误分布',sampling:'采样分析',temporal:'时序与动态',road:'驾驶路径',response:'驾驶影响',boundary:'能力边界',mine:'无标注挖掘',replay:'点云回放',queue:'案例复核',report:'诊断报告'};
const numbers={near:'水平距离 ≥ m',far:'水平距离 < m',minSpeed:'目标速度 ≥ m/s',maxSpeed:'目标速度 < m/s',points:'实例点数 ≥',maxPoints:'实例点数 ≤',minFrames:'最短片段帧数'};
export function workbench(root,lang){
 const dict={},models={},privateData={};
 let ds='nuscenes',cat='pedestrian',multi=false,minimum=30,worker,rpc=0,seq=0,drawSeq=0,rev=0,loaded=false;
 let tab='overview',config={},current,result,query=listQuery('events'),index=0,frameData,paint,packID=0,mode='diff',cam=camera();
 let player,diag,openPlayer=false,previewJob;
 let locks=false,waiting=new Map();
 const available=()=>Object.keys(dict);
 const manifest=key=>privateData[key]?.m||dict[key];
 const status=(label,n=0)=>{
  $('sstatus').textContent=label||'';$('sstatus').hidden=!label;
  $('sprogress').hidden=!n;$('sprogress').value=n;
 };
 const fail=e=>{status(e.message||'分析失败，请刷新重试。');return null};
 const resetView=()=>{
  player?.destroy();player=null;drawSeq++;frameData=null;paint?.observer?.disconnect();paint=null;
 };
 const stop=()=>{
  resetView();seq++;worker?.terminate();worker=null;
  for(const {reject} of waiting.values())reject(Error('已取消上一次分析。'));
  waiting.clear();
 };
 const call=(p,progress=status)=>{
  if(!worker){
   worker=new Worker(new URL('./scan-worker.js?v=122453',import.meta.url),{type:'module'});
   worker.onmessage=({data:{id,label,value,data,error}})=>{
    const job=waiting.get(id);if(!job)return;
    if(label)return job.progress(label,value);
    waiting.delete(id);
    if(error)job.reject(Error(error));else job.resolve(data);
   };
   worker.onerror=()=>{stop();status('分析进程异常，请重新运行。');busy(false)};
  }
  const id=++rpc;
  return new Promise((resolve,reject)=>{waiting.set(id,{resolve,reject,progress});worker.postMessage({id,p})});
 };
 const busy=value=>{
  locks=value;$('sreport').disabled=value;$('sclose').disabled=value;$('slocal').disabled=value;
  $('scontrols').disabled=value;
  $('sbody').inert=value;
  $('scancel').hidden=!value;
  $('sagent').inert=value;
 };
 root.innerHTML=`<div id="sjroot" hidden></div><div id="snormal"><div class="srow shead"><div><h1>全量分析</h1><p id="sscope"></p></div>
 <div class="srow spush"><a class="slink" href="#scan/waymo-play">Waymo 本机回放 ↗</a><a class="slink" href="#scan/joint">检测 · 分割 · 跟踪联合诊断 ↗</a><button id="sclose" hidden>关闭本机归档</button><label class="sfile">打开本机归档<input type="file" id="slocal" hidden accept=".dascan"></label>
 <button data-doc="1" class="daction dprimary" id="sreport">生成报告</button></div></div>
 <fieldset id="scontrols" class="srow"></fieldset>
 <div class="srow sprogress"><span hidden role="status" id="sstatus"></span><progress id="sprogress" hidden max="100"></progress><button hidden id="scancel">取消</button></div>
 <div id="sgrid"><div id="sbody"><div id="snav" class="srow"></div><div id="sout"></div></div>
 <aside class="sblock" id="sagent"><div class="srow"><h2>诊断 Agent</h2><small class="spush" id="smodelgpt">GPT-6.3 Astra</small></div><div id="schatlog" aria-live="polite"></div>
 <div id="ssuggest"></div><form id="sask"><textarea maxlength="900" aria-label="询问全量归档" id="squestion" placeholder="输入分析需求，或追问刚才的发现…"></textarea>
 <div class="srow"><small id="sbound"></small><button class="daction dprimary spush" id="ssend">发送</button></div></form></aside></div>
 <dialog id="sfilters"></dialog></div>`;
 const context=()=>({ds,multi,cat,available:available(),models,manifest,config,tab,query,index,frameData,current,result,rev,minimum,local:!!privateData[ds]});
 const agent=connect(context,{mine,anchor:anchorCase,reverse:reverseCells,pause:()=>player?.pause(),apply:applyPlan,queue:showQueue,show,seek,call,fail});
 const modelOptions=d=>options(Object.fromEntries(manifest(d).models.map((v,i)=>[i,short(v)])),models[d]);
 function toolbar(){
  $('scontrols').hidden=false;$('sreport').disabled=false;$('sagent').hidden=false;
  const m=manifest(ds),r=config.range||{},cls=config.categories||[];
  const single='<select id="sds" aria-label="评测数据集">'+options({...names},ds)+'</select>'+
   '<select id="smodel" aria-label="评测模型">'+modelOptions(ds)+'</select>'+
   '<select id="sclass" aria-label="分析类别">'+options({'-1':'全部类别',...(cls.length>1?{'-2':'已选 '+cls.length+' 类'}:{}),...Object.fromEntries(m.names.map((n,i)=>[i,n]))},cls.length>1?-2:cls[0]??-1)+'</select>'+
   btn('场景与帧段'+(r.scenes?.length?' · '+r.scenes.length:''),'id="sscenes"')+
   btn('分析条件'+(Object.keys(config.filters||{}).length?' · '+Object.keys(config.filters).length:''),'id="sfilter"')+
   btn('清空筛选','id="sreset"');
  const comparison='<select id="scommon" aria-label="跨库对照类别">'+options(equivalents,cat)+'</select>'+
   available().map(d=>'<label>'+names[d]+' <select aria-label="'+names[d]+' 对照模型" data-model="'+d+'">'+modelOptions(d)+'</select></label>').join('')+
   '<label>匹配下限 <select id="sminimum">'+options({1:'1 次',10:'10 次',30:'30 次',50:'50 次',100:'100 次'},minimum)+'</select></label>';
  $('scontrols').innerHTML='<div class="srow ssegment">'+btn('单库分析','id="ssingle" aria-pressed="'+!multi+'"')+btn('跨库对照','id="smulti" aria-pressed="'+multi+'"')+'</div>'+
   (multi?comparison:single)+btn('开始筛查','id="sgo" class="daction dprimary spush"');
  $('sclose').hidden=!Object.keys(privateData).length;
  $('sscope').textContent=multi?'按各库独立计算，匹配距离与点数分层。'+(dict.waymo?'已含本机 Waymo。':'打开 Waymo .dascan 可加入三库对照。'):
    names[ds]+'　·　'+fmt(m.count)+' 帧可用　·　'+m.scenes.length+' 个场景'+(privateData[ds]?'　·　本机归档，刷新后关闭':'　·　公开验证归档');
  lang();
 }
 function filters(){
  const m=manifest(ds),r=config.range||{},q=config.filters||{},cs=config.categories||[];
  const check=(group,v,name,checked)=>'<label><input type="checkbox" name="'+group+'" value="'+esc(v)+'" '+(checked?'checked':'')+'>'+esc(name)+'</label>';
  const items=(id,values)=>'<select id="'+id+'">'+options(values,q[id.slice(2)]??'')+'</select>';
  const field=(id,label,val)=>'<label>'+label+'<input id="sq'+id+'" type="number" min="'+(['points','maxPoints','minFrames'].includes(id)?1:0)+'" step="'+(['near','far','minSpeed','maxSpeed'].includes(id)?'any':1)+'" value="'+esc(val??'')+'"></label>';
  const form=$('sfilters');
  form.innerHTML=`<form><div class="srow"><h2>场景、帧段与实例条件</h2><button type="button" class="spush" id="sfexit">关闭</button></div>
   <h3>类别 · 不勾选时包含全部类别</h3><div class="schecks">${m.names.map((v,i)=>check('cls',i,v,cs.includes(i))).join('')}</div>
   <div class="srow"><h3>场景</h3><button type="button" id="sall">全选</button><button type="button" id="snone">清空</button>
   <input id="sfind" type="search" placeholder="查找场景"></div>
   <div class="schecks sscenegrid">${m.scenes.map(v=>check('scene',v,v,!r.scenes?.length||r.scenes.includes(v))).join('')}</div>
   <div class="sfields">${field('lo','起始帧（含）',r.lo)+field('hi','结束帧（含）',r.hi)}
   <label>行为候选${items('sqbehavior',{'':'全部',...tagName})}</label>
   <label>方位${items('sqdirection',{'':'全部',front:'前方',left:'左侧',right:'右侧',rear:'后方',sides:'两侧'})}</label>
   <label>速度档${items('sqspeed',{'':'全部',moving:'运动',...Object.fromEntries(bands.map((v,i)=>[v,bandName[i]]))})}</label>
   ${Object.entries(numbers).map(([k,t])=>field(k,t,q[k])).join('')}</div>
   <p class="snote">各场景分别取原始帧号。距离和速度左闭右开，点数含两端。最短帧数仅限制片段。未知速度不计为运动。</p>
   <div class="srow"><span id="sferror"></span><button class="daction dprimary spush">应用并分析</button></div></form>`;
  const checks=[...form.querySelectorAll('[name=scene]')];
  $('sfexit').onclick=()=>form.close();
  $('sall').onclick=()=>checks.forEach(v=>v.checked=true);
  $('snone').onclick=()=>checks.forEach(v=>v.checked=false);
  $('sfind').oninput=e=>checks.forEach(v=>v.parentElement.hidden=!v.value.includes(e.target.value));
  form.querySelector('form').onsubmit=e=>{
   e.preventDefault();
   const scenes=checks.filter(v=>v.checked).map(v=>v.value);
   const categories=Array.from(form.querySelectorAll('[name=cls]:checked'),v=>+v.value);
   const range={scenes:scenes.length===m.scenes.length?[]:scenes},filters={};
   for(const k of ['lo','hi',...Object.keys(numbers),'speed','direction','behavior']){
    const val=$('sq'+k).value;
    if(val!=='')(k==='lo'||k==='hi'?range:filters)[k]=['speed','direction','behavior'].includes(k)?val:Number(val);
   }
   if(!scenes.length||(range.lo??0)>(range.hi??Infinity)){$('sferror').textContent='请勾选场景，并核对帧段。';return}
   form.close();config={road:config.road,range,filters,categories};start(['sampling','temporal','slices','road','response','boundary','mine','replay'].includes(tab)?tab:'overview').catch(fail);
  };
  form.showModal();
 }
 async function calculate(d,input,onProgress){
  const local=privateData[d];
  return call({kind:'run',file:local?.file,source:local?.id??0,ds:d,mi:models[d],input},onProgress);
 }
 async function start(target='overview'){
  const t=++seq;rev++;resetView();toolbar();busy(true);tab=target;
  current=null;result=null;
  $('sgrid').classList.remove('reporting');
  $('snav').replaceChildren();$('sout').replaceChildren();
  status('正在读取归档…',3);
  try{
   if(multi){
    const rows=[],keys=available();
    for(const [i,d] of keys.entries()){
     if(t!==seq)return;
     rows.push(await calculate(d,{road:config.road},(label,v)=>status(names[d]+'　'+label,(i*100+v)/keys.length)));
    }
    if(t!==seq)return;
    result={...compare(rows,cat,minimum),rows};
   }else{
    const s=await calculate(ds,config);if(t!==seq)return;
    current=s;
   }
   status();query=listQuery(current?recommendation(current):'events');index=0;
   await show(target);
  }finally{if(t===seq){busy(false);agent.refresh()}}
 }
 function nav(){
  const tabs=multi?{overview:'跨库对照',report:'诊断报告'}:pages;
  $('snav').innerHTML=Object.entries(tabs).map(([k,v])=>btn(v,'data-sview="'+k+'" aria-pressed="'+(k===tab)+'"')).join('')+
   (multi?'':'<span class="spush">'+scopeText(current)+'</span>');
  $('sgrid').classList.toggle('reporting',tab==='report');
 }
 // Exports can be requested while a new frame is still being decoded.
 async function previewForReport(){
  if(tab!=='mine'||!current?.mine?.geometry||!current.mine.windows.length)return true;
  const token=rev,canvas=$('mcanvas');
  if(!canvas?.dataset.ready){
   if($('mquality'))$('mquality').textContent='正在等待当前帧点云，加载后将继续生成报告…';
   await previewJob;
   if(token!==rev||!canvas?.isConnected||locks)return false;
  }
  if(!canvas.dataset.ready)throw Error('当前点云未加载，请重新选择片段后再导出图文报告。清单与数据仍可导出。');
  return true;
 }
 async function show(which){
  if(which==='report'&&tab==='mine'&&!await previewForReport())return;
  if(!current&&!result)return;
  const active=frameData;resetView();rev++;tab=which;nav();
  const body=$('sout');
  if(tab==='report'){
   body.innerHTML='<p class="sempty">正在生成图表与案例证据…</p>';
   const token=rev;await makeReport(body,current,result,call,privateData[ds],()=>token===rev,active);
  }else if(multi){
   body.innerHTML=compareCharts(result);
   }else if(tab==='replay'){
   const token=rev;
   body.innerHTML='<p class="sempty">准备回放…</p>';
   const [{replay},frames]=await Promise.all([import('./scan-player.js?v=122407'),call({kind:'timeline'})]);
   if(token!==rev)return;
   player=replay(body,current,frames,manifest(ds),models[ds],privateData[ds],call,ev=>{frameData=ev;rev++;agent.refresh()});
   await player.ready;
  }else if(tab==='mine'){
   body.innerHTML=minePage(current);
   previewJob=current.mine?.windows.length?preview(current.mine,call,manifest(ds)).catch(fail):null;
  }else if(tab==='queue')return showQueue(query,index);
  else body.innerHTML=({overview,slices,temporal,sampling,road:routePage,response:responsePage,boundary:boundaryPage})[tab](current);
  lang();agent.refresh();
 }
 async function showQueue(q,i=0){
  if(!current)return;
  const token=++rev;resetView();tab='queue';nav();query=q;
  const offset=Math.floor(i/10)*10;
  const page=await call({kind:'page',...query,offset,count:10});
  if(token!==rev)return;
  if(i>=page.total&&i>0){await showQueue(q,0);throw Error('所选序号超出清单范围，共 '+fmt(page.total)+' 条。')}
  index=i;
  $('sout').innerHTML='<section class="sblock">'+queueView(current,query,page,offset,index)+'</section>';
  cam=camera();mode='diff';
  if(page.total)await seek();
  lang();agent.refresh();
 }
 async function seek(frame){
  if(player)return player.seek(frame);
  const draw=++drawSeq;rev++;
  const ev=await call({kind:'frame',...query,index,frame});
  if(draw!==drawSeq||!$('sdetail'))return;
  if(ev.road&&!frameData)Object.assign(cam,{top:true,yaw:0});
  frameData=ev;paint?.observer?.disconnect();paint=null;
  $('sdetail').innerHTML=view(ev,mode,!!privateData[ds]);agent.refresh();lang();
  if($('salign')){
   $('salign').setAttribute('aria-pressed',String(cam.align!==false));
   $('salign').onclick=()=>{cam.align=cam.align===false;$('salign').setAttribute('aria-pressed',String(cam.align));paint?.draw()};
  }
  $('sfocus').onclick=()=>{cam.focus=!cam.focus;cam.px=cam.py=0;cam.zoom=1;paint?.draw()};
  $('sbev').onclick=()=>{cam.top=!cam.top;cam.yaw=cam.top?0:.23;paint?.draw()};
  paintProof($('spoints'),ev,privateData[ds],cam,mode,true).then(v=>{
   if(draw!==drawSeq){v.observer.disconnect();return}
   paint=v;$('squality').textContent=v.quality+(mode==='diff'?'　橙 · 漏分　绿 · 命中':'');
  }).catch(e=>{if(draw===drawSeq)$('squality').textContent=e.message});
  return ev;
 }
 async function archiveImport(file){
  const pack=await openPack(file),key=pack.m.dataset;
  stop();privateData[key]={...pack,file,id:++packID};
  if(key==='waymo')dict.waymo=pack.m;
  ds=key;models[key]=pack.m.default;config={};agent.clear();if(openPlayer)multi=false;loaded=true;
  const auto=openPlayer&&pack.geometry;openPlayer=false;await start(auto?'replay':'overview');
 }
 function needPrivate(){
  $('sds').value=ds;status('Waymo 完整数据保留在本机。请在文件选择器打开 .dascan。');
  $('slocal').click();
 }
 async function drill(d,g,forced){
  const j=multi?available()[d]:ds,c=forced??manifest(j).names.indexOf(multi?canonical(j,cat):current.sampling.category);
  const prior=multi?{}:config;
  const i=g<0?-1-g:Math.floor(g/6),z=g%6;
  const cuts=[0,10,20,30,40,50,70],bins=[0,5,10,20,50,100],filters={};
  if(g!==99){
   filters.near=cuts[i];if(i<6)filters.far=cuts[i+1];
   if(g>=0){filters.points=bins[z]+1;if(z<5)filters.maxPoints=bins[z+1]}
  }
  const old=prior.filters||{};
  for(const k of ['near','points'])if(old[k]!=null)filters[k]=Math.max(filters[k]??0,old[k]);
  for(const k of ['far','maxPoints'])if(old[k]!=null)filters[k]=Math.min(filters[k]??Infinity,old[k]);
  multi=false;ds=j;config={road:prior.road,range:prior.range||{},categories:[c],filters:{...old,...filters}};await start();
  if(current&&g!==99){
   await showQueue(listQuery(current.counts.complete?'complete':'any'));
   status('当前格 '+fmt(current.cohort.observations)+' 次观测，'+fmt(current.cohort.allMissed)+' 次全漏。'+(!current.counts.complete?'没有符合片段长度的全漏，已切到任一漏分清单。':'连续全漏观测按实例合并为片段，遵循所选最短帧数。'));
  }
  root.scrollIntoView();
 }
 async function applyPlan(next){
  if(next.key&&!dict[next.key])throw Error('请先通过「打开本机归档」载入 Waymo .dascan。');
  if(next.key)ds=next.key;
  if(next.mi!=null)models[ds]=next.mi;
  multi=next.multi;cat=next.cat||cat;config=next.config||{};
  await start();
 }
 async function anchorCase(p){
  const sample=await call({kind:'anchor',...p});
  current.counts.anchor=1;current.examples.anchor=[sample];
  await showQueue(listQuery('anchor'));if(p.frame!=null)await seek(p.frame);
 }
 async function reverseCells(){
  if(current.reverse)return;
  const t=seq;busy(true);status('核对全帧环境误报点和路径…',1);
  try{
   const r=await call({kind:'reverse'});
   if(t!==seq)return;
   current.reverse=r.reverse;current.counts.ghost=r.reverse.groups;current.examples.ghost=r.examples;
   status();
  }finally{if(t===seq)busy(false)}
 }
 async function mine(p={}){
  const t=seq;busy(true);status('核对候选范围…',2);
  try{
   let r=current.mine;
   const params={mode:p.mode??r?.mode??'mix',budget:p.budget??r?.budget??100,cap:p.cap??r?.cap??0};
   const rerun=!r||p.resetMine||p.direct||p.file||p.cache||p.modelIndex!=null&&r.mi!==p.modelIndex||Object.entries(params).some(([k,v])=>v!==r[k]);
   if(rerun){
    const result=await call({kind:'mine',...params,modelIndex:p.modelIndex,file:p.file,cache:p.cache,direct:p.direct,reuse:r?.external&&!p.archived});
    if(t!==seq)return;
    current.mine=r={...result,index:0,marks:{},n:result.windows[0]?.frame};
   }
   if(p.rank!=null){
    if(!r.windows[p.rank-1])throw Error('序号超出当前候选清单。');
    r={...r,index:p.rank-1,n:r.windows[p.rank-1].frame};
   }
   if(p.frame!=null||p.relative!=null){
    const n=p.frame??r.n+p.relative,w=r.windows[r.index];
    if(!w||!Number.isInteger(n)||n<w.first||n>w.last)throw Error('当前候选片段没有这一帧。');
    r={...r,n};
   }
   if(p.validate&&!r.test){
    status('候选顺序已锁定，按相同预算验收…',85);
    r.test=await call({kind:'validate'});if(t!==seq)return;
   }
   const view=r.windows.length?await call({kind:'mineFrame',index:r.index,n:r.n}):null;
   if(t!==seq)return;
   r.view=view;current.mine=r;
   status();await show('mine');
  }catch(e){if(t===seq&&current.mine)await show('mine');throw e}
  finally{if(t===seq)busy(false)}
 }
 function mparams(){
  const budget=$('mbudget').valueAsNumber,cap=$('mcap').valueAsNumber;
  if(!Number.isInteger(budget)||!Number.isInteger(cap))throw Error('请输入整数预算和单场上限。');
  return {budget,cap,mode:$('mmode').value,modelIndex:$('mslot')?+$('mslot').value:undefined};
 }
 async function handle(e){
  const b=e.target.closest('button');if(!b||locks||b.closest('#sagent,#sfilters,#sjroot'))return;
  const d=b.dataset,k=b.id;
  if(tab==='mine'&&current){
   const r=current.mine;
   if(k==='mmine'||k==='mdirect')return mine({...mparams(),direct:k==='mdirect',resetMine:true});
   if(k==='mreturn'){current.mine=null;return show('mine')}
   if(k==='mvalidate')return mine({validate:true});
   if(r?.external&&(d.doc||d.sview==='report')){
    if(!r.windows.length)throw Error('没有可导出的候选。');
    if(!await previewForReport())return;
    return exported(r,'html',current);
   }
   if(d.mout==='html'&&!await previewForReport())return;
   if(d.mout)return exported(r,d.mout,current);
   if(d.mpick!=null)return mine({rank:+d.mpick+1});
   if(d.mstep||d.mpeak||d.mmark){
    if(!d.mmark)return mine({frame:d.mpeak?r.windows[r.index].frame:r.n+Number(d.mstep)});
    r.marks[r.index]=d.mmark;
    return show('mine');
   }
  }
  if(d.doc||d.sview){
   await show(d.doc?'report':d.sview);return;
  }
  if(k==='rapply'||k==='rapply2'){
   const o={...current.road.opts};
   for(const name of (k==='rapply2'?['cut','span']:['seconds','width','target'])){
    const el=$('r'+name);if(el)o[name]=Number(el.value);
   }
   config.road=settings(o);return start(tab);
  }
  if(k==='ropen')return anchorCase({scene:$('rascene').value.trim(),uid:$('rauid').value.trim(),anchor:$('rastart').valueAsNumber});
  if(d.anchor){
   const [scene,uid,first,frame]=d.anchor.split('/');
   config={road:current.road.opts,range:{scenes:[scene]}};
   await start('road');return anchorCase({scene,uid,anchor:+first,frame:+frame});
  }
  if(k==='rreverse'){await reverseCells();return show('road')}
  if(d.brange!=null){$('rcell').innerHTML=cellDetail(current,+d.brange);return}
  if(d.bcase!=null)return drill(null,+d.bcase,current.boundary.c);
  if(d.cell!=null)return drill(null,+d.cell);
  if(d.drill!=null)return drill(+d.drill,+d.bin);
  if(d.queue||d.rule){
   await showQueue(d.rule?listQuery(+d.rule===17?'any':'raw',+d.rule):listQuery(d.queue),+d.index||0);
   $('snav').scrollIntoView();return;
  }
  if(k==='sfindid'){const uid=$('suid').value.trim();if(!uid)throw Error('请输入实例编号。');return showQueue(query,await call({kind:'locate',...query,uid}))}
  if(d.pick!=null)return showQueue(query,+d.pick);
  if(d.seek!=null||k==='sprev'||k==='snext')return seek(d.seek!=null?+d.seek:frameData.current.frame+(k==='sprev'?-1:1));
  if(d.save){
   if(d.save==='compare')return download('DriveAgent-comparison.json',new Blob([JSON.stringify(result)],{type:'application/json'}));
   const x=await call({kind:'export',...query,format:d.save});
   return download('DriveAgent-'+ds+'-'+query.list+'.'+d.save,x);
  }
  if(d.class!=null){config.categories=[+d.class];await start('slices');root.scrollIntoView();return}
  if(d.behavior){config.filters={...config.filters,behavior:d.behavior};await start();await showQueue(listQuery('motion'));root.scrollIntoView();return}
  if(k==='sscenes'||k==='sfilter')return filters();
  if(k==='ssingle'||k==='smulti'){multi=k==='smulti';return start()}
  if(k==='sreset'){config={};return start()}
  if(k==='sgo')return start(['sampling','temporal','slices','road','response','boundary','mine','replay'].includes(tab)?tab:'overview');
  if(k==='sclose'){
   stop();for(const d of Object.keys(privateData)){delete privateData[d];models[d]=dict[d].default}
   delete dict.waymo;ds='nuscenes';config={};multi=false;agent.clear();return start();
  }
 }
 async function onChange(e){
  const el=e.target,k=el.id;
  if((k==='minput'||k==='mcache')&&el.files[0]){
   const file=el.files[0];el.value='';
   return mine({...mparams(),mode:'mix',[k==='minput'?'file':'cache']:file});
  }
  if(k==='slocal'&&el.files[0]){const f=el.files[0];el.value='';return archiveImport(f)}
  if(k==='sds'){if(!dict[el.value])return needPrivate();ds=el.value;config={};return start()}
  const steady=()=>['slices','sampling','temporal','road','response','boundary','mine','replay'].includes(tab)&&!multi?tab:'overview';
  if(k==='smodel'||el.dataset.model){models[el.dataset.model||ds]=+el.value;return start(steady())}
  if(k==='sclass'){if(+el.value!==-2)config.categories=+el.value>=0?[+el.value]:[];return start(steady())}
  if(k==='scommon'||k==='sminimum'){
   cat=$('scommon').value;minimum=+$('sminimum').value;
   if(!result)return start();
   result={...compare(result.rows,cat,minimum),rows:result.rows};return show('overview');
  }
  if(k==='slist')return showQueue(listQuery(el.value));
  if(k==='srule'||k==='ssort')return showQueue(listQuery(query.list,+$('srule')?.value||0,$('ssort').value));
  if(k==='sframe')return seek(+el.value);
  if(k==='spaint'){mode=el.value;return seek(frameData.current.frame)}
 }
 root.addEventListener('click',e=>handle(e).catch(fail));
 root.addEventListener('change',e=>onChange(e).catch(fail));
 $('scancel').onclick=()=>{stop();busy(false);current=result=null;rev++;$('snav').replaceChildren();$('sout').replaceChildren();$('sreport').disabled=true;agent.refresh();status('已取消，请点击开始筛查重新加载。')};
 return {pause(){diag?.pause();if(locks){stop();busy(false);loaded=false}rev++;resetView()},
 async open(key,pending){
  const joint=key==='joint';
  $('snormal').hidden=joint;$('sjroot').hidden=!joint;
  if(joint){
   const {jointPage}=await import('./joint-page.js?v=122455');
   diag??=jointPage($('sjroot'),lang);if(!$('sjroot').hidden)await diag.open();return;
  }
  openPlayer=key==='waymo-play';
  if(openPlayer)key='waymo';
  if(!loaded){
   for(const k of ['nuscenes','semantickitti']){
    dict[k]=await cached('./archive/'+k+'/index.json');models[k]??=dict[k].default;
   }
  }
  if(pending){ds=pending.dataset||'nuscenes';models[ds]=pending.model??manifest(ds).default;config={range:pending.range||{}};multi=false}
  else if(key==='compare')multi=true;
  else if(key&&dict[key]){ds=key;config={};multi=false}
  else if(!key&&loaded&&current&&!multi){await show(tab);return}
  if(key==='waymo'&&!dict.waymo){
   current=result=null;multi=false;tab='overview';agent.clear();
   $('snav').replaceChildren();$('sgrid').classList.remove('reporting');status();
   toolbar();agent.refresh();$('sscope').textContent='Waymo · 等待打开本机归档';
   $('scontrols').hidden=true;$('sreport').disabled=true;$('sagent').hidden=true;
   $('sout').innerHTML=block(openPlayer?'Waymo · 直接回放点云':'在浏览器读取本机 Waymo 归档',hint('用右上角「打开本机归档」选择 Waymo-5976-3D.dascan。可按场景及帧段连续播放和分析。只含计数的归档可筛查，无法显示点云。文件不上传。')+'<a class="slink" href="#scan/nuscenes">查看公开验证归档 →</a>');return;
  }
  loaded=true;await start(openPlayer?'replay':'overview');openPlayer=false;if(pending)await agent.ask(pending.question);
 }};
}
