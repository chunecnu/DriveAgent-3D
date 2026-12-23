import {tasks,catalog,fileFor,readView,compareOccupancy,detectionWindow,nearestBoxes} from './scenes.js?v=122407';
import {draw,camera,controls,cls,colors} from './cloud.js?v=122407';
import {cached,fmt,pc} from './archive.js?v=122306';
import {icon} from './landing.js?v=122306';
import {table,bar,esc} from './report.js?v=122407';
import {post} from './talk.js?v=122407';
const $=k=>document.getElementById(k),el=$('dvexplore');
const opts=(entries,selected)=>entries.map(([k,v])=>'<option value="'+esc(k)+'"'+(k==selected?' selected':'')+'>'+esc(v)+'</option>').join('');
const num=n=>n==null?'—':n.toFixed(3)+' m';
const button=(id,key,label)=>'<button type="button" id="'+id+'" aria-label="'+label+'" title="'+label+'">'+icon(key)+'</button>';
const messages=new Map();
let current=null;
export function stopExplore(){current?.stop();current?.observer?.disconnect();current=null}
const totals=counts=>Object.values(counts).reduce((v,x)=>v+x,0);
function rowLabel(q,e){
 if(q.task==='track')return (e.track.seed?'首帧初始化':'三维中心误差 '+num(e.track.current_m))+'　·　最大误差 '+num(e.track.max_m);
 if(e.scores)return '非空类 mIoU '+pc(e.scores.miou)+'　·　'+e.scores.nonempty+' 类';
 if(e.detection)return '命中 '+e.detection.hits+'　漏检 '+e.detection.missed+'　未匹配预测 '+e.detection.unmatched;
 if(e.occupiedGT)return fmt(totals(e.occupiedGT))+' 个占用体素';
 return fmt(e.points)+' 点　·　'+totals(e.gtBoxes)+' 个真值框';
}
function evidenceUI(cat,q,e){
 const {task,s}=q;
 const head=s=>'<h2>'+s+'</h2>';
 if(task==='track'){
  const t=e.track;
  return head('TrackAny3D · 三维中心误差')+'<p>目标 #'+t.uid.slice(0,10)+'　平均 '+num(t.mean_m)+'　最大 '+num(t.max_m)+'　<button class="link" id="tworst">定位第 '+t.worst+' 帧</button></p><div class="tchart">'+t.errors_m.map((v,j)=>'<button data-ti="'+j+'" style="--v:'+Math.floor(95*(v||0)/(t.max_m||1))+'%" aria-pressed="'+(q.i===j)+'" title="第 '+(j+1)+' 帧 · '+num(v)+'"><i></i><small>'+(j+1)+'</small></button>').join('')+'</div><p class="dsub">首帧用于初始化，未观测到真值时不计误差。仅回放点云与三维框。</p>';
 }
 if(task==='occ'||task==='future'){
  const future=task==='future',labels=future?['可移动类 GMO','静态类 GSO']:cat.names;
  const scores=e.scores,pool=future?e.fourStepPooled:e.scenePooled;
  const additional=future?'最后观测帧 '+e.anchor+'　·　向后 '+e.offset+' 帧，GMO 包括停驶的车辆。':
   (e.display_m===.8?'真值按 0.8 m 合并显示，统计使用原始 0.2 m 体素。':'按 0.2 m 原生网格核对，忽略噪声标注。');
  return head(future?'OccProphet · 4D 预测':'OpenOccupancy · 体素统计')+'<p class="dsub">'+additional+'</p>'+
   (scores?'<p>当前帧 '+pc(scores.miou)+'　'+(future?'四帧合并':'本场景合并')+' '+pc(pool.miou)+'　·　只平均并集非空的前景类别</p>'+
   table(['类别','真值','预测','漏分','误报','当前 IoU','合并 IoU'],scores.classes.map((v,j)=>[labels[j],fmt(v.gt),fmt(v.predicted),fmt(v.fn),fmt(v.fp),bar(v.iou),pc(pool.classes[j].iou)])):
   table(['类别','占用体素'],labels.map((x,j)=>[x,fmt(e.occupiedGT[j+1])])));
 }
 if(e.detection){
  const different=e.comparison;
  return head('检测匹配与类别结果')+'<p class="dsub">同类按预测置信度从高到低，就近一对一匹配。水平中心距小于 '+e.radius_m+' m，置信度 ≥ '+q.threshold+'。这里显示单帧计数。</p>'+
  (different?table(['检测模型','真值','预测','命中','漏检','未匹配预测'],Object.entries(different).map(([k,v])=>[k,v.gt,v.predicted,v.hits,v.missed,v.unmatched])):'')+
  table(['类别','真值框','预测框','命中','漏检','未匹配预测'],Object.entries(e.detection.categories).map(([k,v])=>[k,v.truth,v.predicted,v.hits,v.missed,v.unmatched]))+
  (e.segmentation?'<p><b>联合分割</b>　'+fmt(e.segmentation.points)+' 有效点　准确率 '+pc(e.segmentation.accuracy)+'　非空类 mIoU '+pc(e.segmentation.miou)+'</p>'+
  table(['类别','真值','命中','漏分','IoU'],Object.entries(e.segmentation.perClass).filter(([k,v])=>v.gt||v.predicted).map(([k,v])=>[k,fmt(v.gt),fmt(v.tp),fmt(v.fn),bar(v.iou)])):'');
 }
 return head('点云标注与空间位置')+'<p class="dsub">自车坐标系，向前为 X 正方向，向左为 Y 正方向。水平距离按真值框中心计算。场景内的帧号从 1 开始。</p>'+
 table(['最近目标','类别','水平距离','纵向 X','横向 Y'],e.nearestGT.map(b=>['#'+b.id,b.category,num(b.distance),num(b.x),num(b.y)]))+
 table(['语义类别','真值点','真值框'],cat.names.map(k=>[k,fmt(e.semanticGT[k]),cls.includes(k)?e.gtBoxes[k]||0:'—']));
}
export async function explore(task,lang){
 stopExplore();
 const q={task,threshold:.3,radius:2,anchor:0,i:0,classes:[],voxelClass:-1,choice:'',s:'',uid:'',index:0};
 const cam=camera(),isDet=['joint','boxes'].includes(task),track=task==='track',future=task==='future',voxel=future||task==='occ',hasBox=!voxel&&task!=='seg';
 const live={stop};current=live;
 let marking=null;
 let play=0,running=false,busy=false,serial=0,view=null,timeline=[],cursor=0,scenes=[],raf,available=[];
 const alive=()=>current===live;
 el.innerHTML='<div id="taskNav" class="dline sectionline">'+Object.entries(tasks).map(([k,v])=>'<a aria-current="'+(k===task?'page':'false')+'" href="#workbench/'+k+'">'+v+'</a>').join('')+'</div><div id="taskPanel" class="dsub">正在核对可用场景…</div>';
 const cat=await catalog();if(!alive())return;
 available=task==='joint'?cat.validation:task==='boxes'?Object.keys(cat.detections):track?Object.keys(cat.tracks):future?[...new Set(cat.future.map(x=>x.scene))]:cat.all;
 available=available.filter(s=>cat.released.has(s));
 scenes=[available[0]];
 const labels=future?['GMO','GSO']:cat.names;
 const combo=(id,label)=>'<select id="'+id+'" aria-label="'+label+'"></select>';
 const toggle=(id,name)=>'<button class="daction" id="'+id+'">'+name+'</button>';
 const opt=(id,name,v,step,min,max)=>'<label>'+name+' <input id="'+id+'" type="number" value="'+v+'" step="'+step+'" min="'+min+'" max="'+max+'"></label>';
 const many=!track&&!future&&task!=='boxes';
 const setting=hasBox&&!track?'<details><summary>检测类别</summary><div class="panel right classes">'+cls.map(k=>'<label><input type="checkbox" name="tc" value="'+k+'">'+k+'</label>').join('')+'<span class="dsub">留空显示全部类别</span></div></details>':'';
 const intro=task==='seg'?'按场景浏览全部标注。在分析工作台可以选择验证集模型。':task==='boxes'?'只列入与场景、帧和模型校验一致的缓存。':track?'选择一个有预测的目标，播放或跳到误差最大帧。':voxel?'切换真值、预测和错误体素，指标按原生分辨率计算。':task==='joint'?'联合展示语义分割与检测框。可选 '+fmt(available.reduce((n,s)=>n+cat.scenes[s],0))+' 帧。':'基于点云与三维标注回答目标数量、位置和距离问题。';
 $('taskPanel').outerHTML='<div id="taskPanel"><div class="dtools">'+combo('tscene','场景')+(many?toggle('tmany','多场景与帧段'):'')+combo('tmodel','预测或目标')+
 (isDet?opt('tscore','置信度',.3,.05,0,1)+opt('tradius','匹配半径 m',2,.5,.5,10):'')+setting+
 (voxel?'<select id="tcls" aria-label="体素类别">'+opts([[-1,'全部类别'],...labels.map((k,j)=>[j,k])],-1)+'</select>':'')+
 '<span id="tmeta" class="dsub"></span></div>'+
 '<dialog id="tmodal"><form><div class="dline dwide"><h2>选择场景和帧段</h2><button type="button" id="tclose">×</button></div><div class="dline">'+toggle('tall','全选')+toggle('tnone','清空')+'<input id="tfind" placeholder="过滤场景名"></div><div id="tgrid"></div><p>每个场景应用相同的起止帧。未填写时播放完整场景。</p><div class="dline">'+opt('tlo','起始帧','',1,1,100)+opt('thi','结束帧','',1,1,100)+'<button type="submit" class="daction dprimary">应用</button></div><p id="terror"></p></form></dialog>'+
 '<div class="dline dwide tcurrent"><b id="tframe"></b><span class="dsub" id="tresult"></span></div><div class="dbody"><section class="dbox">'+
 '<div class="dplot"><canvas id="tcloud" aria-label="场景回放"></canvas><div class="dover dline dwide"><div class="dline">'+combo('tpaint','点云着色')+combo('tlayer','框图层')+'</div><div class="dline">'+(track?'<button id="tfocus">聚焦</button>':'')+'<button id="tbev">俯视</button>'+button('treset','reset','复位')+'</div></div><div class="dcaption dline dwide"><span id="tlegend"></span><button id="tclear" hidden>取消高亮</button><span id="tcount"></span></div></div>'+
 '<div class="dplay">'+button('tprev','prev','上一帧')+button('tplay','play','播放')+button('tnext','next','下一帧')+'<input id="tposition" type="range" min="0" value="0" aria-label="切换帧"><strong id="tno"></strong><select id="tspeed" aria-label="速度"><option value="0.5">0.5×</option><option selected value="1">1×</option><option value="2">2×</option></select></div><div class="drec"><div id="tthumbs" class="dline"></div><p class="dsub">'+intro+'</p></div></section>'+
 '<aside class="dbox"><div class="dline dwide dpan"><div class="dline"><span class="dicobg">'+icon('agent')+'</span><h2>场景 Agent</h2></div><span class="dsub" id="tmark">'+esc($('dvmark').textContent)+'</span></div><div class="dturn" id="tturn" aria-live="polite"></div><div class="daskbox"><div class="dquick" id="tquick"></div><form id="tform" class="dinput"><textarea id="ttext" rows="2" maxlength="900" placeholder="询问当前场景，或指定帧号…"></textarea><div class="dline dwide"><span class="dcontext" id="tcontext"></span><button class="daction dprimary" id="tsend" aria-label="发送">'+icon('up')+'</button></div></form></div></aside></div><div class="dbox review" id="tdetails"></div></div>';
 $('tscene').innerHTML=opts(available.map(s=>[s,s]),scenes[0]);
 $('tlayer').hidden=!hasBox;$('tlayer').innerHTML=opts(isDet||track?[['both','真值与预测'],['truth','仅真值框'],['boxes','仅预测框'],['off','隐藏框']]:[['truth','真值框'],['off','隐藏框']]);
 const cv=$('tcloud');
 live.observer=controls(cv,cam,paint);
 function stop(){running=false;clearTimeout(play);cancelAnimationFrame(raf);if(alive()&&$('tplay'))$('tplay').innerHTML=icon('play')}
 function paint(){
  cancelAnimationFrame(raf);
  raf=requestAnimationFrame(()=>{
   if(!alive())return;
   const focus=track&&(view?.rawBoxes?.[1]?.[0]||view?.rawBoxes?.[0]?.[0]);
   const a={ds:'nuscenes',mi:0,m:{names:labels},at:()=>focus?[0,0,0,-1,focus[3],focus[4]]:null};
   draw(cv,cam,{a,f:q.i,c:3,id:-1,cloud:view?.cloud,mode:$('tpaint').value||'gt',track:false,mark:marking?.mask,rawBoxes:marking?.boxes??view?.rawBoxes,threshold:0,layer:$('tlayer').value,voxel});
  });
 }
 function entry(q){
  if(task==='fusion'&&cat.validation.includes(q.s))return [...cat.meta.models,'原始标注'];
  if(task==='boxes')return Object.keys(cat.detections[q.s]);
  if(task==='occ')return [...Object.keys(cat.occ[q.s]||{}),'真值'];
  return [];
 }
 function configure(reset){
  if(!(scenes.includes(q.s)))q.s=scenes[0];
  const choices=entry(q);
  let list=choices.map(x=>[x,x]);
  if(track){
   list=Object.keys(cat.tracks[q.s]).map((u,i)=>[u,'车辆 '+(i+1)+' · #'+u.slice(0,8)]);
   if(reset||!cat.tracks[q.s][q.uid])q.uid=list[0][0];
  }else if(future){
   list=cat.future.map((v,i)=>[i,v.scene+' · 起点 '+(1+v.anchor)+' · '+(i+1)]);
  }else if(reset||!choices.includes(q.choice))q.choice=choices[0]||'';
  $('tmodel').hidden=!list.length;$('tmodel').innerHTML=opts(list,track?q.uid:future?q.anchor:q.choice);
  const compare=task==='fusion'&&q.choice&&q.choice!=='原始标注'||task==='joint'||future||task==='occ'&&q.choice!=='真值';
  const paints=compare?[['pred','预测'],['gt','真值'],['all','整帧错误']]:[['gt','真值']];
  $('tpaint').innerHTML=opts(paints,reset?null:$('tpaint').value);$('tpaint').hidden=!compare;
 }
 function build(reset=true,load=true){
  stop();configure(reset);timeline=[];
  for(const s of scenes){
   const v=cat.future[q.anchor];
   for(let i=0;i<cat.scenes[s];i++){
    if(future&&(s!==v.scene||i<=v.anchor||i>v.anchor+4))continue;
    if(task==='boxes'&&!cat.detections[s][q.choice]?.[i])continue;
    if(i+1<(q.lo||1)||i+1>(q.hi||Infinity))continue;
    timeline.push([s,i]);
   }
  }
  const sel=$('tscene');
  sel.querySelector('[value="multi"]')?.remove();
  if(scenes.length>1)sel.add(new Option('已选 '+scenes.length+' 个场景','multi'),0);
  sel.value=scenes.length===1?scenes[0]:'multi';
  $('tmeta').textContent=available.length+' 个可选场景 · 回放 '+fmt(timeline.length)+' 帧';
  $('tposition').max=timeline.length-1;
  if(!timeline.length){$('tframe').textContent='无可用预测';return}
  const i=reset?0:timeline.findIndex(([s,i])=>s===q.s&&i===q.i);
  if(load)seek(Math.max(i,0));
 }
 function updateLegend(){
  const layer=$('tlayer').value,paint=$('tpaint').value;
  const legend=paint==='all'?(voxel?'橙色 · 漏占或错分类　黄色 · 多占':'橙色 · 类别错误'):hasBox&&layer!=='off'?(layer==='truth'?'白色虚线 · 真值框':(layer==='both'?'虚线 · 真值　':'')+'实线 · 预测　'+q.classes.join(' / ')):voxel?'占用体素中心 · '+(view?.evidence.display_m||.2)+' m':'点云按语义类别着色';
  $('tlegend').textContent=marking?.caption||legend;
  $('tclear').hidden=!marking;
 }
 async function seek(index,auto=false){
  if(!auto)stop();
  if(!alive()||!timeline[index])return;
  const seq=++serial,previous=q.s;
  cursor=index;[q.s,q.i]=timeline[index];
  if(previous!==q.s)configure(false);
  view=null;marking=null;
  $('tframe').textContent=q.s+'　/　第 '+(q.i+1)+' 帧　·　'+tasks[task];$('tresult').textContent='正在加载…';
  $('tposition').value=index;$('tno').textContent=(index+1)+' / '+timeline.length;
  $('tcount').textContent='';$('tcontext').textContent=q.s+' / '+(q.i+1);
  $('tprev').disabled=index===0;$('tnext').disabled=index===timeline.length-1;$('tplay').disabled=timeline.length===1;
  $('tdetails').textContent='';$('tsend').disabled=true;
  updateLegend();paint();
  try{
   const result=await readView(cat,{...q});
   if(seq!==serial||!alive())return;
   view=result;
   const e=view.evidence;
   $('tresult').textContent=rowLabel(q,e);
   $('tcount').textContent=fmt(view.cloud[0].length)+(voxel?' 个体素':' 点');
   const a=Math.max(0,Math.min(index-6,timeline.length-14));
   $('tthumbs').innerHTML=timeline.slice(a,a+14).map(([s,n],j)=>'<button data-ti="'+(a+j)+'" aria-pressed="'+(index===j+a)+'" title="'+s+' / '+(n+1)+'">'+(n+1)+'</button>').join('');
   $('tdetails').innerHTML=evidenceUI(cat,q,e);
   if($('tworst'))$('tworst').onclick=()=>seek(e.track.worst-1);
   if(!busy&&!$('tturn').querySelector('.duser')){
    $('tturn').innerHTML='<div class="dbasis">'+q.s+'　/　'+(q.i+1)+'　·　'+esc(e.model||e.track?.model||'nuScenes')+'</div><p>'+esc(rowLabel(q,e))+'</p>'+
    (e.nearestGT?.length?table(['最近真值目标','水平距离','纵向 X'],e.nearestGT.slice(0,4).map(b=>[b.category,num(b.distance),num(b.x)])):e.scores?table(['类别','IoU'],e.scores.classes.map((x,i)=>[labels[i],pc(x.iou)]).filter(x=>x[1]!=='—').slice(0,5)):'')+
    '<p class="dsub">上下文跟随当前回放帧。可询问目标位置、历史变化或当前预测。</p>';
   }
   $('tsend').disabled=busy;paint();updateLegend();
   if(!auto)lang();
   const next=timeline[index+1];
   if(!future&&next&&(next[0]!==q.s||next[1]>>3!==(q.i>>3)))cached(fileFor(cat,...next),true).catch(()=>{});
  }catch(err){
   if(seq!==serial||!alive())return;
   stop();$('tresult').textContent='当前帧载入失败，点击重试。'+err.message;
   $('tdetails').innerHTML=toggle('tretry','重试');$('tretry').onclick=()=>seek(index);
  }
 }
 async function tick(){
  if(!alive()||!running)return;
  if(cursor+1===timeline.length){stop();return}
  play=setTimeout(async()=>{if(!alive()||!running)return;await seek(cursor+1,true);tick()},500/Number($('tspeed').value));
 }
 $('tscene').onchange=e=>{if(e.target.value==='multi')return;scenes=[e.target.value];q.lo=q.hi=null;build()};
 $('tmodel').onchange=e=>{if(track)q.uid=e.target.value;else if(future)q.anchor=+e.target.value;else q.choice=e.target.value;build(false)};
 if(many)$('tmany').onclick=()=>{
  stop();$('tfind').value='';$('tlo').value=q.lo||'';$('thi').value=q.hi||'';$('terror').textContent='';
  $('tgrid').innerHTML=available.map(s=>'<label><input type="checkbox" value="'+s+'" '+(scenes.includes(s)?'checked':'')+'>'+s+'</label>').join('');
  $('tmodal').showModal();
 };
 $('tclose').onclick=()=>$('tmodal').close();
 $('tfind').oninput=e=>{for(const node of $('tgrid').children)node.hidden=!node.textContent.includes(e.target.value)};
 for(const id of ['tall','tnone'])$(id).onclick=e=>{e.preventDefault();for(const t of $('tgrid').querySelectorAll('label:not([hidden]) input'))t.checked=id==='tall'};
 $('tmodal').querySelector('form').onsubmit=e=>{
  e.preventDefault();
  const selected=Array.from($('tgrid').querySelectorAll('input:checked'),v=>v.value),lo=+$('tlo').value||1,hi=+$('thi').value||null;
  if(!selected.length||hi&&hi<lo||!selected.some(s=>cat.scenes[s]>=lo)){$('terror').textContent='所选场景与帧段没有交集。';return}
  scenes=selected;q.lo=lo;q.hi=hi;$('tmodal').close();build();
 };
 $('tprev').onclick=()=>seek(cursor-1);$('tnext').onclick=()=>seek(cursor+1);
 $('tposition').oninput=e=>seek(+e.target.value);
 $('tplay').onclick=async()=>{if(running){stop();return}running=true;$('tplay').innerHTML=icon('pause');if(cursor===timeline.length-1)await seek(0,true);tick()};
 $('taskPanel').onclick=e=>{const t=e.target.closest('[data-ti]');if(t)seek(+t.dataset.ti)};
 $('tclear').onclick=$('tlayer').onchange=$('tpaint').onchange=()=>{marking=null;paint();updateLegend()};
 $('tbev').onclick=e=>{cam.top=!cam.top;cam.yaw=cam.top?0:.23;e.target.textContent=cam.top?'三维':'俯视';paint()};
 if(track)$('tfocus').onclick=()=>{cam.focus=!cam.focus;paint()};
 $('treset').onclick=()=>{Object.assign(cam,camera());$('tbev').textContent='俯视';paint()};
 $('taskPanel').onchange=e=>{
  if(['tradius','tscore'].includes(e.target.id)||e.target.name==='tc'||e.target.id==='tcls'){
   if(isDet){q.radius=Math.min(10,Math.max(.5,+$('tradius').value));q.threshold=Math.min(1,Math.max(0,+$('tscore').value));$('tradius').value=q.radius;$('tscore').value=q.threshold}
   q.classes=Array.from(el.querySelectorAll('[name=tc]:checked'),v=>v.value);
   q.voxelClass=+$('tcls')?.value;if(!voxel)q.voxelClass=-1;
   seek(cursor);
  }
 };
 const prompts=track?['定位跟踪偏差最大的一帧','当前帧与前后帧相比如何？']:voxel?['当前帧哪类表现最弱？','结合前后帧分析变化']:isDet?['哪些类别漏检了？','列出最近的三个漏检框']:['最近目标是什么？','当前帧有几辆汽车？'];
 $('tquick').innerHTML=prompts.map(s=>'<button>'+s+'</button>').join('');
 $('tquick').onclick=e=>{if(e.target.tagName==='BUTTON')ask(e.target.textContent)};
 $('tform').onsubmit=e=>{e.preventDefault();ask($('ttext').value.trim())};
 $('ttext').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('tform').requestSubmit()}};
 async function ask(question){
  if(!alive()||busy||!view||!question)return;
  stop();busy=true;$('tsend').disabled=true;$('ttext').value='';
  const box=$('tturn'),turns=messages.get(task)||[];
  const add=(name,text)=>{const p=document.createElement('div');p.className=name;p.textContent=text;box.append(p);box.scrollTop=box.scrollHeight;return p};
  add('duser',question);add('dbasis',q.s+' / '+(q.i+1));
  const line=add('dreply','① GPT-6.3 正在读取场景条件…');
  const request={context:JSON.stringify({task:tasks[task],dataset:'nuscenes',scene:q.s,frame:q.i+1,model:view.evidence.model,classes:labels,frames:timeline.length,availableModels:entry(q),selectedSource:$('tpaint').value,boxOptions:hasBox?cls:[],cameraAvailable:false,interfaceLanguage:document.documentElement.lang}),history:JSON.stringify(turns.slice(-3)),question};
  let stamp=serial;
  try{
   const {plan}=await post({...request,phase:'plan'});
   if(!alive()||stamp!==serial){line.textContent='画面已切换，请在所选帧重试。';return}
   line.textContent='② 正在核对归档和选中的预测…';
   let index=cursor,rebuilt=false;
   if(plan.frame!=null||plan.scene||plan.relative){
    const desired=(plan.frame??(plan.scene&&plan.scene!==q.s?1:q.i+1))+(plan.relative||0);
    index=timeline.findIndex(([s,i])=>s===(plan.scene||q.s)&&i+1===desired);
    if(index<0&&many&&available.includes(plan.scene)&&desired>=1&&desired<=cat.scenes[plan.scene]){
     scenes=[plan.scene];q.lo=q.hi=null;build(true,false);rebuilt=true;index=desired-1;
    }
   }
   if(plan.jump==='worst'&&track)index=view.evidence.track.worst-1;
   if(plan.jump==='first')index=0;if(plan.jump==='last')index=timeline.length-1;
   const additions={windowFrames:timeline.length,cameraAvailable:false};
   if(task==='occ'&&plan.category&&plan.to){
    const scene=plan.scene||q.s;
    const frames=timeline.filter(([s,n])=>s===scene&&n+1>=(plan.first??1)&&n+1<=(plan.last??Infinity)).map(v=>v[1]);
    const pair=compareOccupancy(cat,scene,plan,frames);
    if(!pair?.winner)throw Error('所选范围没有这一对类别的可比较体素。');
    additions.pairComparison=pair;
    if(plan.open||plan.jump||plan.paint){
     index=timeline.findIndex(([s,i])=>s===scene&&i+1===pair.winner.frame);
     q.choice=pair.winner.model;$('tmodel').value=q.choice;
     q.voxelClass=-1;$('tcls').value='-1';rebuilt=true;
    }
   }
   if(index<0)throw Error('该帧没有对应的任务结果，或不在已选范围中。');
   if(rebuilt||index!==cursor||!view){
    const pending=seek(index);stamp=serial;await pending;
    if(serial!==stamp)throw Error('画面已切换，请在所选帧重试。');
   }
   if(!alive()||!view||index!==cursor)throw Error('画面已切换，请重新提问。');
   const wanted=[...new Set([plan.category,plan.also].filter(Boolean).flatMap(v=>v.split(/[,，/ ]+/)))];
   if(plan.boxes&&hasBox)$('tlayer').value=plan.boxes==='gt'?'truth':plan.boxes==='pred'?'boxes':'both';
   if(track&&plan.jump==='worst')$('tlayer').value='both';
   if(task==='boxes'&&(plan.action==='compare'||plan.exclusive)){
    const found=await detectionWindow(cat,q,timeline.filter(([,i])=>i+1>=(plan.first??1)&&i+1<=(plan.last??Infinity)),plan);
    if(!alive()||serial!==stamp)return;
    additions.detectionWindow=found.metrics;
    const key=plan.exclusive||plan.paint&&q.choice,only=found.boxes.get(q.s+'/'+q.i)?.[key];
    if(only){
     $('tlayer').value='both';
     marking={boxes:[only.map(v=>v.gt),only.map(v=>v.pred)],caption:key+' 独有检出 · 本帧 '+only.length+' 个'};
     additions.highlight={source:key,displayed:only.length,kind:'该帧独有命中，无独有命中时不绘框'};
    }
   }else if(plan.action==='nearest'&&view.rawBoxes&&wanted.length){
    const result=nearestBoxes(view.rawBoxes[0],wanted);
    additions.nearestByClass=result.measurements;
    if(plan.paint||plan.open||plan.boxes){
     $('tlayer').value='truth';
     marking={boxes:[result.boxes,[]],caption:'最近标注框 · '+result.measurements.map(v=>v.category+' '+v.distance+' m').join(' / ')};
     additions.highlight={kind:'各类最近真值框',displayed:result.boxes.length};
    }
   }else if(additions.pairComparison&&(plan.open||plan.paint||plan.jump)){
    const comp=additions.pairComparison,cls=labels.indexOf(comp.from),to=labels.indexOf(comp.to);
    $('tpaint').value='pred';
    let shown=0;for(let n=0;n<view.cloud[4].length;n++)if(view.cloud[4][n]===cls&&view.cloud[5][n]===to)shown++;
    if(shown!==comp.winner.miss)throw Error('体素证据未对齐，已取消高亮。');
    marking={mask:{cls,to},caption:comp.from+' → '+comp.to+' · '+fmt(shown)+' 个错分体素'};
    additions.highlight={kind:'仅高亮该方向错分体素',displayed:shown};
   }else if(!voxel&&task!=='boxes'&&plan.paint&&plan.category&&labels.includes(plan.category)){
    const cls=labels.indexOf(plan.category);
    const source=task==='fusion'&&view.evidence.semanticPredictionValid?$('tpaint').value:plan.paint==='pred'&&view.cloud[5]?'pred':'gt';
    const gt=view.cloud[4],values=source==='pred'?view.cloud[5]:gt;
    let count=0;for(let i=0;i<gt.length;i++)if(gt[i]>=0&&values[i]===cls)count++;
    marking={mask:{source,cls},caption:(source==='pred'?'预测':'真值')+' · '+plan.category+' · '+fmt(count)+' 点'};
    additions.highlight={source,category:plan.category,displayed:count,background:'灰色',GTBoxes:$('tlayer').value==='truth'?view.rawBoxes?.[0]?.length:null};
   }
   updateLegend();paint();
   const evidence={...additions,task:tasks[task],current:view.evidence,source:'nuScenes，标注与归档预测，无相机画面',layers:$('tlayer').value,display:$('tpaint').value};
   if(additions.pairComparison){
    const {scene,frame,model,display_m}=view.evidence;
    evidence.current={scene,frame,model,display_m};
   }
   if(view.rawBoxes){
    const list=view.rawBoxes.map(set=>set.filter(b=>!wanted.length||wanted.includes(b[0])).map(b=>[b[0],b[2]?.slice(0,10),b[3],b[4],+Math.hypot(b[3],b[4]).toFixed(2),b[1]]).sort((x,y)=>x[4]-y[4]));
    evidence.sortedGTandPred=list.map(v=>v.slice(0,12));evidence.fields=['class','id','x','y','distance_m','score'];
   }
   if(plan.action==='neighbors'){
    const other=timeline.slice(Math.max(0,cursor-2),cursor+3).filter(([s,i])=>s===q.s&&i!==q.i);
    evidence.neighbors=await Promise.all(other.map(async([s,i])=>{
     const v=(await readView(cat,{...q,s,i},true)).evidence;
     return {scene:s,frame:i+1,boxes:v.gtBoxes,predictions:v.predictedBoxes,errors:v.detection,miou:v.scores?.miou??v.segmentation?.miou,track:v.track?.current_m,nearest:v.nearestGT?.[0],points:v.points};
    }));
   }
   if(serial!==stamp||!alive()){line.textContent='画面已切换，已取消先前的问题。';return}
   if(JSON.stringify(evidence).length>18000)delete evidence.sortedGTandPred;
   line.textContent='③ GPT-6.3 正在分析证据…';
   const result=await post({...request,phase:'answer',evidence:JSON.stringify(evidence)});
   if(!alive())return;
   result.text=result.text.replace(/\*\*/g,'');
   line.textContent=(stamp===serial?'':'以下为提问时的结果。\n')+result.text;
   $('tmark').textContent='GPT-6.3 Astra';
   const details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');
   summary.textContent='工具参数与证据';pre.textContent=JSON.stringify({plan,evidence},null,2);details.append(summary,pre);box.append(details);
   turns.push([question.slice(0,220),result.text.slice(0,350)]);messages.set(task,turns.slice(-3));
  }catch(e){
   line.textContent=/[\u4e00-\u9fa5]/.test(e.message)?e.message:e.message==='monthly_cap'?'本月共用额度已达上限。':'云端分析暂未完成，请重试。';
   if(alive())$('ttext').value=question;
  }finally{busy=false;if(alive()){$('tsend').disabled=!view;box.scrollTop=box.scrollHeight}}
 }
 build();lang();
}
