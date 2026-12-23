import {joint} from './audit-tools.js?v=122306';
import {icon,landing} from './landing.js?v=122306';
import {load,get,summary,names,short,fmt,pct,pc,tagName,bands,bandName} from './archive.js?v=122306';
import {levels,gate,topGate,incidentSummary,severitySummary,frameComparison} from './analysis.js?v=122306';
import {showInstance} from './insight.js?v=122407';
import {explore,stopExplore} from './explore.js?v=122407';
import {controls,draw,camera,points,attachSlices,boxes,colors} from './cloud.js?v=122407';
import {agent,checkService,summaryAgent} from './talk.js?v=122407';
import {report,table,esc,button,bar,grid} from './report.js?v=122407';
import {translate} from './translate.js?v=122407';
const $=id=>document.getElementById(id);
const S={a:null,tab:'events',ds:'nuscenes',c:6,id:-1,frame:0,rows:[],filter:{},ids:[],range:{},view:[],mode:'diff',layer:'off',threshold:.3,classes:[],full:true,offset:0,ref:-1};
const root=$('da-study-23'),cam=camera();
const tabs={events:'事件分析',motion:'动态目标',severity:'动静态错分',common:'跨模型共性',raw:'错误案例',groups:'分组统计',summary:'总览',saved:'案例库'};
const opt=(x,label,current)=>'<option value="'+esc(String(x))+'"'+(String(x)===String(current)?' selected':'')+'>'+esc(label)+'</option>';
const select=(id,opts,val,label)=>'<select id="'+id+'" aria-label="'+label+'">'+Object.entries(opts).map(([k,v])=>opt(k,v,val)).join('')+'</select>';
const msg=(text='')=>{$('dvmsg').hidden=!text;$('dvmsg').textContent=text};
const quick=await get('./app/quick.json?v=122306');
let suggestions=null,scanView,scanRequest;
function goScan(question){
 scanRequest={question,dataset:S.a?.ds,model:S.a?.mi,range:S.range};
 goto('scan');
}
let running=false,play=0,epoch=0,serial=0,visible='home',lastFetch,redraw=0,caseIndex=-1,qualityIssue=false;
let en=localStorage.daLang==='en';
const snapshots=()=>{try{return JSON.parse(localStorage.daCases||'[]')}catch{return []}};
const context=()=>{const a=S.a;return {ds:a.ds,scene:a.frames[S.frame][0],focus:a.frames[S.frame][1],uid:a.obj.uids[S.id],cls:a.m.names[S.c],mi:a.mi,tab:S.tab,lo:a.frames[S.view[0]][1],hi:a.frames[S.view.at(-1)][1]}};
const shortId=v=>v?.length>11?v.slice(0,8):v;
const lang=()=>translate(root,en);
const labels=['共同失效 8.35 秒 · 5 组预测','683 个点被判为摩托车骑手','稳定恢复比点数恢复晚 3 帧','横向轨迹与稀疏目标','车辆的相对接近速度','区分交通参与者与环境','原始片段与归并事件','从整段回到最差帧'];
function home(filter=0){
 $('dvcases').innerHTML=quick.map((d,i)=>filter&&d.ds!==(filter===1?'nuscenes':'semantickitti')?'':'<button data-open="'+d.key+'"><span class="dline dwide"><span>'+names[d.ds]+'</span><span class="dmono">'+d.scene+' / '+d.focus+'</span></span><span class="dbold">'+d.title+'</span><span class="ddetail">'+labels[i]+'</span><span class="dline dwide"><span class="dspark">'+d.spark.map(v=>'<i style="--hh:'+Math.max(5,v)+'%;background:var(--da-'+(v<50?'bad':'good')+'bar)"></i>').join('')+'</span><span class="dline ddar">复核 '+icon('arrow')+'</span></span></button>').join('')+'<button data-nav="studio"><span class="dline dwide">自定义分析<span class="dmono">10,090 帧</span></span><span class="dbold">从完整公开归档开始</span><span class="ddetail">自选模型、类别、场景与帧段</span><span class="dline ddar">打开工作台 '+icon('arrow')+'</span></button>';
 document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.filter===filter)));
 lang();
}
function theme(m){
 root.dataset.mode=m;localStorage.daMode=m;
 $('da-study-23').querySelector('[data-do=theme]').innerHTML=icon(m==='light'?'moon':'sun')+(m==='light'?'石墨':'浅灰');
}
function stop(){if(running&&S.cloud&&S.id>=0)showInstance(S);running=false;clearTimeout(play);root.querySelector('[data-do=play]').innerHTML=icon('play')}
function show(page){
 stop();if(visible==='explore')stopExplore();if(visible==='scan')scanView?.pause();visible=page;
 for(const p of ['home','studio','explore','report','scan'])$('dv'+p).hidden=p!==page;
 root.querySelectorAll('[data-nav]').forEach(b=>b.setAttribute('aria-current',b.dataset.nav===page?'page':'false'));
 window.scrollTo(0,0);lang();
}
const drawFrame=()=>{
 cancelAnimationFrame(redraw);redraw=requestAnimationFrame(()=>{
 if(visible==='studio'&&S.a){
  const stats=draw($('dvcloud'),cam,{...S,f:S.frame});
  if(stats){
   $('rectinfo').hidden=false;
   $('rectinfo').textContent=(S.cloud[0].length===S.a.frames[S.frame][3]?'全量':'预览')+' · 投影框涵盖所有深度　'+fmt(stats.total)+' 个有效点　'+fmt(stats.errors)+' 个错误点　'+Object.entries(stats.pairs).sort((x,y)=>y[1]-x[1]).slice(0,3).map(([k,v])=>k+' × '+v).join(' / ');
  }
 }
 });
};
controls($('dvcloud'),cam,drawFrame);
function frameInfo(){
 const {a,c,frame:f,id}=S;
 const v=a.one(f,c,id);
 const cf=a.frames[f];
 $('current').innerHTML='<b>'+esc(cf[0])+'　 /　'+cf[1]+'　 /　'+a.m.names[c]+(id>=0?'　#'+shortId(a.obj.uids[id]):' · 整帧')+'</b><span id="trace">'+(v.absent?'该帧没有此实例观测':('真值 '+fmt(v.gt)+'　命中 '+fmt(v.tp)+'　漏分 '+fmt(v.fn)+'　召回率 '+pc(v.recall)))+'</span>';
 $('dvframe').textContent='第 '+cf[1]+' 帧';
 $('dvrange').max=S.view.length-1;$('dvrange').value=S.view.indexOf(f);
 $('dvcontext').textContent=cf[0]+' / '+cf[1]+' · '+a.m.names[c]+(id>=0?' #'+shortId(a.obj.uids[id]):'');
 const vi=S.view.indexOf(f),lo=Math.max(0,Math.min(vi-9,S.view.length-20));
 $('dvb').innerHTML=S.view.slice(lo,lo+20).map(i=>{
  const r=a.one(i,c,S.follow?.get(i)?.id??id);
  return '<button data-frame="'+i+'" aria-pressed="'+(i===f)+'" title="'+r.scene+' / '+r.frame+' · '+pc(r.recall)+'"><span><i style="height:'+(r.recall==null?0:Math.max(3,r.recall))+'%;background:var(--da-'+(r.recall<50?'bad':'good')+'bar)"></i></span><span>'+r.frame+'</span></button>';
 }).join('');
 $('dvnums').textContent=v.absent?'暂无观测':(v.predictions||[]).filter(x=>x[0]!==v.category).slice(0,3).map(x=>x.join(' × ')).join(' · ')||'无漏分';
 $('pointCount').textContent='载入中';
 if(visible==='studio'&&!running&&en)lang();
}
async function setFrame(f,pause=true){
 if(pause)stop();
 const a=S.a;if(!a||!a.frames[f])return;
 const local=++serial;
 if(!S.view.includes(f))S.view=S.ids.includes(f)?S.ids:[f];
 if(S.follow){
  const nearest=S.follow.get(f);
  if(nearest){S.id=nearest.id}
  else S.follow=null;
 }
 S.frame=f;S.cloud=null;cam.box=null;$('rectinfo').hidden=true;$('insight').hidden=true;S.rawBoxes=null;frameInfo();if(S.follow)legend();drawFrame();
 const display=cloud=>{
  if(local!==serial)return;
  S.cloud=cloud;
  comparison();
  if(!running&&visible==='studio'&&S.id>=0)showInstance(S);
  if(!running&&visible==='studio'&&!$('dvturn').querySelector('.duser')&&$('dvturn').dataset.key!==[S.ds,a.mi,f,S.id,S.c].join('/'))intro();
  $('pointCount').textContent=fmt(cloud[0].length)+' / '+fmt(a.frames[f][3])+' 点'+(cloud[0].length===a.frames[f][3]?'':' · 预览');
  drawFrame();
 };
 if(a.ds==='nuscenes'&&S.layer!=='off')boxes(a,f).then(box=>{if(serial===local){S.rawBoxes=box;drawFrame()}}).catch(()=>{if(serial===local)msg('检测框载入失败，已保留点云。')});
 const corrections=async pts=>{
  if(!running&&S.id>=0){
   try{await attachSlices(a,f,pts)}catch{if(local===serial)msg('空间细分校验暂不可用，暂按厘米精度预览。')}
  }
  return pts;
 };
 const preview=points(a,f,false).then(corrections).then(p=>{if(local===serial&&!S.cloud)display(p);return p}).catch(()=>null);
 lastFetch=(async()=>{
  if(S.full&&!qualityIssue)try{display(await points(a,f,true).then(corrections))}catch{if(local!==serial)return;qualityIssue=true;msg('全分辨率服务当前不可达，使用本站预览包。保留实例点，评测按全量统计。')}
  if(local!==serial)return;
  if(!S.cloud)await preview;
  if(local!==serial)return;
  if(!S.cloud){$('pointCount').textContent='点云加载失败，点帧号重试';stop();return}
  const next=S.view[S.view.indexOf(f)+1];
  if(next!=null&&(running||(f>>3)===(next>>3)))points(a,next,S.full&&!qualityIssue).catch(()=>{});
 })();
 await lastFetch;
}
async function tick(){
 if(!running)return;
 const v=S.view,i=v.indexOf(S.frame),next=v[i+1];if(next==null){stop();return}
 const dt=S.a.continuous(S.frame,next)?S.a.frames[next][2]-S.a.frames[S.frame][2]:.55;
 play=setTimeout(async()=>{if(!running)return;await setFrame(next,false);if(running)tick()},Math.min(1200,dt*1000/+$('dvspeed').value));
}
function pick(e,focus=e.f){
 S.follow=null;
 const {a}=S;
 S.id=e.id;S.c=e.c;$('category').value=e.c;S.current=e;
 caseIndex=S.rows.indexOf(e);
 S.view=S.ids.filter(i=>i>=e.a-2&&i<=e.b+2&&a.frames[i][0]===a.frames[e.f][0]);
 if(!S.view.length)S.view=[focus];
 setFrame(focus);
 if(!running)renderData();
}
function scanScene(){
 const {a,frame:f}=S;
 const s=a.frames[f][0];S.follow=null;S.view=S.ids.filter(i=>a.frames[i][0]===s);S.id=-1;S.current=null;setFrame(f);
}
function prompts(){
 const fallback=en?['Inspect the current frame and two on each side','Which speed range has the most misses?','Find the five worst pedestrian events in the full archive']:['核对当前帧和前后两帧','哪个速度区间漏分最多？','全库检索最严重的 5 个行人事件'];
 const rows=suggestions?.[Number(en)]||fallback;
 $('dvquick').innerHTML=rows.map((s,i)=>'<button title="'+esc(s)+'" data-ask="'+i+'">'+esc(s)+'</button>').join('');
}
function setup(){
 const {a}=S,meta=a.m;
 legend();
 $('dataset').value=a.ds;
 $('model').innerHTML=meta.models.map((m,i)=>opt(i,short(m),a.mi)).join('');
 $('category').innerHTML=meta.names.map((x,i)=>opt(i,x,S.c)).join('');
 $('scene').innerHTML=opt('','全部场景 · '+meta.scenes.length,'')+meta.scenes.map(s=>opt(s,s,null)).join('');
 $('sceneGrid').innerHTML=meta.scenes.map(s=>'<label><input type="checkbox" value="'+s+'">'+s+'</label>').join('');
 $('toolbar').querySelectorAll('button,select:not(#dataset)').forEach(el=>el.hidden=false);
 $('way').hidden=true;$('workspace').hidden=false;
 prompts();
}
function filters(){
 const {a,tab}=S;
 $('tabs').innerHTML=Object.entries(tabs).map(([id,label])=>'<button data-tab="'+id+'" aria-pressed="'+(id===tab)+'">'+label+'</button>').join('');
 const any={events:1,motion:1,severity:1,common:1,raw:1};
 const control=(k,options,label)=>select('q-'+k,options,S.filter[k]??'',label);
 const from=(arr)=>Object.fromEntries(arr.map((v,i)=>[i,v]));
 const rules=Object.fromEntries(a.m.rules.map((v,i)=>[i+1,v]).filter(([i])=>tab==='raw'?i!==17:![4,9,10,15,16].includes(i)));
 $('subfilters').innerHTML=(any[tab]?
  (['events','raw'].includes(tab)?control('rule',{0:'全部诊断规则',...rules},'诊断规则'):'')+
  (tab!=='raw'?control('behavior',{'':'全部行为',...Object.fromEntries(a.obj.tags.map(t=>[t,tagName[t]||t]))},'行为候选')+control('speed',{'':'全部速度',moving:'运动（速度已知）',...Object.fromEntries(bands.map((v,i)=>[v,bandName[i]]))},'速度'):'')+
  (tab==='severity'?control('sustained',{'':'所有低召回片段',1:'持续错入环境 ≥ 0.5 s'},'持续条件'):'')+
  control('to',Object.fromEntries([[-1,'任意错分去向'],...Object.entries(from(a.m.names))]),'误分为')+
  control('order',{errors:'按错误点数',frames:'按持续帧数',time:'按原始帧号',near:'按最近距离',priority:'按复核优先级'},'排序')+
  '<details><summary>更多条件</summary><div class="panel">'+[['near','最近距离 m'],['far','最远距离 m'],['points','最少点数'],['maxPoints','最多点数'],['minFrames','最短帧数']].map(([k,s])=>'<label>'+s+'<input type="number" min="0" id="q-'+k+'" value="'+(S.filter[k]??'')+'"></label>').join('')+control('direction',{'':'全部方向',front:'前方',rear:'后方',left:'左侧',right:'右侧',sides:'左右两侧'},'目标方位')+'<label>实例 ID<input id="q-uid" value="'+esc(S.filter.uid||'')+'"></label><button id="apply">应用</button><button id="clear">清空条件</button></div></details>':'')+
  '<div class="dline viewtools"><button id="expand">整段回放</button><button id="worst">最差帧</button><button id="saveLink">复制定位链接</button>'+
  '<details><summary>图层</summary><div class="panel right">'+
  '<label><input id="full" type="checkbox" '+(S.full?'checked':'')+'>完整点云</label><label><input id="track" type="checkbox" '+(S.track!==false?'checked':'')+'>显示轨迹</label>'+select('origin',{relative:'相对轨迹',world:'位姿对齐'},S.align?'world':'relative','轨迹坐标')+
  select('ref',{'-1':'对比全部模型',...from(a.m.models.map(short))},S.ref,'差异对照模型')+
  (a.ds==='nuscenes'?select('layer',{off:'隐藏检测框',truth:'真值框及轨迹',boxes:'LitePT-S DetSeg',both:'真值与检测对照'},S.layer,'目标检测')+
   '<label>置信度<input type="number" id="score" min="0" max="1" step="0.05" value="'+S.threshold+'"></label><span>类别多选 · 留空显示全部</span><div class="classes">'+['car','truck','bus','pedestrian','bicycle','motorcycle','construction_vehicle','traffic_cone','barrier','trailer'].map(k=>'<label><input name="boxclass" type="checkbox" value="'+k+'" '+(S.classes.includes(k)?'checked':'')+'>'+k+'</label>').join('')+'</div>':'')+
  '</div></details></div>';
 if(S.filter.to==null&&$('q-to'))$('q-to').value='-1';
}
function recompute(choose=false,whole=false){
 const {a,range,tab,c}=S;
 S.ids=a.scope(range);
 if(!S.ids.length){msg('范围内没有可用帧，请重新选择。');return}
 const stats=S.stats=a.aggregate(S.ids);
 S.groups=a.grouped(S.ids,c);
 S.offset=0;
 S.severity=tab==='severity'?severitySummary(a,S.ids):null;
 const scenes=range.scenes||[];
 $('scene').value=scenes.length===1?scenes[0]:'';
 $('rangeButton').textContent=scenes.length>1?'已选 '+scenes.length+' 个场景':range.lo!=null||range.hi!=null?(range.lo??'首帧')+' – '+(range.hi??'末帧'):'场景与帧段';
 $('meta').textContent=fmt(S.ids.length)+' 帧 · '+fmt(stats.points)+' 有效点 · mIoU '+pc(stats.miou);
 filters();S.rows=['summary','groups','saved'].includes(tab)?[]:a.search(S.ids,{...S.filter,c,tab});
 if(whole){
  S.follow=null;S.id=-1;S.view=S.ids;S.current=null;setFrame(S.ids[0]);renderData();
 }else if(choose||!S.ids.includes(S.frame)){
  if(S.rows.length)pick(S.rows[0]);
  else{S.follow=null;S.id=-1;S.view=S.ids;S.current=null;setFrame(S.ids[0]);renderData()}
 }else renderData();
}
function renderData(){
 const {a,tab,rows,stats,groups,c,offset}=S,n=a.m.names;
 const head=(title,sub)=>'<div class="dline dwide"><h2>'+title+'</h2><span class="dsub">'+sub+'</span></div>';
 let html='';
 if(tab==='summary'){
  html=head('类别表现','按全部有效点累计交并集 · 准确率 '+pc(stats.accuracy))+grid(a,stats);
 }else if(tab==='groups'){
  html=head('分组统计 · '+n[c],'点击分组可查看对应原始统计')+select('dimension',{range:'距离',direction:'方位',height:'高度',density:'点云密度',speed:'目标速度',joint:'距离 × 密度',motionGrid:'距离 × 速度 × 密度',matrix:'混淆矩阵',frame:'逐帧'},S.dimension||'range','分析维度')+'<div id="groupTable"></div>';
 }else if(tab==='saved'){
  const items=snapshots();
  html=head('保存的案例','仅保存在当前浏览器')+table(['数据集','模型','场景','帧号','实例',''],items.map((v,i)=>[names[v.ds],esc(v.model),v.scene,v.focus,shortId(v.uid)||v.cls,button('saved',i,'打开')+button('remove',i,'移除')]));
 }else{
  const raw=rows.reduce((s,e)=>s+e.raw,0),sum=rows.reduce((s,e)=>s+e.err,0);
  const info={events:'按同场景、同类别、同实例合并重叠区间。帧段限定时仅计完整落在范围内的诊断片段。',common:'所有模型均将目标全部分为静态环境。按逐帧条件切分，默认水平距离 < 30 m，连续至少 3 帧。',motion:'连续低召回段（< 50%），先按行为与观察条件筛选，再按连续帧切段。轨迹与遮挡为复核线索。',severity:'交通参与者被判为环境。持续失效要求每帧 ≥ 10 点、过半错入环境且跨度 ≥ 0.5 秒。',raw:'原始诊断片段可能相互重叠，点数不能直接相加。'};
  html=head(tabs[tab]+' · '+fmt(rows.length)+' 条',tab==='events'?fmt(raw)+' 个原始片段 · '+fmt(sum)+' 个去重漏分点':(tab==='severity'?fmt(rows.filter(e=>e.sustained>=.5).length)+' 个持续失效片段':'点击案例定位最差帧'))+
   '<p class="dsub">'+info[tab]+'</p>';
  if(tab==='events'&&rows.length){
   const d=incidentSummary(a,S.ids,rows,c);
   html+='<details class="dscope"><summary>'+fmt(d.distinctTargets)+' 个目标 · 漏分覆盖 '+pc(d.coveragePct)+' · 查看统计依据</summary>'+
    '<p>该类共漏分 '+fmt(d.totalMissedInClass)+' 点，当前归并结果覆盖 '+fmt(d.missed)+' 点。复核条目减少 '+pc(d.reductionPct)+'。该比例只描述条目数量。</p>'+
    '<p>覆盖 '+d.affectedScenes+' / '+d.selectedScenes+' 个场景。最大单一实例贡献 '+pc(d.top1SharePct)+'，前五个实例合计贡献 '+pc(d.top5SharePct)+'。'+(d.selectedScenes===1?'只有一个场景或序列，无法估计场景间稳定性。':'同一实例的连续帧存在相关性，按场景与独立实例复核。')+'</p></details>';
  }
  if(tab==='severity'){
   const v=S.severity;
   html+='<details class="dscope" open><summary>所选帧段 · 全部交通参与者　'+fmt(v.lowRecall)+' 段低召回　/　'+fmt(v.sustained)+' 段持续失效</summary>'+
    '<p>'+gate+topGate+'</p><p>'+Object.entries(v.priorities).map(([k,n])=>k+' '+fmt(n)).join('　·　')+'</p>'+
    table(['持续错分专题','失效片段','不同实例','场景','错入环境','复核'],v.topics.slice(0,6).map((x,i)=>[x.name,fmt(x.events),x.ids,x.scenes,fmt(x.lost),button('topic',i,'定位代表帧')]))+
    '</details><h3>当前类别 · '+n[c]+'</h3>';
  }
  if(!rows.length)html+='<p>当前条件下无匹配记录。仍可在上方按原始帧查看真值和预测。</p>';
  else html+=table(['场景','帧段','目标','类型 / 证据','时长','错误点','最差帧','定位'],rows.slice(offset,offset+12).map((e,i)=>{
   const d=a.describe(e);return [d.scene,d.first+' – '+d.last,d.uid?'#'+shortId(d.uid):'整帧',d.rules.join(' · ')||(tab==='severity'?levels[e.priority]+' · '+esc(e.major):fmt(e.lost)+' 点错入环境'),d.duration_s.toFixed(2)+' s',fmt(d.errors),d.worst,button('row',offset+i,'查看')]}))+
   '<div class="dline pagination">'+button('page',Math.max(0,offset-12),'上一页')+ (offset+1)+'–'+Math.min(offset+12,rows.length)+' / '+fmt(rows.length)+button('page',offset+12<rows.length?offset+12:offset,'下一页')+'</div>';
 }
 $('results').innerHTML='<div class="dbox review">'+html+'</div>';
 if(tab==='groups')groupTable();lang();
}
function groupTable(){
 const {a,stats,groups,c}=S,d=S.dimension||'range',k=a.k,den=['1–5','6–10','11–20','21–50','51–100','101+'];
 let html='';
 if(d==='motionGrid'){
  const filter=S.gridFilters??{},g=joint(a.grouped(S.ids,c,filter));
  html='<p class="dsub">'+(filter.speed==='moving'?'运动目标 · ':'')+fmt(g.groups)+' 个非空组　'+fmt(g.observations)+' 次观测　'+fmt(g.small)+' 组不足 30 次</p>'+
   table([...g.fields,'样本提示'],g.data.map(r=>[...r.slice(0,5),pc(r[5]),pc(r[6]),fmt(r[7]),fmt(r[8]),r[3]<30?'不足 30':'—']));
 }else if(d==='frame'){
  const values=S.ids.map(i=>summary(a.frameMat(i),k).rows[c]);
  html='<p class="dsub">横轴为已选场景的逐帧顺序，点选任一位置跳转。无真值时留空。</p><canvas id="curve"></canvas>'+
   table(['场景','原始帧','真值点','漏分','误报','IoU','召回率'],S.ids.slice(S.offset,S.offset+20).map((i,j)=>{
    const m=values[j+S.offset];return [a.frames[i][0],button('frame',i,a.frames[i][1]),fmt(m.gt),fmt(m.fn),fmt(m.fp),pc(m.iou),pc(m.recall)]}))+
   button('page',Math.max(0,S.offset-20),'上一页')+button('page',S.offset+20<S.ids.length?S.offset+20:S.offset,'下一页');
  $('groupTable').innerHTML=html;
  const cv=$('curve');cv.width=Math.max(900,cv.clientWidth);cv.height=165;const cx=cv.getContext('2d');
  cx.fillStyle='#65828a';cx.font='12px sans-serif';
  [0,50,100].forEach(v=>cx.fillText(v+'%',0,149-v*1.33));
  values.forEach((v,i)=>{if(v.recall==null)return;cx.fillStyle=v.recall<50?'#cf774e':'#2a887f';cx.fillRect(44+i*(cv.width-48)/values.length,145-v.recall*1.33,Math.max(1,(cv.width-48)/values.length),3)});
  const pos=e=>Math.max(0,Math.min(values.length-1,Math.floor((e.offsetX*cv.width/cv.clientWidth-44)/(cv.width-48)*values.length)));
  cv.onclick=e=>{S.follow=null;S.id=-1;S.view=S.ids;S.current=null;setFrame(S.ids[pos(e)])};
  cv.onmousemove=e=>{const i=pos(e);cv.title=a.frames[S.ids[i]].slice(0,2).join(' / ')+' · '+pc(values[i].recall)};return;
 }else if(d==='matrix'){
  html='<p>真值行 → 预测列 · 错误点数，点击查看错分案例</p>'+table(['真值',...a.m.names],a.m.names.map((label,i)=>[label,...a.m.names.map((p,j)=>{
   const v=stats.matrix[i*k+j];return i===j?'—':'<button data-pair="'+i+','+j+'" title="'+label+' → '+p+' · '+fmt(v)+'" style="background:rgba(69,151,152,'+Math.log10(1+v)/10+')">'+fmt(v)+'</button>'})]),'matrix');
 }else if(d==='joint'){
  html=table(['全漏率',...den],a.m.groups.slice(0,7).map((b,i)=>[b+' m',...den.map((_,j)=>{const m=groups[i+'/'+j];return m?bar(m.missRate)+'<small>'+m.allMissed+' / '+m.observations+'</small>':'—'})]));
 }else{
  const rows=d==='speed'?bands.map((v,i)=>[bandName[i],groups['speed'+v]]):d==='density'?den.map(v=>[v+' 点',groups['density'+den.indexOf(v)]]):a.m.groups.map((v,i)=>[v,stats.grouped[i][c]]).slice(...({range:[0,7],direction:[7,11],height:[11,15]}[d]));
  html=table(['分组','真值点','漏分点','召回率','IoU','实例观测','全漏率'],rows.map(([key,m])=>[key,fmt(m?.gt),fmt(m?.fn),bar(m?.recall),pc(m?.iou),fmt(m?.observations),pc(m?.missRate)]));
 }
 $('groupTable').innerHTML=html;
}
async function change(ds,mi,settings={}){
 const token=++epoch;stop();serial++;msg('正在读取 '+names[ds]+' 的归档与逐帧指标…');
 if(ds==='waymo'){
  const data=await get('./app/waymo.json');if(epoch!==token)return;
  S.a=null;S.ds=ds;$('workspace').hidden=true;$('way').hidden=false;
  $('toolbar').querySelectorAll('button,select:not(#dataset)').forEach(el=>el.hidden=true);
  const update=k=>{
   const v=data[k].models;
   $('way').innerHTML='<div class="dline dwide"><h2>Waymo · 已公开的模型评测</h2><a href="#scan/waymo-play" class="daction dprimary">Waymo 点云回放</a><a href="#scan/waymo" class="daction">导入本机全量归档</a></div><p>此处只提供公开的汇总。完整回放和逐点标注保留在配对设备上。</p>'+select('wayscope',Object.fromEntries(Object.entries(data).map(([k,t])=>[k,t.zh])),k,'评估范围')+table(['类别',...Object.keys(v)],['mIoU',...Object.keys(v.Baseline.per_class)].map(name=>[name,...Object.values(v).map(x=>bar(name==='mIoU'?x.miou:x.per_class[name]))]));
   summaryAgent($('way'),data[k]);
   $('wayscope').onchange=e=>update(e.target.value);lang();
  };
  update('all');msg();return;
 }
 try{
  const a=S.a?.ds===ds&&(mi==null||S.a.mi===mi)?S.a:await load(ds,mi,v=>{if(epoch===token)msg(v)});
  if(epoch!==token)return;
  const c=a.m.names.indexOf(settings.cls||(ds==='nuscenes'?'pedestrian':'person'));
  if(c<0)throw Error('当前归档没有此类别');
  Object.assign(S,{a,ds,c,follow:null,gridFilters:{},range:settings.range||{},filter:settings.filter||{},id:-1,tab:Object.hasOwn(tabs,settings.tab)?settings.tab:'events',frame:0,current:null,ref:-1,dimension:settings.dimension||'range'});
  if(S.tab==='common'&&!settings.filter)S.filter={far:30,minFrames:3};
  if(ds!=='nuscenes')S.layer='off';
  suggestions=settings.prompts||null;setup();msg();
  const f=a.frames.findIndex(t=>t[0]===settings.scene&&t[1]===settings.focus);
  const id=settings.uid==null?-1:a.obj.uids.indexOf(String(settings.uid));
  if(f>=0&&(settings.uid==null||a.at(f,c,id))){
   S.frame=f;S.id=id;
   const lo=settings.lo??settings.focus-3,hi=settings.hi??settings.focus+3;
   S.view=a.frames.map((v,i)=>v[0]===settings.scene&&v[1]>=lo&&v[1]<=hi?i:-1).filter(i=>i>=0);
   if(!S.view.includes(f))S.view=[f];
   recompute(false);setFrame(f);
  }else{
   recompute(true);
   if(settings.uid!=null)msg('无法在所选帧复原该实例，已显示当前检索结果。');
  }
  if(token!==epoch)return;
  intro();
 }catch(e){if(token===epoch){msg('归档加载失败，请重试。'+e.message);$('dataset').value=S.ds}throw e}
}
function intro(){
 if(!S.a)return;
 const {a,c,id,frame:f}=S,r=a.one(f,c,id);
 const list=$('dvturn');
 if($('dvsend').disabled)return;
 list.dataset.key=[S.ds,a.mi,f,id,c].join('/');
 list.replaceChildren();
 const p=document.createElement('div');p.className='dbasis';p.textContent=names[a.ds]+' / '+r.scene+' / '+r.frame+'　·　'+short(a.model);
 const v=document.createElement('p');v.textContent=r.absent?'当前帧未观测到此目标。':(id>=0?'实例 '+shortId(r.uid):'整帧 '+r.category)+' 有 '+fmt(r.gt)+' 个真值点，命中 '+fmt(r.tp)+' 个。'+(r.fn?'漏分点的主要去向为 '+r.predictions.filter(x=>x[0]!==r.category).slice(0,4).map(x=>x[0]+' × '+x[1]).join('、')+'。':'');
 list.append(p,v);
 if(id>=0&&!r.absent){
  list.insertAdjacentHTML('beforeend',table(['模型','命中','召回率'],a.m.models.map((m,i)=>{const t=a.one(f,c,id,i);return [button('modelidx',i,short(m)),t.tp+'/'+t.gt,pc(t.recall)]})));
 }
 list.insertAdjacentHTML('beforeend','<p class="dsub">以上为打开时的归档数据。提问时自动锁定当前画面。</p>');
 lang();
}
function goto(page,key=''){
 const dest=page==='scan'?'scan':page==='explore'?'workbench/seg':page==='studio'?(key?'review/'+key:'workbench'):page==='report'?'reports'+(key?'/'+key:''):'home';
 if(location.hash==='#'+dest)route();else location.hash=dest;
}
async function route(){
 const args=location.hash.slice(1).split('/'),section=args[0];
 if(['top','case','analysis','review-material'].includes(section)){location.replace('./classic.html'+location.hash);return}
 if(!section||section==='home'){epoch++;msg();show('home');home();return}
 if(section==='scan'){
  const token=++epoch;serial++;msg();show('scan');
  const {workbench}=await import('./scan.js?v=122452');
  if(token!==epoch)return;
  scanView??=workbench($('dvscan'),lang);
  const pending=scanRequest;scanRequest=null;
  await scanView.open(args[1],pending);
  return;
 }
 const item=quick.find(i=>i.key===args[1]||i.key===args[2]);
 let settings;
 if(item){
  const n=Number(args[2]);
  settings={...item,focus:n>=item.lo&&n<=item.hi?n:item.focus,tab:item.key==='compare'?'common':item.key==='dedup'?'events':item.key==='impact'?'severity':'motion'};
 }
 if(section==='workbench'&&['seg','joint','fusion','boxes','track','occ','future','qa'].includes(args[1])){
  epoch++;serial++;msg();show('explore');await explore(args[1],lang);return;
 }
 if(section==='examples'){show('home');home();$('dvcases').scrollIntoView();return}
 if(section==='inspect'){
  const p=new URLSearchParams(args[1]);
  settings={ds:p.get('d'),cls:p.get('c'),uid:p.get('u')||null,scene:p.get('s'),focus:+p.get('f'),mi:+p.get('m'),lo:+p.get('l'),hi:+p.get('h')};
  if(!['nuscenes','semantickitti'].includes(settings.ds))settings=null;
 }
 show('studio');
 if(settings)await change(settings.ds,settings.mi,settings);
 else if(['waymo','waymoEval'].includes(args[1]))await change('waymo');
 else if(args[1]==='sk'){
  await change('semantickitti',undefined,{scene:'08',focus:0,lo:0,hi:4070,tab:'summary',cls:'car'});
  $('paint').value=S.mode='gt';legend();
 }
 else if(args[1]==='audit'||args[1]==='nu')await change(args[1]==='audit'?'semantickitti':'nuscenes');
 else if(visible==='studio'&&S.ds==='waymo'&&['report','reports'].includes(section)){
  msg('Waymo 公开页只提供汇总问答和评估表，完整报告需在配对工作台生成。');return;
 }else if(!S.a)await change('nuscenes');
 if(['report','reports'].includes(section)&&S.a){
  stop();show('report');
  await report({...S,full:S.full&&!qualityIssue},lang);
 }else drawFrame();
}
function share(){
 const v=context(),p=new URLSearchParams({d:v.ds,c:v.cls,u:v.uid||'',s:v.scene,f:v.focus,m:v.mi,l:v.lo,h:v.hi});
 const link=location.href.split('#')[0]+'#inspect/'+p;
 navigator.clipboard.writeText(link).then(()=>{msg('定位链接已复制');setTimeout(()=>msg(),1900)}).catch(()=>prompt('复制链接',link));
}
function searchFilters(){
 const q={};for(const e of root.querySelectorAll('[id^=q-]')){
  const k=e.id.slice(2);
  if(e.value!==''&&e.value!=='-1')q[k]=['order','behavior','uid','speed','direction'].includes(k)?e.value:Number(e.value);
 }
 if((q.near||0)>=(q.far??Infinity)||(q.points||1)>(q.maxPoints??Infinity)){msg('筛选上下界无交集，请调整条件。');return}
 S.filter=q;suggestions=null;prompts();msg();recompute(true);
}
const toggle=i=>{S.follow=null;S.id=-1;S.c=+i;S.filter={};S.view=S.ids;S.current=null;recompute(false);setFrame(S.frame)};
$('dataset').onchange=e=>change(e.target.value);
$('model').onchange=e=>change(S.ds,+e.target.value,{...context(),filter:S.filter,range:S.range,dimension:S.dimension});
$('category').onchange=e=>{suggestions=null;prompts();S.c=+e.target.value;recompute(true)};
$('scene').onchange=e=>{suggestions=null;prompts();S.range={scenes:e.target.value?[e.target.value]:[]};recompute(true,true)};
$('rangeButton').onclick=()=>{
 const r=S.range;$('lo').value=r.lo??'';$('hi').value=r.hi??'';
 for(const e of $('sceneGrid').querySelectorAll('input'))e.checked=!r.scenes?.length||r.scenes.includes(e.value);
 $('rangeBox').returnValue='';$('rangeBox').showModal();
};
$('rangeBox').querySelector('form').onsubmit=e=>{
 if(e.submitter?.value==='cancel')return;
 e.preventDefault();
 const scenes=Array.from($('sceneGrid').querySelectorAll(':checked'),x=>x.value);
 const r={scenes:scenes.length===S.a.m.scenes.length?[]:scenes,lo:$('lo').value===''?null:+$('lo').value,hi:$('hi').value===''?null:+$('hi').value};
 $('rangeBox').close();
 if(!scenes.length||!S.a.scope(r).length){msg('所选范围没有有效帧，保留原范围。');return}
 msg();S.range=r;recompute(true,true);
};
for(const key of ['allScenes','noScenes'])$(key).onclick=()=>{for(const e of $('sceneGrid').querySelectorAll('input'))e.checked=key==='allScenes'};
$('bookmark').onclick=()=>{
 const item={...context(),model:short(S.a.model)};
 const all=snapshots().filter(v=>JSON.stringify(v)!==JSON.stringify(item));all.unshift(item);
 localStorage.daCases=JSON.stringify(all.slice(0,500));msg('已保存到这台设备的案例库');setTimeout(()=>msg(),2300);
 if(S.tab==='saved')renderData();
};
$('layout').onclick=()=>{
 const body=root.querySelector('.dbody');const mode=(Number(body.dataset.layout||0)+1)%3;
 body.dataset.layout=mode;$('layout').textContent=['并排','上下','专注视图'][mode];drawFrame();
};
$('lang').onclick=()=>{en=!en;localStorage.daLang=en?'en':'zh';prompts();lang()};
$('dvrange').oninput=e=>setFrame(S.view[+e.target.value]);
function comparison(){
 const el=$('cmp');el.hidden=true;
 if(S.mode!=='changed'||!S.cloud||running)return;
 const values=frameComparison(S.a,S.frame,S.cloud,S.c,S.ref);
 if(!values){el.hidden=false;el.textContent='等待完整点云，预览包不参与整帧逐点统计。';return}
 el.hidden=false;
 el.innerHTML='<h2>全帧对应点对比</h2><p class="dsub">参考预测 → '+esc(short(S.a.model))+'　·　仅统计真值有效的对应点。预测类别改变但仍错的点计入两者均错。</p>'+
  (values.length?table(['参考模型','由错转对','由对转错','两者均错','两者均对','当前类命中变化'],values.map(v=>[short(v.reference),fmt(v.repaired),fmt(v.regressed),fmt(v.remainWrong),fmt(v.bothCorrect),v.referenceTP+' → '+v.selectedTP])):'请选择另一组参考模型。');
}
function legend(){
 comparison();
 const node=$('colorLegend'),diff=!S.follow&&S.mode==='diff',semantic=['gt','pred'].includes(S.mode);
 node.parentNode.querySelectorAll(':scope > span:not(#pointCount,#colorLegend)').forEach(v=>v.hidden=!diff);
 const follow=S.follow?.get(S.frame);
 if(follow){node.textContent=follow.id<0?'当前帧无符合条件的实例':'最近目标 #'+shortId(S.a.obj.uids[follow.id])+' · '+follow.distance.toFixed(2)+' m · 切换着色退出';node.style.color=follow.color||'';return}
 node.style.color='';
 node.innerHTML=semantic?S.a.m.names.map((n,i)=>'<span><i class="dspot" style="background:'+colors[i]+'"></i>'+esc(n)+'</span>').join(' '):
 S.mode==='changed'?'绿色 · 当前正确　橙色 · 当前错误　仅高亮模型分歧点':S.mode==='all'?'橙色 · 全帧错点　灰色 · 其余点':'<i class="dspot"></i>漏分';
}
$('paint').onchange=e=>{S.follow=null;S.mode=e.target.value;legend();drawFrame()};
$('rectpick').onclick=e=>{
 stop();cam.select=!cam.select;cam.box=null;$('rectinfo').hidden=true;e.currentTarget.setAttribute('aria-pressed',String(cam.select));drawFrame();
};
root.addEventListener('change',e=>{
 const el=e.target,k=el.id;
 if(k.startsWith('q-')&&el.tagName==='SELECT')searchFilters();
 if(k==='dimension'){S.gridFilters={};S.dimension=el.value;S.offset=0;groupTable();lang()}
 if(k==='track'){S.track=el.checked;drawFrame()}
 if(k==='origin'){S.align=el.value==='world';S.track=true;$('track').checked=true;drawFrame()}
 if(k==='full'){S.full=el.checked;qualityIssue=false;setFrame(S.frame)}
 if(k==='layer'){S.layer=el.value;setFrame(S.frame)}
 if(k==='score'){S.threshold=Math.min(1,Math.max(0,+el.value));drawFrame()}
 if(k==='ref'){S.ref=+el.value;$('paint').value=S.mode='changed';legend();drawFrame()}
 if(el.name==='boxclass'){S.classes=Array.from(root.querySelectorAll('[name=boxclass]:checked'),b=>b.value);drawFrame()}
});
function jump(d){
 const {a,view,frame:f}=S;
 if(d==='prev'||d==='next')return setFrame(view[view.indexOf(f)+(d==='next'?1:-1)]);
 if(d==='play'){if(running){stop();comparison();return}running=true;root.querySelector('[data-do=play]').innerHTML=icon('pause');if(f===view.at(-1))setFrame(view[0],false).then(tick);else tick()}
 if(d==='focus'){cam.focus=!cam.focus;cam.px=cam.py=0;cam.zoom=1;root.querySelector('[data-do=focus]').setAttribute('aria-pressed',cam.focus);drawFrame()}
 if(d==='reset'){cam.box=null;cam.select=false;$('rectpick').setAttribute('aria-pressed','false');$('rectinfo').hidden=true;Object.assign(cam,camera());root.querySelector('[data-do=focus]').setAttribute('aria-pressed',false);drawFrame()}
 if(d==='theme')theme(root.dataset.mode==='light'?'graphite':'light');
}
function worst(){
 const {a,view,c,id}=S;
 const scores=view.map(f=>[f,a.one(f,c,id)]).filter(x=>x[1].gt).sort((x,y)=>x[1].tp/x[1].gt-y[1].tp/y[1].gt||y[1].fn-x[1].fn||x[0]-y[0]);
 if(scores.length)return setFrame(scores[0][0]);
}
root.addEventListener('click',async e=>{
 const b=e.target.closest('button');if(!b)return;
 const d=b.dataset,k=b.id;
 if(d.nav){goto(d.nav);return}
 if(d.open||d.show){goto(d.open?'studio':'report',d.open||d.show);return}
 if(d.filter!=null)home(+d.filter);
 if(d.do)jump(d.do);
 if(d.proj!=null){cam.top=d.proj==='1';cam.yaw=cam.top?0:.23;root.querySelectorAll('[data-proj]').forEach(t=>t.setAttribute('aria-pressed',t===b));drawFrame()}
 if(d.tab){stop();suggestions=null;prompts();S.tab=d.tab;S.filter=d.tab==='common'?{far:30,minFrames:3}:{};recompute(false)}
 if(d.modelidx!=null)await change(S.ds,+d.modelidx,{...context(),filter:S.filter,range:S.range});
 if(d.frame!=null){if(S.tab==='groups'){S.id=-1;S.current=null;S.view=S.ids}if(visible==='report'){show('studio');history.pushState(null,'','#workbench')}setFrame(+d.frame)}
 if(d.topic!=null){const r=S.severity.topics[+d.topic].example;S.filter={};S.c=r.c;$('category').value=r.c;recompute(false);pick(r);intro();$('current').scrollIntoView({block:'start'})}
 if(d.row!=null){pick(S.rows[+d.row]);intro();$('current').scrollIntoView({block:'start'})}
 if(d.page!=null){S.offset=+d.page;renderData()}
 if(d.saved!=null){const v=snapshots()[+d.saved];await change(v.ds,v.mi,v)}
 if(d.remove!=null){const items=snapshots();items.splice(+d.remove,1);localStorage.daCases=JSON.stringify(items);renderData()}
 if(d.pair!=null){const [c,to]=d.pair.split(',').map(Number);S.tab='raw';S.c=c;$('category').value=c;S.filter={to,rule:3};recompute(true)}
 if(d.category!=null){toggle(+d.category);scanScene()}
 if(k==='apply')searchFilters();
 if(k==='clear'){S.filter={};recompute(true)}
 if(k==='expand'){S.follow=null;S.id=-1;S.view=S.ids;S.current=null;setFrame(S.frame)}
 if(k==='worst')worst();
 if(k==='saveLink')share();
});
document.addEventListener('click',e=>root.querySelectorAll('details[open]').forEach(node=>{if(!node.closest('#dvscan')&&!node.contains(e.target))node.open=false}));
document.addEventListener('keydown',e=>{
 if(visible!=='studio'||!S.a||$('rangeBox').open||e.target.closest('input,textarea,button,select'))return;
 if(['ArrowLeft','ArrowRight',' '].includes(e.key)){e.preventDefault();jump({' ':'play',ArrowLeft:'prev',ArrowRight:'next'}[e.key])}
});
agent(S,{goScan,change,pick,recompute,stop,setFrame,context,goto,worst,paint:mode=>{S.follow=null;$('paint').value=S.mode=mode;legend();drawFrame()},ready:()=>lastFetch,language:()=>en?'English':'中文'});
window.onhashchange=()=>route().catch(e=>msg(e.message));
theme(localStorage.daMode||'light');
home();
landing().catch(()=>msg('首页点云未能载入，仍可打开工作台。'));
checkService();
route().catch(e=>msg(e.message));
const area=root.querySelector('.dbody'),grip=document.createElement('div');grip.className='grip';area.append(grip);
grip.onpointerdown=e=>grip.setPointerCapture(e.pointerId);
grip.onpointermove=e=>{
 if(!grip.hasPointerCapture(e.pointerId))return;
 const b=area.getBoundingClientRect();area.style.setProperty('--split',Math.min(100-(35000/b.width),Math.max(44,100*(e.clientX-b.left)/b.width))+'%');
};
