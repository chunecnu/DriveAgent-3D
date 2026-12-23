import {esc,table} from './report.js?v=122306';
import {names,fmt,short,pc} from './archive.js?v=122306';
import {camera} from './cloud.js?v=122306';
import {overview,slices,temporal,sampling,compareCharts,scopeText,block,lists,hint} from './scan-charts.js?v=122306';
import {download,paintProof,insight} from './scan-view.js?v=122306';
import {equivalents} from './scan-compare.js?v=122306';

function configText(s){
 const {range:r,filters:q}=s.scope;
 return '<p>'+esc(s.model)+' · '+esc(s.revision.slice(0,12))+'<br>'+scopeText(s)+'</p>'+hint('场景　'+esc(r.scenes?.length?r.scenes.join(' / '):'全部')+
  '　·　实例条件　'+esc(Object.keys(q).length?Object.entries(q).map(([k,v])=>k+' = '+v).join('，'):'不限'))+
  hint('行为与遮挡根据观测推断。不同速度档按类别划分，单位 m/s，行人 0.3 / 1 / 2 / 4，自行车与骑车人 0.5 / 2 / 5 / 8，其他交通参与者 0.5 / 3 / 10 / 20。未关联的点仅计入全帧统计。'+
  (s.dataset==='waymo'?'此报告使用本机数据，轨迹编号为估计关联，请勿公开分享。':''));
}
function across(res){
 return block('各库失效筛查',table(['验证集','归并前','归并后','低召回','持续错入环境','全漏片段'],res.rows.map(s=>[names[s.dataset],s.incidents.rawCount,s.incidents.count,s.risk.low,s.risk.sustained,s.complete.count]))+
 hint('此表为每库当前归档全类别的独立统计。上方共同类别分析另按关联实例计数。不同数据集、不同模型的事件不合并为同一个目标。'))+
 block('复现范围',table(['数据集','验证归档','场景','帧数','评测类别','版本'],res.rows.map(s=>[names[s.dataset],esc(s.model),s.scenes,fmt(s.frames),s.classes.length,esc(s.revision.slice(0,12))]))+
 hint('低召回片段要求逐帧召回不高于 50%。持续失效还要求连续至少 0.5 秒，每帧至少 10 个真值点且过半错入环境。'+(res.rows.some(s=>s.local)?'本报告含本机归档统计，请保存在自己的设备。':'')));
}
function frozen(node){
 const copy=node.cloneNode(true);
 copy.querySelectorAll('.snote').forEach(p=>p.textContent=p.textContent.replace('点击任意有样本的格子进入单库复核。','').replace('点击有样本的格子复核原始证据。','').replace('，点击查看该方向最集中的一帧','').replace('点击行为按逐帧条件重新筛查。','').replace('可在顶部切换类别。',''));
 copy.querySelectorAll('button').forEach(b=>{
  const span=document.createElement('span');span.className=b.className;span.style.cssText=b.style.cssText;span.append(...b.childNodes);b.replaceWith(span);
 });
 return copy.innerHTML;
}
export async function makeReport(body,s,res,call,pack,current,active){
 const isMulti=!!res;
 const sectionNames=isMulti?['跨库对照','采样分层','各库失效与复现']:['优先排查','错误分布',...(s.sampling?['采样分析']:[]),'时序与动态','点云证据','复现条件'];
 const base=isMulti?'DriveAgent-'+res.cls+'-comparison':'DriveAgent-'+s.dataset+'-evaluation';
 const title=isMulti?equivalents[res.cls]+' · 跨库采样与失效分析':names[s.dataset]+' · '+short(s.model);
 const targets=[];
 if(!isMulti){
  const used=new Set();
  if(active){targets.push(['active',0]);used.add(active.case.scene+'/'+active.current.frame)}
  for(const k of ['sustained','events','common','recovery','joint','pairs','frames','any','raw']){
   const i=s.examples[k].findIndex(e=>!used.has(e.scene+'/'+e.worst));
   if(i<0)continue;
   const d=s.examples[k][i];
   targets.push([k,i]);used.add(d.scene+'/'+d.worst);if(targets.length===4)break;
  }
 }
 const contents=isMulti?[compareCharts(res),'',across(res)]:
  [overview(s),slices(s),...(s.sampling?[sampling(s)]:[]),temporal(s),'<div id="splates">'+(targets.length?'':'当前没有可定位的失效证据。')+'</div>',block('统计范围',configText(s))];
 if(isMulti){
  const split=contents[0].indexOf('<section class="sblock ',contents[0].indexOf('</section>'));
  if(split>0){contents[1]=contents[0].slice(split);contents[0]=contents[0].slice(0,split)}
 }
 body.innerHTML='<div class="srow srtools"><b>图文报告</b><small id="sbuilding">正在提取证据…</small><span class="spush"></span>'+
  '<button data-save="compare" '+(isMulti?'':'hidden')+'>JSON</button>'+
  '<button id="shtml" disabled>下载 HTML</button><button id="spdf" disabled>打印 / PDF</button></div>'+
  '<article id="sprint"><div class="sbrand">'+document.querySelector('.dlogo').innerHTML+'</div>'+
  '<h1>'+esc(title)+'</h1><nav id="scontents">'+sectionNames.map((n,i)=>'<a href="#chapter'+i+'">0'+(i+1)+'　'+n+'</a>').join('')+'</nav>'+
  contents.map((html,i)=>'<section id="chapter'+i+'" class="schapter">'+html+'<footer><a href="#scontents">返回目录 ↑</a></footer></section>').join('')+'</article>';
 const paper=body.querySelector('#sprint');
 paper.onclick=e=>{
  const a=e.target.closest('a');
  if(a){e.preventDefault();paper.querySelector(a.getAttribute('href')).scrollIntoView()}
 };
 // A report is an immutable snapshot. Do not allow a click to change its selection.
 for(const b of paper.querySelectorAll('button'))b.disabled=true;
 for(const [k,i] of targets){
  const ev=k==='active'?active:await call({kind:'frame',list:k,index:i});
  if(!current())return;
  const d=ev.case,fig=document.createElement('figure');
  fig.className='splate';
  fig.innerHTML='<canvas></canvas><div><h3>'+(lists[k]||'当前复核帧')+' · '+esc(d.category)+'</h3>'+
   hint(esc(d.scene)+'　/　'+ev.current.frame+' 帧　'+esc(d.uid?'#'+d.uid:'整帧'))+
   '<p>'+insight(ev)+'</p>'+hint('帧段 '+d.first+'–'+d.last+'　·　橙色漏分，绿色命中，灰色背景。')+'<small></small></div>';
  paper.querySelector('#splates').append(fig);
  const canvas=fig.querySelector('canvas');
  try{
   const proof=await paintProof(canvas,ev,pack,{...camera(),focus:ev.id>=0},'diff');
   if(!current())return;
   const img=new Image();img.alt=d.category+' '+d.scene+' '+ev.current.frame;img.src=canvas.toDataURL('image/png');
   await img.decode();canvas.replaceWith(img);fig.querySelector('small').textContent=proof.quality;
  }catch(e){canvas.replaceWith(e.message||'未能加载点云图像。')}
 }
 if(!current())return;
 const loaded=paper.querySelectorAll('img').length;
 body.querySelector('#sbuilding').textContent=isMulti?'各库按共同分层对照':('已加载 '+loaded+' / '+targets.length+' 张点云证据图');
 const save=body.querySelector('#shtml'),pdf=body.querySelector('#spdf');
 pdf.disabled=save.disabled=false;pdf.onclick=()=>window.print();
 save.onclick=()=>{
  const styles=Array.from(document.styleSheets).filter(sheet=>sheet.href?.startsWith(location.origin+'/')).map(sheet=>Array.from(sheet.cssRules,r=>r.cssText).join('\n')).join('\n');
  const output='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+styles+'</style><div id="da-study-23"><div id="dvscan"><article id="sprint">'+frozen(paper)+'</article></div></div></html>';
  download(base+'.html',new Blob([output],{type:'text/html;charset=utf-8'}));
 };
}
