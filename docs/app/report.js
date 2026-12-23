import {pc,pct,short,fmt,names,tagName} from './archive.js?v=122305';
import {incidentSummary,evidenceSummary,levels} from './analysis.js?v=122305';
import {points,draw,camera} from './cloud.js?v=122305';
export const esc=s=>String(s??'').replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
export const button=(key,v,str)=>'<button class="link" data-'+key+'="'+esc(v)+'">'+esc(str)+'</button>';
export const table=(headers,rows,mode='')=>'<div class="scroll"><table class="'+mode+'"><thead><tr>'+headers.map(v=>'<th>'+esc(v)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
export const bar=v=>v==null?'—':'<span class="measure"><i style="width:'+Math.min(100,v)+'%"></i><b>'+pc(v)+'</b></span>';
export const grid=(a,stats)=>table(['类别','真值点','漏分','误报','IoU','精确率','召回率'],stats.rows.map((r,i)=>[button('category',i,a.m.names[i]),fmt(r.gt),fmt(r.fn),fmt(r.fp),bar(r.iou),pc(r.precision),pc(r.recall)]));
function download(filename,blob){
 const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
}
function formatCSV(rows){
 const cols=Object.keys(rows[0]||{}),cell=x=>'"'+String(x??'').replaceAll('"','""')+'"';
 return '\ufeff'+cols.join(',')+'\n'+rows.map(r=>cols.map(k=>cell(r[k])).join(',')).join('\n');
}
const detail=(a,v)=>{
 if(v.absent)return '未关联到此实例';
 return '命中 '+fmt(v.tp)+' / '+fmt(v.gt)+' 点'+(v.fn?'。误分为 '+v.predictions.filter(x=>x[0]!==v.category).slice(0,4).map(x=>x[0]+' × '+x[1]).join('、'):'');
};
const styles='body{margin:0;background:#fff;color:#18343b;font:15px/1.7 Arial,"Noto Sans CJK SC",sans-serif}article{max-width:1080px;margin:auto;padding:20px}a{color:#166b65;text-decoration:none}nav{display:flex;gap:22px}h2{border-bottom:1px solid #d0dfe0;padding-bottom:6px}table{width:100%;border-collapse:collapse;font-size:13px}td,th{text-align:left;border-bottom:1px solid #d7e1e3;padding:6px}.plates{display:flex;gap:8px}figure{margin:0;flex:1}img{width:100%}button{color:inherit;border:0;background:none}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}.measure i{display:block;background:#298977;height:4px}footer{border-top:1px solid #dae6e5;margin-top:20px;text-align:right}';
let seq=0;
export async function report(S,lang){
 const token=++seq,{a,c,id,frame:f,view,stats,rows}=S;
 const v=a.one(f,c,id),title=names[a.ds]+' · '+short(a.model),category=a.m.names[c],current=a.frames[f];
 const evidence=view.map(i=>({f:i,v:a.one(i,c,id)})),observed=evidence.filter(x=>x.v.gt);
 const sorted=[...observed].sort((x,y)=>x.v.tp/x.v.gt-y.v.tp/y.v.gt||y.v.fn-x.v.fn||x.f-y.f);
 const peak=sorted[0],total=observed.reduce((s,x)=>s+x.v.gt,0),hit=observed.reduce((s,x)=>s+x.v.tp,0);
 const wrong={};
 for(const {v} of observed)for(const [k,n] of v.predictions)if(k!==category)wrong[k]=(wrong[k]||0)+n;
 const top=Object.entries(wrong).sort((x,y)=>y[1]-x[1])[0];
 const mistaken=top&&a.actors.has(c)&&!a.actors.has(a.m.names.indexOf(top[0]));
 const insight=!peak?'当前窗口没有该目标的真值点，不能计算召回率。':!top?'有真值的观测均命中，当前窗口没有漏分证据。':
  '本段 '+fmt(total-hit)+' 个漏分点中，'+fmt(top[1])+' 个被判为 '+top[0]+'（'+pc(pct(top[1],total-hit))+'）。'+
  (mistaken?'该错误把交通参与者归入环境类别，可能削弱下游对障碍物的语义判断。单凭分割无法判定检测或规划同时失效。':'应同时检查目标完整性及相似类别的边界，区分局部混淆与整目标漏分。');
 const seqFocus=peak?.f??f;
 const active=[...new Set([view[0],seqFocus,f,view.at(-1)])];
 const targets=active.length===4?[view[0],seqFocus,view.at(-1)]:active;
 const byDistance=stats.grouped.slice(0,7).map((r,i)=>({...r[c],label:a.m.groups[i]}));
 const valid=byDistance.filter(r=>r.gt>0).sort((x,y)=>x.recall-y.recall);
 const worst=valid[0],volume=valid.slice().sort((x,y)=>y.fn-x.fn)[0];
 const bins=['1–5','6–10','11–20','21–50','51–100','101+'].map((b,i)=>[b,S.groups['density'+i]]).filter(([,x])=>x);
 const scope=S.range.scenes?.length?S.range.scenes.join('、'):'全部可用场景';
 const tags=observed.flatMap(({v})=>v.behavior||[]);
 const near=observed.findIndex(x=>x.f===seqFocus);
 const before=observed[near-1],after=observed[near+1];
 const isolated=before&&after&&a.continuous(before.f,seqFocus)&&a.continuous(seqFocus,after.f)&&before.v.recall>=80&&after.v.recall>=80&&peak.v.recall<50;
 let reason=isolated?'前后两帧召回率均达到 80%，错误集中在一次观测。优先复查该帧的类别跳变及轮廓变化。':
  peak&&peak.v.gt<=10?'最差帧只有 '+peak.v.gt+' 个真值点，单点就会改变 '+pc(100/peak.v.gt)+' 的召回结果。建议在相近距离对比不同点数的观测，避免仅凭这一帧推断距离效应。':
  peak&&peak.v.fn?'最差帧存在 '+fmt(peak.v.gt)+' 个真值点。先核对是否集中错到单一类别，再对照同一目标相邻帧的可见点数和空间分布。':'当前不支持推断失效成因。';
 if(tags.includes('occlusion'))reason+=' 轨迹中出现疑似车辆遮挡线索，需结合视线和点数变化复核。';
 const section=(i,label,content)=>'<section id="sec'+i+'"><h2>'+label+'</h2>'+content+'<footer><a href="#toc">返回目录 ↑</a></footer></section>';
 const sections=['案例判断','关键帧证据','分组与混淆','复核清单','复现条件'];
 const facts=peak?'<h1>'+esc(category)+' · '+(top?'最差帧漏分 '+fmt(peak.v.fn)+' 个点':'窗口内未见漏分')+'</h1>':'<h1>'+esc(category)+' · 无有效目标观测</h1>';
 const caseInfo=current[0]+' / '+current[1]+' · '+(id<0?'整帧类别':'实例 '+a.obj.uids[id]);
 const totals=S.tab==='events'?incidentSummary(a,S.ids,rows,c):null;
 const impact=S.tab==='severity'&&S.severity?evidenceSummary(a,S.severity):null;
 const review=totals?'<p>归并前 '+fmt(totals.raw)+' 条，合并后 '+fmt(totals.events)+' 个事件，涉及 '+fmt(totals.distinctTargets)+' 个目标。覆盖漏分点 '+fmt(totals.missed)+' / '+fmt(totals.totalMissedInClass)+'（'+pc(totals.coveragePct)+'）。</p>'+
  '<p>前五个目标贡献 '+pc(totals.top5SharePct)+' 的已选漏分点。'+(totals.selectedScenes===1?'仅有一个场景或序列，不能外推跨场景表现。':'同一目标的相邻帧并不独立，应按实例和场景复核。')+'</p>':
  impact?'<h3>全部交通参与者 · 错入环境</h3><p>所选帧段有 '+fmt(impact.lowRecall)+' 个低召回片段，其中 '+fmt(impact.sustained)+' 个满足持续失效门槛。'+impact.thresholds+impact.highest+'</p>'+
  table(['专题','片段','目标','场景','代表场景与帧'],impact.topics.map(v=>[v.name,fmt(v.events),fmt(v.ids),fmt(v.scenes),v.example.scene+' / '+v.example.worst])):'';
 const list=rows.slice(0,8).map(e=>a.describe(e));
 const outputs=document.getElementById('exports');
 outputs.innerHTML='<button class="daction" data-nav="studio">返回工作台</button><h2>诊断报告</h2><select id="exportScope"><option value="window">当前回放明细</option><option value="filter">当前检索全部记录</option><option value="frames">选定范围逐帧</option></select>'+['CSV','JSON','HTML','PDF'].map(k=>'<button class="daction" id="save'+k+'">'+(k==='PDF'?'打印 / PDF':k)+'</button>').join('');
 const paper=document.getElementById('paper');
 paper.innerHTML='<article class="dbox review"><div class="brand"><svg viewBox="0 0 30 30" width="25" height="25" style="vertical-align:middle;margin-right:8px"><rect width="30" height="30" rx="5" fill="#14363c"/><path d="M6 11l4-2v11l-4 2zM13 7l4-2v18l-4 2zM20 10l4-2v11l-4 2z" fill="white"/></svg>DriveAgent-3D</div><p class="dsub">'+title+'　 /　'+caseInfo+'</p>'+facts+
  '<nav id="toc">'+sections.map((v,i)=>'<a href="#sec'+i+'">'+(i+1)+'　'+v+'</a>').join('')+'</nav>'+
  section(0,sections[0],'<p>'+insight+'</p><p>'+reason+'</p><p>回放中 '+fmt(observed.length)+' 帧有真值，按点累计召回率 '+pc(pct(hit,total))+'。'+(peak?'最差帧为 '+peak.v.scene+' / '+peak.v.frame+'。':'')+'</p>')+
  section(1,sections[1],'<div class="plates">'+targets.map(i=>'<figure><canvas id="proof'+i+'"></canvas><figcaption>'+button('frame',i,'第 '+a.frames[i][1]+' 帧')+' · '+detail(a,a.one(i,c,id))+'</figcaption></figure>').join('')+'</div><p>橙色为漏分，绿色为命中。按点核对真值与预测，背景若使用预览会在图下注明。</p>'+
   (id>=0&&a.at(f,c,id)?table(['当前帧 · 模型','命中','召回率','错分去向'],a.m.models.map((m,i)=>{const t=a.one(f,c,id,i);return [short(m),fmt(t.tp)+' / '+fmt(t.gt),bar(t.recall),t.predictions.filter(x=>x[0]!==t.category).map(x=>x.join(' × ')).join('、')||'—']})):'') )+
  section(2,sections[2],'<p>'+esc(scope)+' · '+fmt(S.ids.length)+' 帧 · '+fmt(stats.points)+' 有效点 · mIoU '+pc(stats.miou)+'</p>'+
   (worst&&volume.fn?'<p>按点到传感器的三维距离分组，'+worst.label+' m 的召回率最低（'+pc(worst.recall)+'），该组有 '+fmt(worst.gt)+' 个真值点。漏分总量最多的是 '+volume.label+' m，共 '+fmt(volume.fn)+' 点。'+(worst.label!==volume.label?'降低漏分率与减少错误总量的优先区间不同。':'该区间既有较高漏分比例，也贡献最多漏分点，建议优先复核。')+'</p>':'')+
   table(['距离','真值','漏分','召回率','IoU'],byDistance.map(r=>[r.label+' m',fmt(r.gt),fmt(r.fn),bar(r.recall),bar(r.iou)]))+
   (bins.length?'<h3>实例点数与完全漏分</h3>'+table(['点数','观测数','完全漏分','全漏率'],bins.map(([b,r])=>[b,fmt(r.observations),fmt(r.allMissed),bar(r.missRate)]))+'<p>同一实例在不同帧可有多次观测。点数和距离可能相关，应先控制距离再判断稀疏程度的影响。</p>':'')+
   '<h3>该类别真值点被预测为什么</h3>'+table(['预测类别','点数','占真值比例'],a.distribution(Array.from(stats.matrix.slice(c*a.k,(c+1)*a.k))).map(([p,x])=>[p,fmt(x),bar(pct(x,stats.rows[c].gt))])))+
  section(3,sections[3],review+(list.length?'<p>匹配 '+fmt(rows.length)+' 条，展示排序前 '+list.length+' 条。按当前筛选导出完整明细。</p>'+table(['场景','帧段','最差帧','实例','错误点'],list.map(d=>[d.scene,d.first+'–'+d.last,d.worst,d.uid?.slice(0,10)||'整帧',fmt(d.errors)])):'<p>当前没有选中的检索结果。</p>')+
  '<p>建议'+(mistaken?'结合目标位置、相对接近速度和持续时间复查错入环境的帧，再与检测框交叉核对。':'按同一类别、距离与密度抽取相邻案例复核，并检查误报和漏分是否同时变化。')+'</p>')+
  section(4,sections[4],'<p>'+esc(a.model)+' · '+a.m.version.slice(0,12)+' · '+caseInfo+'</p><p>原始帧范围 '+(S.range.lo??'首帧')+' – '+(S.range.hi??'末帧')+'。分组统计使用范围内全部有效点。实例距离为自车坐标系水平距离，轨迹仅按同场景关联。'+(S.tab==='common'?'共性失效要求所有模型均将全部关联点判为非交通参与者。':'')+'</p><p>检索条件　'+esc(JSON.stringify(S.filter))+'</p>')+'</article>';
 paper.querySelectorAll('a').forEach(link=>link.onclick=e=>{e.preventDefault();paper.querySelector(link.getAttribute('href')).scrollIntoView()});
 const base='DriveAgent-'+a.ds+'-'+current[0]+'-'+current[1];
 function generate(kind){
  const scope=document.getElementById('exportScope').value;
  const data=scope==='filter'?rows.map(e=>a.describe(e)):scope==='frames'?S.ids.map(i=>a.one(i,c,-1)):evidence.map(r=>r.v);
  const text=kind==='CSV'?formatCSV(data):JSON.stringify({dataset:a.ds,model:a.model,revision:a.m.version,range:S.range,filter:S.filter,scope,category,totals,impact,stats:stats.rows,rows:data});
  download(base+'.'+kind.toLowerCase(),new Blob([text],{type:kind==='CSV'?'text/csv;charset=utf-8':'application/json'}));
 }
 for(const k of ['CSV','JSON'])document.getElementById('save'+k).onclick=()=>generate(k);
 const pdf=document.getElementById('savePDF'),html=document.getElementById('saveHTML');pdf.disabled=html.disabled=true;
 await Promise.all(targets.map(async i=>{
  const canvas=document.getElementById('proof'+i);if(!canvas)return;
  try{
   const preview=points(a,i,false).catch(()=>null);
   const full=S.full?points(a,i,true).catch(()=>null):null;
   const cloud=(S.cloud&&S.frame===i&&S.cloud[0].length===a.frames[i][3]?S.cloud:null)||
    (full&&await Promise.race([full,new Promise(resolve=>setTimeout(resolve,4500))]))||await preview||await full;
   if(!cloud)throw Error('Frame unavailable');if(seq!==token)return;
   draw(canvas,{...camera(),focus:id>=0},{a,f:i,c,id,cloud,track:false});
   if(cloud[0].length!==a.frames[i][3])canvas.nextElementSibling.append(' · 预览');
  }catch{canvas.replaceWith('点云未加载，请检查网络后重试')}
 }));
 if(seq!==token)return;
 pdf.disabled=html.disabled=false;pdf.onclick=()=>window.print();
 html.onclick=()=>{
  const copy=paper.cloneNode(true);
  copy.querySelectorAll('canvas').forEach(el=>{const img=new Image();img.src=document.getElementById(el.id).toDataURL('image/png');el.replaceWith(img)});
  copy.querySelectorAll('button').forEach(b=>b.replaceWith(b.textContent));
  download(base+'.html',new Blob(['<!doctype html><meta charset="utf-8"><title>'+esc(title)+'</title><style>'+styles+'</style>'+copy.innerHTML],{type:'text/html'}));
 };
 lang();
}
