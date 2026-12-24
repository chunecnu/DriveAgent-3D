import {fmt,pc} from './archive.js?v=122306';
import {esc,table,bar} from './report.js?v=122407';
import {hint,block,btn} from './scan-charts.js?v=122451';
import {tiles} from './road-view.js?v=122451';
import {options,download} from './scan-view.js?v=122451';
import {modes} from './mine-core.js?v=122453';
import {points} from './cloud.js?v=122407';
const $=id=>document.getElementById(id);
const reason=r=>r.reason.map(x=>modes[x]).join(' · ');
const outcome=x=>x?'命中':'未命中';
const num=(id,t,v,min)=>'<label>'+t+'<input type="number" id="'+id+'" min="'+min+'" max="1000" value="'+v+'"></label>';
const file=(id,label,accept)=>'<label class="sfile">'+label+'<input type="file" id="'+id+'" hidden accept="'+accept+'"></label>';
const opt=(id,title,entries,active)=>'<label>'+title+'<select id="'+id+'">'+options(entries,active)+'</select></label>';
function toolbar(s,r){
 const modesHere={...modes};
 if(r?.external||s.local||s.dataset!=='nuscenes')delete modesHere.aux;
 if(!r?.confidence)delete modesHere.uncertain;
 if(r?.models===1)delete modesHere.vote;
 return block('预测盲选　·　按复核预算挑选片段',
  '<div class="srow mfilter">'+(r?.external?opt('mslot','预测列',Array.from({length:r.models},(_,j)=>'预测 '+(j+1)),r.mi):'')+
   opt('mmode','线索来源',modesHere,r?.mode||'mix')+num('mbudget','复核段数',r?.budget??100,1)+num('mcap','每场上限 · 0 不限',r?.cap??0,0)+
   btn('生成候选','id="mmine" class="dprimary daction"')+
   (r?.external?btn('返回归档','id="mreturn"'):btn('揭盲验收','id="mvalidate"'+(!r||r.test?' disabled':'')))+'</div>'+
   '<div class="srow mfiles">'+(s.local&&!r?.external?file('mcache','导入 .damine 特征','.damine')+(s.hasPoints?btn('本机逐帧计算','id="mdirect"'):''):'')+
   file('minput','导入无标注预测','.jsonl')+
   '<details><summary>文件格式与评分规则</summary>'+hint('UTF-8 JSONL，每行一帧。scene、n、t（秒），xyz 为按 X/Y/Z 分列的米制点坐标，preds 为各模型逐点预测，类别从 0 开始，列顺序见下方。可加 pose（传感器至世界 3×4 行优先）及 confidence（形状同 preds，0–1）。文件在本机处理，最多 512 MiB。')+
   '<pre>{"scene":"sample","n":0,"t":0,"xyz":[[4,5],[2,3],[0,0]],"preds":[[1,2],[2,1]]}</pre>'+
   hint(s.classes.map((v,i)=>i+' '+esc(v.name)).join('　'))+
   hint('多模型分歧看独有预测和其余模型多数支持的缺口，跨帧变化看世界系 1 m 共见体素。综合分按剩余比例叠加，分歧权重 0.8（只有两列时 0.5），跨帧权重 0.7，框与轨迹 0.4，低置信度统计小于 0.60 的点。分数仅用于排序。')+'</details></div>'+
   hint((r?.external?'正在分析自带文件全部帧。切换顶部模型或重新筛查会返回归档。':'采用顶部模型、场景及帧段。')+'全部类别默认仅含交通参与者，指定类别按原选择。实例速度、距离与行为条件不参加盲选。每 2 秒留一个峰值，断帧或换场景即切段。'));
}
function stats(r){
 const v=r.test;
 return tiles([['可复核窗口',fmt(r.blocks),fmt(r.frames)+' 帧'],['有线索',fmt(r.candidates),'仅取非零分数'],['入选',fmt(r.windows.length),'预算 '+r.budget+' 段'],['覆盖场景',fmt(r.scenes),'每场上限 '+(r.cap||'不限')]])+
  hint(esc(r.model)+'　·　'+modes[r.mode]+'　·　'+esc(r.classes.join(' / '))+(r.masked?'　·　排序剔除传感器水平 3 m 内近场点':'')+(r.aux?'　·　框轨信号独立取自 LitePT-S 多帧预测':'')+(r.confidence?'　·　含置信度':'　·　无置信度输入'))+
  (v?'<p><b>整段命中 '+v.hits+' / '+v.n+'，峰值同帧同类命中 '+v.exact+' / '+v.n+'。</b> '+(!v.n?'无可比样本。':v.lift==null?'随机基线无命中，倍数未定义。':(v.lift>1?'本次命中高于随机均值':v.lift<1?'本次低于随机均值，建议检查类别和线索是否匹配':'本次与随机均值持平')+'（'+v.lift.toFixed(2)+' 倍）。')+'</p>'+
  table(['同等段数与每场上限','比例','分母'],[['片段命中率',bar(v.precision),v.n],['随机抽样均值',bar(v.random),v.n],['问题窗口覆盖率',bar(v.recall),v.positives]])+
  hint('固定清单后再查真值。任一所选类在任一帧真值 ≥ 20 点且召回 ≤ 20%，或预测 ≥ 20 点且精度 ≤ 20%，记窗口命中。随机从全部窗口等预算抽 '+v.draws+' 轮，种子 1224。命中是同一归档上的回看，不能推断新数据收益。'):
  '<div class="rnote">'+(r.external?'自带预测没有真值。请人工复核，导出标注任务清单。':'清单已锁定，尚未使用真值核对。点击「揭盲验收」可比较同等预算随机抽样。')+'</div>');
}
function rows(r,from,end,print){
 return table(['序','场景 / 帧段','峰值类别','峰值帧','分数','首要线索','片段 / 峰值'],r.windows.slice(from,end).map((w,j)=>{
  const i=from+j,t=r.test?.details[i];return [i+1,print?esc(w.scene)+' · '+w.first+'–'+w.last:btn(w.scene+' · '+w.first+'–'+w.last,'data-mpick="'+i+'" aria-pressed="'+(i===r.index)+'"'),
   esc(w.category),w.frame,w.score.toFixed(1),modes[w.reason[0]],t?outcome(t.firstHit)+' / '+outcome(t.peak.hit):esc(r.marks[i]||'待核')];
 }));
}
function frameSummary(r,w){
 const a=r.view;
 if(!a||a.frame!==r.n||a.category!==w.category)return '';
 const label=r.n===w.frame?'当前帧也是峰值':'当前第 '+r.n+' 帧';
 const v=a.evaluation;
 const counts=v?'全帧有效点　真值 '+fmt(v.gt)+'，预测 '+fmt(v.pred)+'，命中 '+fmt(v.tp)+'。':'尚无真值验收结果。';
 return '<p class="mcurrent"><b>'+label+' · '+esc(a.category)+'</b><br>'+
  (r.masked?'盲选范围内':'全帧')+'预测 '+fmt(a.points)+' 点'+(r.models>1?'，分歧 '+fmt(a.votes)+' 点':'')+'。'+
  (a.weak!=null?'低置信度 '+fmt(a.weak)+' 点。':'')+'<br>'+counts+'</p>';
}
function detail(r,w){
 const t=r.test?.details[r.index],m=r.marks[r.index],n=r.n,atPeak=n===w.frame;
 const conflict=w.votes||w.absent;
 return '<div class="mpreview"><div><canvas id="mcanvas" width="960" height="520"></canvas><small id="mquality" role="status"></small>'+
  '<div class="srow">'+btn('‹','data-mstep="-1" '+(n===w.first?'disabled':''))+btn('峰值 '+w.frame,'data-mpeak="1"')+btn('›','data-mstep="1" '+(n===w.last?'disabled':''))+
  '<b>第 '+n+' 帧</b></div></div><div>'+(atPeak?'':frameSummary(r,w))+'<h3>'+esc(w.category)+'　·　峰值帧 '+w.frame+'</h3><p>'+reason(w)+'</p>'+
  '<p>'+(r.masked?'盲选区间（距自车 ≥ 3 m）':'盲选全帧')+'预测 '+fmt(w.points)+' 点。'+(r.models>1?'其中 '+fmt(w.votes)+' 点有模型分歧，'+fmt(w.split)+' 点涉及参与者与环境。'+(w.absent?'另有 '+fmt(w.absent)+' 点获其他模型多数支持，本模型未报此类。':'') :'只有一列预测。')+'</p>'+
  '<p>共见体素内 '+fmt(w.seen)+' 点，前帧无同类支持 '+fmt(w.change)+' 点。'+(w.weak!=null?'低置信度 '+fmt(w.weak)+' 点。':'')+'</p>'+
  (r.aux&&(w.inside||w.links)?'<p>独立联合模型　'+(w.inside?'框内语义支持不足 '+w.conflicts+' / '+w.inside+'。':'')+(w.links?'轨迹偏差超过 2 m 有 '+w.jumps+' / '+w.links+'。':'')+'</p>':'')+
  (t?'<p>验收按全帧有效点计算。峰值真值 '+t.peak.gt+' 点，预测 '+t.peak.pred+' 点，正确 '+t.peak.tp+' 点。'+(t.firstHit?'片段首次命中 '+t.firstHit.frame+' 帧 '+esc(t.firstHit.category)+'。':'全段未达验收条件。')+'</p>':
   hint(conflict?'查看橙色分歧点是否集中于目标轮廓，检查相邻帧是否持续。':'核对运动、点数变化或低置信度。预测信号不能确认漏分。'))+
   '</div></div>'+
   '<div class="srow mmarks">'+['送标','排除','待核'].map(x=>btn(x,'data-mmark="'+x+'" aria-pressed="'+((m||'待核')===x)+'"')).join('')+
   '<small>当前会话已选送标 '+Object.values(r.marks).filter(x=>x==='送标').length+' 段，重新生成前请导出。</small></div>';
}
export function minePage(s,print=false){
 const r=s.mine,w=r?.windows[r.index];
 const form=print?'':toolbar(s,r);
 if(!r)return form+block('从整段回放中挑选复核样本',tiles([['01','预测分歧','独有预测与多数缺口'],['02','时间变化','位姿补偿后对比共见体素'],['03','跨任务','有独立框轨信号时启用'],['04','独立验收','先定清单，后看真值']])+hint(s.local?'先导入配套特征文件。3D 归档也可在此浏览器直接计算。':'点击「生成候选」从当前范围的完整预测开始。也可导入自带预测进行盲选。'));
 const top=block(r.external?'自带文件 · 预测复核':'预算与验收',stats(r));
 if(print)return top+block('优先复核片段',rows(r,0,5,true)+hint('分数用于排序。片段命中与峰值命中分别核对。')+
  (r.image&&w?'<figure class="splate"><img src="'+r.image+'" alt="盲选点云"><div><h3>'+esc(w.category)+'　'+esc(w.scene)+' / '+r.n+'</h3>'+frameSummary(r,w)+'<p>峰值帧 '+w.frame+'　·　'+reason(w)+'</p><p>'+comment(w,r)+'</p>'+hint('青色同类预测，橙色分歧。'+esc(r.quality))+'</div></figure>':''));
 if(!w)return form+top+hint('没有非零信号。检查类别是否存在、是否有多模型预测或连续位姿。');
 const at=Math.floor(r.index/8)*8;
 return form+top+block('第 '+(r.index+1)+' 段　·　'+esc(w.scene)+'　'+w.first+'–'+w.last,
   '<div class="srow">'+btn('上一段','data-mpick="'+(r.index-1)+'" '+(r.index?'':'disabled'))+btn('下一段','data-mpick="'+(r.index+1)+'" '+(r.index+1<r.windows.length?'':'disabled'))+
   '<span class="spush"></span>'+btn('清单 CSV','data-mout="csv"')+btn('证据 JSON','data-mout="json"')+btn('送标清单','data-mout="send"')+btn('本页报告','data-mout="html"')+'</div>'+detail(r,w))+
  block('复核队列',rows(r,at,at+8,false)+'<div class="srow">'+btn('上一组','data-mpick="'+(at-8)+'" '+(!at?'disabled':''))+btn('下一组','data-mpick="'+(at+8)+'" '+(at+8>=r.windows.length?'disabled':''))+'</div>');
}
function comment(w,r){
 const v=r.test?.details[r.index];
 const label=v?(v.peak.hit?'峰值达到验收门槛。':v.firstHit?'峰值本身未达门槛，先查第 '+v.firstHit.frame+' 帧的 '+esc(v.firstHit.category)+'。':'整段未达到当前门槛，请保留为反例。'):'尚未核对真值。';
 return '盲选范围内 '+w.votes+' 个预测点有分歧，其他模型多数支持的缺口 '+w.absent+' 点。'+label+
 (w.absent>w.votes?'先查该类漏报是否在相邻帧恢复。':w.reason[0]==='time'?'核对前后帧位置与共见范围，排查运动造成的变化。':'核对独有预测是否沿目标边缘分布。');
}
export async function preview(r,call,meta){
 const canvas=$('mcanvas'),q=$('mquality'),w=r.windows[r.index],n=r.n;
 if(!canvas||!w)return;
 r.image=null;r.quality='';q.textContent='载入预测画面…';
 if(!r.geometry){q.textContent='计数包无点云。可改用 3D 归档。';return}
 try{
  const item=await call({kind:'candidate',index:r.index,n});
  let {xyz,preds}=item,quality='完整';
  if(!xyz){
   const a={ds:meta.dataset,m:meta,frames:{[item.f]:[,,,item.raw]}};
   let pts;
   const full=points(a,item.f,true).catch(()=>null);
   pts=await Promise.race([full,new Promise(resolve=>setTimeout(()=>resolve(null),4000))]);
   if(!pts){pts=await points(a,item.f,false);quality='轻量示意 · 仅供查看'}
   xyz=pts.slice(0,3);preds=pts.slice(5);
  }
  if(!q.isConnected)return;
  const ctx=canvas.getContext('2d'),[x,y]=xyz,chosen=preds[item.mi],c=w.c;
  ctx.fillStyle='#1a272c';ctx.fillRect(0,0,960,520);
  ctx.strokeStyle='#2c3c42';ctx.lineWidth=1;ctx.beginPath();
  for(let k=-9;k<=9;k++){ctx.moveTo(480+50*k,0);ctx.lineTo(480+50*k,520);ctx.moveTo(0,260+50*k);ctx.lineTo(960,260+50*k)}
  ctx.stroke();
  const groups=[[],[],[]];
  for(let i=0;i<x.length;i++){
   const j=r.masked&&x[i]**2+y[i]**2<(100*r.masked)**2?0:chosen[i]===c?preds.some(v=>v[i]!==c)?2:1:preds.some(v=>v[i]===c)?2:0;
   groups[j].push(i);
  }
  const ix=groups[1].concat(groups[2]),span=ix.reduce((s,i)=>Math.max(s,Math.abs(y[i]),Math.abs(x[i])*1.8),9100);
  const scale=450/span;
  groups.forEach((g,j)=>{ctx.fillStyle=['#72868e','#57dacb','#ffae65'][j];const size=[1.3,3,4][j];for(const i of g)ctx.fillRect(480-y[i]*scale,260-x[i]*scale,size,size)});
  ctx.fillStyle='#fff';ctx.font='20px sans-serif';ctx.fillText('↑',477,266);ctx.fillText('BEV   X ↑    Y ←     '+n,20,33);
  canvas.dataset.ready='yes';
  q.textContent=quality+' · '+fmt(x.length)+' 点　青色同类预测，橙色模型分歧，灰色背景';
  r.image=canvas.toDataURL('image/png');r.quality=q.textContent;
 }catch(e){if(q.isConnected)q.textContent='图像未加载。'+e.message}
}
export function exported(r,format,s){
 const top={dataset:s.dataset,version:r.external?null:s.revision,source:r.external?'local predictions':'archive',model:r.model,
  categories:r.classes,excludedRadius:r.masked,mode:r.mode,cap:r.cap,budget:r.budget,blocks:r.blocks};
 const data=r.windows.map((w,i)=>({rank:i+1,...w,decision:r.marks[i]||'待核',evaluation:r.test?.details[i]}));
 const name='DriveAgent-'+s.dataset+'-queue';
 if(format==='html'){
  const canvas=$('mcanvas'),w=r.windows[r.index],url=canvas?.dataset.ready?canvas.toDataURL('image/png'):null;
  const styles=Array.from(document.styleSheets).filter(sheet=>sheet.href?.startsWith(location.origin+'/')).map(sheet=>Array.from(sheet.cssRules,r=>r.cssText).join('\n')).join('\n');
  const content='<div id="da-study-23"><div id="dvscan"><article id="sprint"><h1>DriveAgent-3D　·　'+esc(s.dataset)+'　预测复核</h1>'+
   minePage({...s,mine:{...r,image:null}},true)+block('所选片段　·　'+esc(w.scene)+'　'+w.first+'–'+w.last,frameSummary(r,w)+'<p>'+esc(w.category)+'　峰值帧 '+w.frame+'　·　'+reason(w)+'</p>'+
   '<p>峰值预测 '+w.points+' 点，其中 '+w.votes+' 点有分歧。另有 '+w.absent+' 点仅获其他模型多数支持。'+
   '仅凭预测无法确认标注或模型出错。</p>'+
   (url?'<img style="width:100%" alt="预测点云" src="'+url+'">'+hint('第 '+r.n+' 帧　·　'+esc($('mquality').textContent)):hint('未载入点云图。')))+
   '</article></div></div>';
  return download(name+'.html',new Blob(['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>预测复核</title><style>',styles,'</style>',content,'</html>'],{type:'text/html'}));
 }
 if(format==='csv'){
  const cell=t=>{const v=String(t??'');return '"'+(/^\s*[+@=\-]/.test(v)?"'":'')+v.replaceAll('"','""')+'"'};
  const header=['rank','scene','first','last','frame','category','score','points','votes','split','absent','unique','seen','change','weak','conflicts','jumps','reason','decision'];
  const rows=data.map(d=>[s.dataset,r.model,r.mode,...header.map(k=>d[k]),d.evaluation?!!d.evaluation.firstHit:null,d.evaluation?.peak.hit]);
  return download(name+'.csv',new Blob(['\ufeff',[['dataset','model','mode',...header,'clip_hit','peak_hit'],...rows].map(z=>z.map(cell).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 }
 if(format==='send'){
  const picked=data.filter(v=>v.decision==='送标').map(({scene,first,last,frame,category,reason,score})=>({scene,first,last,frame,category,reason,score}));
  if(!picked.length)throw Error('请先将至少一个片段标记为送标。');
  return download(name+'-review.json',new Blob([JSON.stringify({...top,clips:picked})],{type:'application/json'}));
 }
 const validation=r.test?{...r.test,details:undefined}:null;
 download(name+'.json',new Blob([JSON.stringify({...top,validation,clips:data})],{type:'application/json'}));
}
export function mineFacts(s,summaryOnly=false){
 const r=s.mine,w=r.windows[r.index],v=r.test;
 const redact=(k,item)=>{
  const {scene,f,...other}=item;
  return {rank:k+1,...other,...(r.local?{}:{scene}),evaluation:v?.details[k]};
 };
 return {dataset:s.dataset,model:r.model,viewFrame:summaryOnly?undefined:r.n,scope:r.classes,excludedRadius:r.masked,signals:r.mode,aux:r.aux,models:r.models,confidence:r.confidence,external:r.external,
  budget:r.budget,cap:r.cap,blocks:r.blocks,candidates:r.candidates,selected:r.windows.length,scenes:r.scenes,
  ...(summaryOnly?{}:{current:w?redact(r.index,w):null,view:r.view,peaks:r.windows.slice(0,3).map((w,i)=>redact(i,w))}),
  validation:v?{...v,details:undefined}:null,
  note:summaryOnly?'仅给匿名汇总。validation.hits 为整段命中数，exact 为推荐峰值同帧同类命中数，n 为选中段数，random 是相同预算随机平均命中率（百分制），不能用前者代替后者。未揭盲不得报命中。':'先盲选不重叠2秒窗，再独立验收。votes 预测中模型分歧点，absent 为其他模型多数支持的缺口，分数不是概率。无 validation 禁报准确率。有 validation 时 precision 为整窗，exact 是峰值同帧同类命中数，recall 是问题窗口覆盖率，random 是随机抽样平均命中率，百分制。任一所选类真值≥20且召回≤20%或预测≥20且精度≤20%。current 是推荐峰值，view 才是已切换到的当前帧。seen 代表共见体素内的点，change 为这些点中前一帧没有同类支持的点，不是同一个物理点类别改变的证明。当前帧只用 view.frame、view.points 和 view.votes，若有 view.evaluation 则为该帧全帧有效点的真值 gt、预测 pred、命中 tp。不得从峰值或首次命中推算相邻帧。excludedRadius 是盲选剔除的近场半径米，揭盲用全帧有效点。框轨信号来自独立联合模型。'};
}
