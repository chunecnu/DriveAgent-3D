import {fmt,pc,pct,names} from './archive.js?v=122306';
import {esc,table,bar} from './report.js?v=122407';
import {block,btn,hint,jump,roadLists} from './scan-charts.js?v=122451';
const D=['0–10','10–20','20–30','30–40','40–50','50–70','70+'],Z=['1–5','6–10','11–20','21–50','51–100','101+'];
const f=(x,k=2)=>x==null?'—':Number(x).toFixed(k);
const pick=(id,name,values,val)=>'<label>'+name+'<select id="'+id+'">'+values.map(v=>'<option '+(v===val?'selected':'')+'>'+v+'</option>').join('')+'</select></label>';
const num=(key,label,val,min,max,step)=>'<label>'+label+'<input id="'+key+'" type="number" step="'+step+'" min="'+min+'" max="'+max+'" value="'+val+'"></label>';
export function tiles(data){
 return '<div class="skpis">'+data.map(([name,value,note])=>'<div><small>'+esc(name)+'</small><strong>'+esc(value)+'</strong><small>'+esc(note)+'</small></div>').join('')+'</div>';
}
function jumps(r,keys){
 return '<div class="srow rjumps">'+keys.map(k=>btn(roadLists[k]+'　'+fmt(r.listCounts[k]),'data-queue="'+k+'"'+(r.listCounts[k]?'':' disabled'))).join('')+'</div>';
}
export function routePage(s,print=false){
 const r=s.road,c=r.counts,l=r.listCounts,p=r.opts,o=r.all;
 const list=print?'':jumps(r,['path','timely','initial','apart','short','outside','unavailable']);
 const controls=print?'':'<div class="srow">'+pick('rseconds','未来窗口 / 秒',[1,2,3,5],p.seconds)+pick('rwidth','半宽 / 米',[1.5,2,2.5],p.width)+btn('重新投影','id="rapply" class="daction dprimary"')+'</div>';
 const anchor=print?'':'<details class="rnote"><summary>指定场景、实例与路径起点</summary><div class="srow">'+
  '<input id="rascene" placeholder="场景或序列" value="'+esc(s.scenes===1?s.scenesTable[0].scene:'')+'">'+
  '<input id="rauid" placeholder="实例 ID 或唯一前缀"><input id="rastart" type="number" min="0" placeholder="起始帧">'+btn('打开轨迹','id="ropen"')+'</div>'+
  (s.dataset==='nuscenes'?'<div class="srow">'+[['scene-0914','32ad35ac',29,33],['scene-0931','c496b263',30,32],['scene-0795','37a2d760',17,17]].map(([scene,uid,start,n])=>btn(scene+' · '+uid,'data-anchor="'+[scene,uid,start,n].join('/')+'"')).join('')+'</div>'+hint('示例将使用当前模型并切换到指定场景，清空类别与实例条件。'):'')+'</details>';
 const coverage=[['可投影',r.eligible],['缺连续位姿或窗口',c.window],['自车路程不足 1 m',c.stopped],['缺中心观测',c.unobserved]];
 const goal=r.low?'<p>以每段首次低召回为起点，未来 '+p.seconds+' 秒的实驶路径两侧各取 '+p.width+' m。'+(r.eligible?'在 '+fmt(r.eligible)+' 个可评估片段中，有 <b>'+fmt(c.inside)+'</b> 段的目标中心进入或处于路径带内。':'当前范围没有满足投影要求的片段。')+(c.inside?'其中 '+l.short+' 段不足 0.5 s，'+r.counts.below+' 段在带内始终不足 10 点。'+(l.onlyPath?'只看持续失效将漏掉 '+l.onlyPath+' 段位置线索。':''):'')+'</p>':hint('当前筛选下没有低召回片段。可放宽条件或选择有轨迹的交通参与者。');
 return block('驾驶路径复核',controls+anchor+goal+tiles([['路径内片段',fmt(c.inside),r.ids+' 个关联目标'],['通过时间接近',l.timely,'内点 · |时间差| ≤ 0.5 s'],['原持续规则也命中',l.both,'另有 '+r.disabledOld+' 段持续失效不可投影'],['可评估覆盖',pc(pct(r.eligible,r.low)),fmt(r.eligible)+' / '+fmt(r.low)]])+list+
  '<div class="rband">'+coverage.map(([n,v],i)=>'<i class="rb'+i+'" style="width:'+(pct(v,r.low)||0)+'%"></i>').join('')+'</div>'+
  '<div class="rkey">'+coverage.map(([n,v],i)=>'<span><b class="rb'+i+'"></b>'+n+' '+fmt(v)+'</span>').join('')+'</div>'+
  hint('按真实位姿与时间插值。端点和多解不判通过先后。中心邻近只提示应复核的位置，无法推断碰撞。'+(s.dataset==='waymo'?'Waymo 身份由轨迹估计。':'')))+
 block('持续条件与路径的关系',table(['可评估的低召回片段','原持续条件命中','未达到持续条件'],[['路径内',l.both,l.onlyPath],['路径外',l.onlyOld,l.outside-l.onlyOld]])+
  (print?'':jumps(r,['both','onlyPath','onlyOld']))+
  hint('持续条件要求逐帧至少 10 个真值点，过半错入环境，连续至少 0.50 秒。两个条件按同一片段相交，不代表同帧发生。'))+
 block('包含成功观测的对照', '<p>在 '+fmt(o.observations)+' 次交通参与者观测中，以各帧为新起点重建路径，'+fmt(o.eligible)+' 次可评估，'+fmt(o.inside)+' 次位于路径带内。其中 '+o.miss+' 次召回不高于 50%（'+pc(pct(o.miss,o.inside))+'），全部带内点级召回为 '+pc(pct(o.tp,o.gt))+'。</p>'+
 (print?'':jumps(r,['control','recovered']))+hint('此处分母为实例帧。成功对照取召回 > 50% 的连续带内观测，与上方固定片段统计分开计算。'))+
 block('环境误报为交通参与者',reverse(s,print));
}
function reverse(s,print){
 const g=s.reverse;
 const lead=g?'<p>全帧 '+fmt(g.points)+' 个反向错点，'+fmt(g.eligible)+' 个可以投影，其中 '+fmt(g.inside)+' 个位于带内。合并为 '+fmt(g.groups)+' 个网格片段，'+fmt(g.repeated)+' 个连续出现，'+fmt(g.within)+' 个含带内点。</p>'+
  hint('同一世界坐标 1 m 方格、同一真值和预测方向按连续帧归并。以每帧为路径起点，按帧段和真值类筛选，不套用实例速度或点数。')+(print?'':btn('复核误报位置','data-queue="ghost"')):
  (print?hint('反向误报仅报告逐点统计。本次未运行世界坐标网格归并。'):btn('按世界网格合并并投影','id="rreverse"'+(s.hasPoints?'':' disabled'))+hint('读取所选帧的点级证据，使用本机 3D 包时逐帧校验。'));
 const v=s.pairs.map((x,i)=>({...x,i})).filter(p=>p.direction==='环境 → 参与者').slice(0,5);
 return v.length?lead+table(['真值 → 预测','误报点数','峰值帧'],v.map(p=>[esc(p.from+' → '+p.to),fmt(p.points),print?'整帧统计':jump('打开', 'pairs',p.i)]))+hint('按所选真值类别的全帧点数汇总，不等同虚假物体数量。打开峰值帧查看空间分布。'):hint('当前真值类别范围没有这类反向误报。');
}
const why={inside:'路径内',outside:'路径外',window:'未来窗口或位姿不足',stopped:'自车路程不足 1 m',unobserved:'缺目标位置',control:'成功观测'};
import {responseNote} from './response-view.js';
export function annotation(ev,print=false){
 if(ev.case.response)return responseNote(ev,print);
 const d=ev.case,p=d.path;
 if(!p)return '';
 const keys=[['首次在带内',p.entry],['同帧最近',p.nearest],['时差最小',p.timing],['恢复起点',p.stable],['稳定确认',p.confirmed]];
 const line=keys.filter(([,n])=>n!=null&&n>=ev.first&&n<=ev.last).map(([k,n])=>print?k+' '+n:btn(k+' '+n,'data-seek="'+n+'"')).join('　');
 const x=d.gate,t=ev.road;
 const reason=q=>q.pass?'入选 '+f(q.seconds,6)+' s':(q.breakAt?'帧 '+q.breakAt.frame+' '+q.breakAt.reason:'未入选');
 return '<div class="rnote"><b>'+why[p.reason]+'</b>　'+(p.delta!=null?'投影时差 '+f(p.delta,3)+' s（'+(p.delta>0?'目标先到':p.delta<0?'自车先到':'同时')+'）':'')+
 (p.ambiguous?'存在多解，已排除相关时间判断。':'')+(p.nearest_m!=null?'　同期最近 '+f(p.nearest_m)+' m':'')+
 (p.entry!=null?'　'+(p.delay==null?'观察内未确认稳定恢复':p.delay<0?'入带前 '+f(-p.delay,3)+' s 已确认':'入带后 '+f(p.delay,3)+' s 确认'):'')+
 (t&&t.offset!=null?hint('锚点 '+t.anchor+' · 当前距中心线 '+f(t.offset,3)+' m · 路径'+(t.inside?'内':'外')+'　'+(t.delta==null?'端点或多解，不判断先后':t.delta>0?'目标早到 '+f(t.delta,3)+' s':t.delta<0?'自车早到 '+f(-t.delta,3)+' s':'同时到达')):'')+
 (ev.testFrames?.length?table(['帧','真值','命中','错入环境','原条件','试验条件'],ev.testFrames.slice(0,print?7:10).map(([n,g,h,u,yes,now])=>[n,g,h,u,yes?'✓':'—',now?'✓':'—']))+hint('逐帧只检查点数与错分占比。'+(ev.testFrames.length>(print?7:10)?'此处仅列前 '+(print?7:10)+' 帧。':'')):'')+
 (x?hint('原门槛 '+reason(x.baseline)+'　·　试验门槛 '+reason(x.trial)):'')+
 (line?'<div class="srow">'+line+'</div>':'')+'</div>';
}
function columns(b){
 return [b.n?pc(b.recall):'—',b.lo==null?'—':f(b.lo)+'–'+f(b.hi)+'%',b.status,fmt(b.tp)+' / '+fmt(b.gt),fmt(b.miss)+' / '+fmt(b.n),fmt(b.targets)+' / '+fmt(b.blocks)];
}
export function boundaryPage(s,print=false){
 const b=s.boundary,p=s.road.opts;
 if(!b)return block('感知能力边界',hint('当前类别没有适用的交通参与者实例。请选择行人、汽车等类别。'))+gatePage(s,print);
 const fail=b.bands[b.supported],v=b.approach,total=b.bands.reduce((n,v)=>n+v.gt,0);
 const label=b.supported==null?'启用距离筛选，暂不外推整体边界':!b.supported?'首档未连续通过，暂不声明支持距离':b.supported===7?'所有有界距离档通过，70 m 以上不外推':'从近到远支持至 '+[0,10,20,30,40,50,70][b.supported]+' m 以内';
 const heat=D.map((name,i)=>[name,...Z.map((z,j)=>{
  const id=i*6+j,q=b.cells[id];
  if(!q.n)return '—';
  const attr='class="rcell" style="--mix:'+(6+.30*q.recall)+'%" data-brange="'+id+'"';
  return '<button '+attr+'>'+f(q.recall,1)+'%<small>'+q.status+'</small></button>';
 })]);
 return block('感知能力边界 · '+esc(b.category),(print?'':'<div class="srow">'+num('rtarget','目标点级召回率 %',p.target,1,100,.1)+btn('重新计算','id="rapply"')+'</div>')+
 '<p><b>'+label+'</b>　目标 '+p.target+'%。'+(fail?' '+D[b.supported]+' m 为首个未通过区间（'+fail.status+'）。':'')+' 已筛选关联真值点 '+fmt(total)+' / 全类 '+fmt(b.gt)+'，覆盖 '+pc(pct(total,b.gt))+'。</p>'+
 '<div class="rheat">'+table(['距离 / 点数',...Z],heat)+'</div><div id="rcell">'+(print?'':hint('选择有样本的格子核对命中、整目标全漏和样本规模。'))+'</div>'+
 hint('格内为 Σ命中 / Σ真值。样本至少 30 次、5 个目标、5 个'+(s.dataset==='semantickitti'?'连续百帧时间块，单序列不等同独立场景':'场景')+'。按组重采样 1,000 次，区间跨目标标记不确定。'))+
 block('距离分档与可靠点数',table(['水平距离','点级召回','95% 区间','判定','全漏 / 观测','点数下界'],b.bands.map((v,i)=>[D[i]+' m',bar(v.recall),columns(v)[1],v.status,columns(v)[4],v.minPoints==null?'—':'≥ '+v.minPoints]))+
 hint('点数下界要求至少连续两档通过并一直延伸至最高点数档。不能由单格高值推断能力极限。'))+
 block('接近阶段的首次稳定识别','<p>连续接近且至少三次观测的轨迹段有 '+fmt(v.segments)+' 段，未确认 '+fmt(v.unconfirmed)+' 段，起始即连续达标 '+fmt(v.fromStart)+' 段。另有 '+fmt(v.insufficient)+' 段过短。</p>'+
 table(['识别距离','P10','中位数','P90'],[['连续达标起点',...v.start.map(x=>f(x))],['第 3 帧确认',...v.confirm.map(x=>f(x))]])+hint('单位 m。水平距离连续减小，连续三次召回 ≥ 50% 才确认，仅对已确认段统计距离。'))+gatePage(s,print);
}
export function cellDetail(s,id){
 const v=s.boundary.cells[id];
 return '<div class="rnote"><b>'+D[Math.floor(id/6)]+' m · '+Z[id%6]+' 点</b>'+table(['召回','95% 区间','判定','命中 / 真值','全漏 / 观测','目标 / 分组'],[columns(v)])+
 hint('整目标全漏率 '+pc(v.missPct)+'。'+(v.status==='不足'?'样本不足，不能据此声明通过。':''))+btn('筛到此组并看失效片段','data-bcase="'+id+'"')+'</div>';
}
function bandChart(b){
 const uncertain=b.bands.map((v,i)=>({...v,i})).filter(v=>v.lo!=null).sort((a,c)=>(c.hi-c.lo)-(a.hi-a.lo))[0];
 const rows=b.bands.map((v,i)=>'<div><span>'+D[i]+' m</span><div class="rbtrack"><i style="left:'+b.target+'%"></i>'+
 (v.lo==null?'':'<em style="left:'+v.lo+'%;width:'+(v.hi-v.lo)+'%"></em>')+(v.n?'<b style="left:'+v.recall+'%"></b>':'')+
 '</div><span>'+(v.n?pc(v.recall):'—')+'</span><span>'+v.status+'</span></div>').join('');
 return block('距离分档 · 召回率的波动范围',hint('刻度 0–100%　圆点为实测召回率，横线为 95% 重采样区间，竖线为目标 '+b.target+'%。样本不足时不画区间。')+
 '<div class="rbchart">'+rows+'</div>'+
 (uncertain?'<p>'+D[uncertain.i]+' m 档区间最宽，相差 '+f(uncertain.hi-uncertain.lo,1)+' 个百分点，来自 '+fmt(uncertain.blocks)+' 个分组。建议按目标点数拆分该档，复核低召回是否集中在少数分组。</p>':hint('各档尚不具备区间估计的样本量。')));
}
export function gatePage(s,print){
 const r=s.road,o=r.opts,l=r.listCounts;
 const example=s.examples?.added?.[0]||s.examples?.removed?.[0],peak=Math.max(1,...r.durations.map(x=>x[1]));
 return block('筛选盲区 · 固定原始低召回片段',(print?'':'<div class="srow">'+num('rcut','每帧最少真值点',o.cut,1,10000,1)+num('rspan','连续时长 ≥ 秒',o.span,0,60,.001)+btn('核对差集','id="rapply2"')+'</div>')+
 '<p>每帧错入环境超过一半。由原来的 10 点 / 0.50 s 改为 '+o.cut+' 点 / '+o.span+' s 后，入选由 '+fmt(r.original)+' 段变为 '+fmt(r.trial)+' 段。新增 '+l.added+' 段，移出 '+l.removed+' 段。'+(l.added?'建议先检查新增段的点数波动与持续时间，再决定是否扩展复核范围。':'')+'</p>'+
 table(['原门槛','新门槛','保留','新增','移出'],[[r.original,r.trial,l.retained,l.added,l.removed]])+
 hint('固定每帧 ≥ '+o.cut+' 点。时长敏感清单取最长合格跨度在 [0.48, 0.52) 秒的片段。')+
 '<div class="rbchart">'+r.durations.map(([t,n])=>'<div><span>'+t.toFixed(2)+' s</span><div class="rbtrack"><em style="width:'+100*n/peak+'%"></em></div><span>'+fmt(n)+'</span><span>段</span></div>').join('')+'</div>'+
 (example?hint('复核'+(l.added?'新增':'移出')+'样本　'+esc(example.scene)+' · 第 '+example.worst+' 帧 · '+esc(example.category)+'。先核对逐帧点数是否达标，再以首末时间戳检查是否刚好跨过时长门槛。'):'')+
 (print?'':jumps(r,['added','removed','retained','sensitive']))+hint('试验只在当前筛选下改变连续子段资格，不会覆盖原阈值。单帧跨度为 0 秒。'))+(s.boundary?bandChart(s.boundary):'');
}
