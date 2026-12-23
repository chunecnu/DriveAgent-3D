import {esc,bar,table} from './report.js?v=122407';
import {fmt,pct,pc} from './archive.js?v=122306';
import {tiles} from './road-view.js?v=122451';
import {btn,hint,block} from './scan-charts.js?v=122451';
import {topics,auditText} from './joint-core.js?v=122451';
const decimal=(n,k=2)=>n==null?'—':n.toFixed(k);
const val=(n,u='')=>n==null?'—':decimal(n)+u;
const side=['单帧','多帧'];
const id=x=>x||'—';
const link=(k,t,n)=>btn(t+'　'+fmt(n),'data-jtopic="'+k+'"'+(n?'':' disabled'));
function direction(n){return n>0?'增加 '+fmt(n):n<0?'减少 '+fmt(-n):'没有变化'}
export function headline(s){
 const p=s.pair,c=s.counts;
 return tiles([['真值目标帧',fmt(c.all),fmt(s.scenes)+' 个场景 · '+fmt(s.nframes)+' 帧'],['两版共同漏框',fmt(s.overall.s[0].miss-c.gain),'单帧漏检且多帧未恢复'],['多帧新增漏框',fmt(c.lost),'另有 '+fmt(c.gain)+' 个恢复检出'],['固定检测新增换号',fmt(p.added),'汽车 · '+fmt(p.pairs)+' 对可比较']]);
}
export function summaryView(s,meta,print=false){
 const [a,b]=s.overall.s,n=s.overall.n,r=s.pair;
 const pick=(k,label=topics[k])=>print?'':link(k,label,s.counts[k]);
 const message=n?'切换到多帧后，检出目标帧数净'+direction(b.hit-a.hit)+'。其中 '+fmt(s.gain??s.overall.gain)+' 个只在多帧检出，'+fmt(s.overall.lost)+' 个仅在单帧检出。'+(s.overall.segDrop?'另有 '+fmt(s.overall.segDrop)+' 个目标帧的分割召回下降至少 20 个百分点。建议先排查这些目标的观测密度与历史扫描对齐。':''):'未选中任何真值目标，若有未匹配框仍可单独检查。';
 const entries=[['检出率',pct(a.hit,n),pct(b.hit,n)],['框内逐点召回',pct(a.tp,a.gt),pct(b.tp,b.gt)],['连续 ID 一致率',pct(a.edges-a.switch,a.edges),pct(b.edges-b.switch,b.edges)]];
 const metric=(label,k)=>[label,...s.overall.s.map(v=>fmt(v[k]))];
 const panels=block('单帧与多帧 · 同一组真值','<p>'+message+'</p>'+
  '<div class="jbars">'+entries.map(([k,l,r])=>'<div><b>'+k+'</b><div>'+[l,r].map((v,i)=>'<div class="jbar"><span>'+side[i]+'</span><i><u style="width:'+(v??0)+'%"></u></i><b>'+pc(v)+'</b></div>').join('')+'</div></div>').join('')+'</div>'+
  hint('检出率按真值目标帧统计。框内召回按 '+fmt(a.gt)+' 个真值点加权。ID 一致率分母分别为 '+fmt(a.edges)+' 和 '+fmt(b.edges)+' 对连续有 ID 的观测，分母不同。')+
  '<div class="srow">'+pick('lost')+pick('gain')+pick('segDrop')+'</div>')+
 block('不同任务的失效组合',table(['诊断项目','单帧','多帧'],[
  metric('漏检目标帧','miss'),...(s.gtOnly?[]:[metric('未匹配预测框','fp'),metric('其中重复框候选','dup')]),
  metric('异类近邻候选','wrong'),metric('中心偏差 ≥ 1 m','position'),metric('大角度偏差','yaw'),
  metric('检出但分割召回 ≤ 50%','confused'),metric('漏框且分割召回 ≤ 50%','blind'),metric('漏框但分割召回 > 50%','segOnly'),
  metric('连续观测换号','switch'),metric('断裂后恢复','gap'),metric('延迟建轨','late')])+
  hint('同一目标可触发多项，不能相加。'+(s.gtOnly?'实例属性筛选下，没有对应真值的预测框不参与统计。':'未匹配框无真值身份，不推断其轨迹。'))+
  '<div class="srow">'+pick('confused')+pick('blind')+pick('segOnly')+pick('gap')+pick('late')+'</div>')+
 block('分类表现',table(['类别','真值目标帧','检出 · 单帧','检出 · 多帧','新增漏框','多帧恢复','分割退化'],s.groups.map(g=>[g.category,fmt(g.n),bar(pct(g.s[0].hit,g.n)),bar(pct(g.s[1].hit,g.n)),fmt(g.lost),fmt(g.gain),fmt(g.segDrop)])));
 const ref=meta.reports;
 return panels+block('完整验证集参照 · 不随筛选变化',table(['推理输入','mIoU','mAP','NDS','AMOTA'],ref.map((m,i)=>[i?'当前 + 最多 9 次历史扫描':'当前扫描',...['mIoU','mAP','NDS'].map(k=>pc(m[k]*100)),m.tracking?pc(m.tracking.amota*100):'未提供']))+
 hint('取自 '+fmt(meta.count)+' 帧验证报告。当前范围的历史扫描数分布　'+Object.entries(s.history).map(([h,n])=>h+' 次 · '+fmt(n)+' 帧').join('　')+'。两个模型的训练与输入设置不同，差异不能单独归因于多帧。'));
}
export function association(s,print=false){
 const p=s.pair;
 if(!p.pairs)return block('固定检测对照',hint('当前没有符合冻结条件的相邻汽车观测对。切换到汽车或清空筛选。'));
 const worst=s.buckets.filter(g=>g.dual>g.legacy).sort((x,y)=>y.dual-y.legacy-(x.dual-x.legacy))[0];
 const tip=worst?'<p><b>'+worst.label+'</b> 组的换号从 '+worst.legacy+' 次变为 '+worst.dual+' 次。新增集中于 '+worst.addedScenes+' 个场景'+(worst.changed[0]?'，其中 '+esc(worst.changed[0][0])+' 占 '+worst.changed[0][1]+' 次':'')+'。先排查近邻歧义和匹配代价，再用其他场景复核能否泛化。</p>':hint('当前分组未观察到 V2 双阈值换号数高于旧版的情况。');
 return block('固定检测输入 · 隔离关联策略变化',tiles([['旧版换号',fmt(p.legacy),pc(pct(p.legacy,p.pairs))],['V2 高分',fmt(p.high),pc(pct(p.high,p.pairs))],['V2 双阈值',fmt(p.dual),pc(pct(p.dual,p.pairs))],['成对观测',fmt(p.pairs),p.ids+' 辆车 · '+p.scenes+' 场景']])+
 '<p>同一批预测框下，V2 双阈值比旧版换号净'+direction(p.dual-p.legacy)+' 次。原有换号中 '+fmt(p.fixed)+' 次被消除，'+fmt(p.persistent)+' 次仍存在，同时出现 '+fmt(p.added)+' 次新换号。</p>'+
 '<div class="jmatrix">'+[['均稳定',p.pairs-p.fixed-p.added-p.persistent],['消除换号',p.fixed],['新增换号',p.added],['持续换号',p.persistent]].map(([t,n])=>'<span>'+t+' <b>'+fmt(n)+'</b></span>').join('')+'</div>'+
 (print?'':'<div class="srow rjumps">'+['added','fixed','persistent','pair'].map(k=>link(k,topics[k],s.counts[k])).join('')+'</div>')+hint(auditText.pair))+
 block('近邻条件与换号',tip+table(['距离 / 同类','配对数','旧版','V2 高分','V2 双阈值','新增','新增场景'],s.buckets.map(g=>[g.label,fmt(g.pairs),g.legacy,g.high,g.dual,g.added,g.addedScenes]))+
 hint('距离按激光雷达中心至 GT 框中心的水平距离划分。邻近指 6 m 内有另一辆带激光点的同类车。换号为相邻帧对数，不等于车辆数或官方 IDSW。'));
}
export function tails(s,print=false,rare=false){
 const data=s.tails.filter(v=>rare?!v.supported:v.supported).slice(0,print?6:18);
 const first=data[0];
 const text=first?'<p><b>'+esc(first.key)+'</b> 有 '+fmt(first.errors)+' / '+fmt(first.n)+' 个目标帧漏检或检出后分割低召回。涉及 '+first.uids+' 个目标、'+first.scenes+' 个场景。'+(rare?'样本支撑有限，适合定位个例，暂不做总体判断。':'优先在同类别、同距离的分组核对点数与近邻条件。')+'</p>':hint('当前筛选无对应分组。可放宽帧段，或在下方切换小样本组。');
 return block('长尾组合 · '+side[s.focus]+'输入',text+(!print?btn(rare?'返回样本充足组':'查看小样本候选','id="jrare"')+hint('显示 '+data.length+' / '+s.tails.filter(v=>rare?!v.supported:v.supported).length+' 组，完整结果可下载 JSON。'):'')+
 table(['类别 / 米 / 有效点 / 同类','失效 / 总计','占比','目标','场景','新增漏框'],data.map(t=>[print?esc(t.key):btn(t.key,'class="slink" data-jtail="'+esc(t.key)+'"'),fmt(t.errors)+' / '+fmt(t.n),bar(t.rate),t.uids,t.scenes,t.lost]))+
 hint('按失败率降序，每个目标帧最多计一次。计入漏框或已检出且分割召回 ≤ 50% 的观测。样本充足组至少 30 次观测、5 个目标、5 个场景，仅用于复核排序。'));
}
export function diagnosis(d,s){
 if(!d.models)return '该预测框未在 2 m 内匹配到未占用的同类目标。'+(d.duplicate?'有同类真值已被优先匹配，建议核对重复预测与抑制阈值。':'需复核近邻异类真值、标注范围与低可见目标，无法据此确定存在虚假障碍物。');
 const [a,b]=d.models;
 const det=a.hit!==b.hit?(a.hit?'多帧丢失单帧已有的匹配。':'多帧恢复了单帧未命中的真值。'):(a.hit?'两版均匹配到该目标，中心偏差为 '+decimal(a.dist,3)+' / '+decimal(b.dist,3)+' m。':'两版均未达到检出条件。');
 const worse=a.tp<=b.tp?a:b,top=worse.predictions.find(v=>v[0]!==d.category);
 const seg=!d.gt?'无可归属语义点，不判定分割失效。':'相同 '+fmt(d.gt)+' 个真值点上，多帧命中数'+direction(b.tp-a.tp)+'。'+(top?(worse===a?'单帧':'多帧')+'中主要错到 '+esc(top[0])+'（'+fmt(top[1])+' 点）。':'两版语义均正确。');
 const p=d.association;
 const flag=p&&!['added','fixed','persistent','pair'].includes(s.key)&&d.n===s.q.lo?null:p;
 const assoc=flag&&d.n!==s.q.lo?'冻结检测输入的相邻汽车对中，旧版、高分和双阈值分别'+p.map(x=>x?'换号':'保持').join(' / ')+'。':'';
 const why=flag?.[2]&&a.hit?'框仍能定位目标，换号可能与相邻候选竞争有关。对照同一检测输入的三列 ID，复查匹配代价与运动外推。':
  a.hit!==b.hit?'在同一物体上先看置信度与位置门槛，再检查历史扫描是否存在拖影。':
  !a.hit?'先查真值可见性、类别近邻和置信度，避免直接归因于跟踪器。':
  top?'先核对混淆类别及邻近点的分布，再检查相邻帧是否同向变化。两版差异不能单独归因于历史帧。':'继续对照邻帧和不同关联策略，检查局部波动。';
 return det+seg+assoc+'<br><b>验证建议</b>　'+why;
}
const palette=['#8cbfd0','#a1c4f4','#f0bb5e','#60d0bc','#9e94ef','#f5b4ae','#ff985e','#f6d2ae','#e68ad0','#e6be63','#a49092','#91a1bc','#8896a4','#9977aa','#ad99cd','#90b851'];
function trace(d){
 const rows=d.series.filter(r=>Math.abs(r.n-d.n)<=4);
 const bins=Array.from({length:rows.at(-1).n-rows[0].n+1},(_,i)=>rows.find(r=>r.n===rows[0].n+i));
 const tracks=[['旧版','old'],['高分','high'],['双阈值','a'],['多帧在线','b']];
 const draw=(label,k)=>'<div class="jtline"><span>'+label+'</span>'+bins.map((v,i)=>{
  const prev=bins[i-1],change=v?.[k]&&prev?.[k]&&prev[k]!==v[k];
  return '<span class="'+(change?'jtchange':'')+'">'+id(v?.[k])+'</span>';
 }).join('')+'</div>';
 return '<div class="jtgraph" style="--count:'+bins.length+'"><div class="jtline"><span>帧号</span>'+
 bins.map((v,i)=>'<span class="'+(v?.n===d.n?'jtcur':'')+'">'+(rows[0].n+i)+'</span>').join('')+'</div>'+
 '<div class="jtline jtpill"><span>召回率</span>'+bins.map(v=>'<span>'+(!v?.gt?'—':'<i style="height:'+v.r0+'%"></i><b style="height:'+v.r1+'%"></b>')+'</span>').join('')+'</div>'+
 tracks.map(a=>draw(...a)).join('')+'</div>'+hint('左灰蓝为单帧，右青为多帧。前三行 ID 复用单帧检测，末行为多帧在线结果。橙色表示相邻可见帧 ID 改变，“—” 表示无记录。换号统计以冻结配对清单为准。');
}
export function frameText(d,s,print=false,mode='diff'){
 if(!d.models)return hint('分数 '+decimal(d.score,3)+' · 当前版本 '+side[s.focus])+'<p>'+diagnosis(d,s)+'</p>';
 return table(['输入','得分','中心偏差','角度差','命中 / GT','召回','在线 ID','异类近邻'],d.models.map((v,i)=>[side[i]+(v.hit?'':' · 未命中'),decimal(v.score,3),val(v.dist,' m'),val(v.yaw,'°'),v.tp+' / '+d.gt,pc(v.recall),id(v.id),v.alternative??'—']))+
 '<p>'+diagnosis(d,s)+'</p>'+hint('目标速度 '+val(d.speed,' m/s')+'　接近 '+val(d.closing,' m/s')+'　最近同类 '+val(d.neighbor,' m')+'　当前使用历史 '+d.past+' 次扫描')+
 hint(d.models.map((v,i)=>side[i]+'预测　'+(v.predictions.slice(0,3).map(([name,n])=>'<span class="jtlabel">'+(mode==='pred'&&!print?'<i style="background:'+palette[d.classes.indexOf(name)]+'"></i>':'')+esc(name)+' '+fmt(n)+'</span>').join('　')||'无语义点')).join('　/　'))+
 (d.series.length?trace(d):'')+
 (!print&&d.series.length?'<div class="jtrace">'+d.series.map(v=>'<button data-jframe="'+v.n+'" aria-pressed="'+(d.n===v.n)+'" title="旧版 / V2 / 多帧 ID"><small>'+v.n+' 帧</small><b>'+[v.old,v.a,v.b].map(id).join(' / ')+'</b></button>').join('')+'</div>'+hint('各格按顺序为单帧旧版、单帧 V2 双阈值和多帧在线 ID。只比较同一列跨帧的连续性。'):'');
}
export function jpaint(can,d,cloud,bg,version,mode,wide){
 const w=can.clientWidth||470,h=can.clientHeight||300,scale=Math.min(2,devicePixelRatio||1.5);
 can.width=w*scale;can.height=h*scale;
 const ctx=can.getContext('2d');ctx.scale(scale,scale);ctx.fillStyle='#11242b';ctx.fillRect(0,0,w,h);
 const bbox=d.truth||d.box,b=d.models?.[version],center=wide?[0,0]:bbox;
 const k=wide?Math.min(w,h)/Math.max(45,2*Math.hypot(bbox[0],bbox[1])+12):Math.min(w,h)/Math.max(6,Math.hypot(bbox[2],bbox[3])+3);
 const xy=(x,y)=>[w*.5-(y-center[1])*k,h*.51-(x-center[0])*k];
 ctx.lineWidth=.6;ctx.strokeStyle='#233941';ctx.beginPath();
 for(let i=-32;i<33;i++){const step=wide?5:1;
  ctx.moveTo(...xy(center[0]+i*step,center[1]-180));ctx.lineTo(...xy(center[0]+i*step,center[1]+180));
  ctx.moveTo(...xy(center[0]+180,center[1]+i*step));ctx.lineTo(...xy(center[0]-180,center[1]+i*step));
 }ctx.stroke();
 if(bg){ctx.fillStyle='#697d84';for(let i=0;i<bg[0].length;i++){const [x,y]=xy(bg[0][i]/100,bg[1][i]/100);ctx.fillRect(x,y,1.5,1.5)}}
 const rr=wide?2:3.3;
 if(cloud)for(let i=0;i<cloud[0].length;i++){
  const [x,y]=xy(cloud[0][i]/100,cloud[1][i]/100),cl=version?cloud[3][i]&15:cloud[3][i]>>4;
  ctx.fillStyle=mode==='truth'?'#7bd1fa':mode==='pred'?palette[cl]:cl===d.cls?'#62dec3':'#ff9464';
  ctx.fillRect(x-rr/2,y-rr/2,rr,rr);
 }
 const box=(a,col,dash)=>{
  const [x,y,l,width,yaw]=a,c=Math.cos(yaw),s=Math.sin(yaw);
  const corner=(u,v)=>xy(x+u*c*l/2-v*s*width/2,y+u*s*l/2+v*c*width/2);
  ctx.strokeStyle=col;ctx.lineWidth=1.8;ctx.setLineDash(dash);ctx.beginPath();
  for(const [u,v] of [[1,1],[1,-1],[-1,-1],[-1,1],[1,1]])ctx.lineTo(...corner(u,v));
  ctx.stroke();ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(...corner(.55,.45));ctx.lineTo(...corner(1,0));ctx.lineTo(...corner(.55,-.45));ctx.stroke();
 };
 if(d.truth)box(d.truth,'#eff8fa',[5,4]);if(b?.box)box(b.box,b.hit?'#f8cd76':'#c8a4de',[]);if(d.box)box(d.box,'#f8cd76',[]);
 if(wide){const [x,y]=xy(0,0);ctx.fillStyle='#eef5f5';ctx.beginPath();ctx.moveTo(x,y-5);ctx.lineTo(x-4,y+4);ctx.lineTo(x+4,y+4);ctx.fill()}
 ctx.fillStyle='#e0f1f5';ctx.font='12px sans-serif';ctx.fillText(side[version]+'   /   '+d.category+'   /   '+d.n,12,21);
}
