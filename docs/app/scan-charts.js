import {pc,pct,fmt,names,short} from './archive.js?v=122306';
import {esc,table} from './report.js?v=122407';
import {equivalents} from './scan-compare.js?v=122306';
import {gate,topGate} from './analysis.js?v=122306';

export const roadLists={
 sensitive:'时长敏感',path:'实驶路径内低召回',timely:'通过时间接近',short:'路径内短时失效',outside:'实驶路径外',unavailable:'路径资料不足',
 both:'路径与持续均命中',onlyPath:'仅命中路径',onlyOld:'可评估且仅命中持续',added:'新门槛新增',removed:'新门槛移出',retained:'两门槛共同命中',
 control:'带内成功观测段',recovered:'恢复后进入',initial:'首帧已在带内',apart:'先后通过'};
export const responseLists={response:'稳定恢复与行程',pending:'恢复未确认',closePass:'时空接近',forecast:'匀速接近候选',inBand:'影响分析 · 带内'};
export const lists={...responseLists,...roadLists,anchor:'指定锚点回看',ghost:'环境误报网格',sustained:'持续错入环境',severity:'低召回与优先级',events:'归并事件',complete:'连续全漏',motion:'动态目标低召回',common:'跨模型共性',recovery:'疑似遮挡与恢复',raw:'原始诊断片段',any:'任一漏分',pairs:'错分对代表帧',frames:'场景代表帧',joint:'联合分组代表帧'};
export const definitions={...Object.fromEntries(Object.keys(responseLists).map(k=>[k,'首帧起算，自车轨迹行程按位姿累计。匀速接近只作复核线索。'])),...Object.fromEntries(Object.entries(roadLists).map(([k,n])=>[k,n+" · 路径按实驶记录回看，筛选门槛按原始时间戳，位置邻近不表示发生碰撞。"])),
 anchor:'按指定实例、帧号和未来窗口独立回看，不限制原先是否漏分，不套用速度、点数等事件条件。',
 ghost:'按同类错分及世界坐标 1 m 网格归并连续观测，青色标出本格误报。每帧独立投影，只计点数，不代表真实物体数量。',
 sustained:gate+topGate,severity:'召回率 ≤ 50%。依次优先复核前向持续暴露、过半错入环境、跨类别族及同族混淆。仅作排查顺序。',
 events:'归档的实例片段按同一场景、类别、实例合并重叠区间。最差帧取漏分率最高、其次漏分最多的帧。',
 motion:'已关联交通参与者的召回率 < 50%。速度未知不代表静止。行为标签是轨迹候选。',
 complete:'同一交通参与者每帧有真值点且零命中。帧号、时间或观测中断会分段，默认含单帧。',
 common:'所有归档模型均将目标全部分入环境。默认水平距离 < 30 m、连续 ≥ 3 帧，显式输入的上限和帧数优先。',
 recovery:'从符合条件的疑似遮挡候选向后追踪，直到确认、下一次遮挡或观察终止。延迟从点数恢复到连续 3 帧召回 ≥ 50% 的首帧。',
 raw:'原始诊断可多规则命中，错误量可能是误报、漏分或指定混淆点数。不能相加。',
 any:'BC-17 按同一目标逐帧检查至少一个漏分点，连续帧单独成段。',
 pairs:'每个错分方向选该错误点数最多的一帧。其余错误仅作为同帧背景信息。',
 frames:'按所选类别的场景漏分总量排序。展示误分最多的一帧中的主要漏分类别。',
 joint:'按类别 × 水平距离 × 速度档 × 实例点数分组。每组展示漏分最多的实例帧。'
};
export const smallScene=s=>s?.length>24?s.slice(0,17)+'…':s;
export const btn=(text,attrs='')=>'<button type="button" '+attrs+'>'+esc(text)+'</button>';
const link=(text,attrs)=>btn(text,'class="slink" '+attrs);
export const jump=(text,list,i=0)=>link(text,'data-queue="'+list+'" data-index="'+i+'"');
export const hint=s=>'<p class="snote">'+s+'</p>';
export const block=(title,body,extra='')=>'<section class="sblock '+extra+'"><h2>'+title+'</h2>'+body+'</section>';
const group=(body)=>'<div class="scols">'+body+'</div>';
const bar=(n,max=100,color='')=>'<span class="smeter '+color+'"><i style="width:'+Math.max(0,Math.min(100,(n||0)*100/(max||1)))+'%"></i></span>';
const kpis=items=>'<div class="skpis">'+items.map(([label,v,sub])=>'<div><small>'+esc(label)+'</small><strong>'+esc(v)+'</strong><small>'+esc(sub)+'</small></div>').join('')+'</div>';
function bars(rows,max=100){
 return '<div class="sbars">'+rows.map(([name,n,display,attrs,color])=>'<div><span>'+ (attrs?link(name,attrs):esc(name))+'</span>'+bar(n,max,color)+'<b>'+esc(display)+'</b></div>').join('')+'</div>';
}
const statement=(label,text)=>'<div class="stext"><strong>'+label+'</strong><p>'+text+'</p></div>';
const listLink=(k,i=0)=>'data-queue="'+k+'" data-index="'+i+'"';
export const chosen=s=>s.classes.filter(r=>s.scope.categories.includes(r.name));
export const subset=s=>chosen(s).sort((x,y)=>(x.iou??101)-(y.iou??101));
const seen=v=>v.n?fmt(v.n):'—';
const riskList=s=>['sustained','events','complete','motion','any','pairs','raw'].find(k=>s.counts[k])||'events';
export function scopeText(s){
 const {range:r,filters:q,categories:cats}=s.scope;
 const which=cats.length===s.classes.length?'全部 '+cats.length+' 类':cats.join(' / ');
 return esc([names[s.dataset],short(s.model),which,fmt(s.scenes)+' 个场景',fmt(s.frames)+' / '+fmt(s.totalFrames)+' 帧',
  ...(r.lo!=null||r.hi!=null?[(r.lo??'首帧')+' – '+(r.hi??'末帧')]:[])].join('　·　'));
}
function pointBasis(s){
 return hint((Object.keys(s.scope.filters).length?'实例条件只作用于实例观测、行为和片段。':'')+'全帧指标使用范围内全部有效点。未定义的比率显示为 —。');
}
export function overview(s){
 const w=subset(s).filter(r=>r.gt>0),v=w.slice().sort((x,y)=>y.fn-x.fn);
 const low=w[0],large=v[0],p=s.pairs[0],e=s.examples.sustained[0];
 const incidents=s.incidents;
 const area=chosen(s).length>1;
 const finding=low&&large.fn?
  (area?'最低 IoU 为 <b>'+low.name+' '+pc(low.iou)+'</b>。':'')+
  '漏分最多的是 <b>'+large.name+'</b>，共 '+fmt(large.fn)+' 点。'+(p?'最常见错分为 '+jump(p.from+' → '+p.to,'pairs')+'，占该类漏分的 '+pc(p.share)+'。':'')+
  (low.name!==large.name?' 优先补低 IoU 类和优先减少总漏分，会指向不同的排查对象。':''):
  (low?'当前所选类别未观测到漏分，请结合误报检查。':'范围内无所选类别的真值点，不能计算召回率。');
 const caution=e?'建议先查 '+jump(e.category+' · '+smallScene(e.scene)+' / '+e.worst,'sustained')+'。该段 '+fmt(e.static)+' 点被分入环境，满足连续条件的最长跨度为 '+e.sustained_s.toFixed(2)+' 秒。复查点云与其他感知结果，确认障碍物信息是否在下游保留。':
   s.cohort.observations?'没有片段达到持续错入环境的门槛。仍需核对短时漏分、类别间混淆与误报。':'当前条件下没有关联实例观测，无法判断持续失效。';
 return kpis([['全帧 mIoU',pc(s.miou),fmt(s.points)+' 个有效点'],['所选类别漏分',fmt(s.fn),'点级召回 '+pc(s.recall)],
  ['实例归并事件',fmt(incidents.count),fmt(incidents.rawCount)+' 个原始片段'],['持续错入环境',fmt(s.risk.sustained),fmt(s.risk.low)+' 段低召回']])+
 block('优先排查',statement('类别',finding)+statement('时序',caution)+
 (Object.keys(s.scope.filters).length?statement('筛选',fmt(s.cohort.observations)+' 次符合条件的关联观测，'+fmt(s.cohort.allMissed)+' 次全漏，点级召回 '+pc(s.cohort.recall)+'。'):'')+pointBasis(s))+
 group(block('低 IoU 类别',bars(w.slice(0,6).map(x=>[x.name,x.iou,pc(x.iou),'data-class="'+x.c+'"']))+hint('有真值的类别按 IoU 升序排列。'))+
 block('主要混淆方向',bars(s.pairs.slice(0,6).map((r,i)=>[r.from+' → '+r.to,r.points,fmt(r.points),listLink('pairs',i),'warm']),p?.points)+hint('按错分点数排序，点击查看该方向最集中的一帧。')))+
 block('复核清单','<div class="squeue">'+['sustained','events','complete','common','recovery','raw'].map(k=>
 '<button '+listLink(k)+'><small>'+lists[k]+'</small><strong>'+ (k==='common'&&!s.common?'—':fmt(s.counts[k]))+'</strong></button>').join('')+'</div>'+
 hint('各清单可重叠，不能直接相加。'+(s.common?'跨模型共性使用 '+s.models.length+' 份预测，距离 < '+s.common.far+' m，至少 '+s.common.minFrames+' 帧。':'单模型归档不能判断跨模型共性。')))+
 block('场景漏分分布',table(['场景','帧数','真值点','漏分点','召回率','峰值帧'],s.scenesTable.slice(0,8).map((r,i)=>[
 r.fn?jump(smallScene(r.scene),'frames',i):esc(smallScene(r.scene)),r.frames,fmt(r.gt),fmt(r.fn),pc(pct(r.tp,r.gt)),r.peakFrame??'—']))+
 hint('峰值帧按所选类别合计漏分点数确定。'+(s.scenes>8?'表中显示前 8 个场景，全部场景见 JSON。':'')));
}
export function slices(s){
 const peak=s.grouped.slice(0,7).filter(x=>x.gt).sort((x,y)=>y.fn-x.fn)[0];
 const lows=s.grouped.slice(0,7).filter(x=>x.gt).sort((x,y)=>x.recall-y.recall)[0];
 const ranking=s.joint.filter(x=>x.fn);
 const big=ranking.findIndex(r=>r.observations>=30);
 const idx=big>=0?big:0,j=ranking[idx];
 const pointChart=(lo,hi)=>bars(s.grouped.slice(lo,hi).map((b,i)=>[b.label+(lo===0?' m':''),b.recall,pc(b.recall)]));
 const note=peak&&peak.fn?'漏分点数集中在 '+peak.label+' m（'+fmt(peak.fn)+' 点）。'+lows.label+' m 召回最低，为 '+pc(lows.recall)+'，该组含 '+fmt(lows.gt)+' 个真值点。'+(lows.gt<100?'该组不足 100 个真值点，需复核更多样本。':''):'未发现有证据的距离段漏分。';
 return block('逐点分类表现',table(['类别','真值点','命中','漏分','误报','IoU','精确率','召回率','F1'],subset(s).map(v=>[link(v.name,'data-class="'+v.c+'"'),...['gt','tp','fn','fp'].map(k=>fmt(v[k])),...['iou','precision','recall','f1'].map(k=>pc(v[k]))]))+pointBasis(s))+
 group(block('三维距离 · 召回率',pointChart(0,7)+hint(note))+
 block('方位与高度 · 召回率',pointChart(7,15)+hint('按点统计，不同维度不能相加。')))+
 block('错分方向',bars(Object.entries(s.impact).map(([k,v])=>[k,v,fmt(v),null,'warm']),Math.max(1,...Object.values(s.impact)))+
 hint('交通参与者按语义类别定义，可包含停放车辆。环境包含地面和静态设施。')+
 table(['真值 → 预测','错分点','占本类漏分','方向'],s.pairs.slice(0,10).map((p,i)=>[jump(p.from+' → '+p.to,'pairs',i),fmt(p.points),pc(p.share),p.direction])))+
 block('距离 × 速度 × 实例点数', (j?statement('复核',jump(j.category+' · '+j.distance+' m / '+j.speed+' / '+j.density+' 点','joint',idx)+' 在 '+fmt(j.observations)+' 次实例观测中有 '+fmt(j.allMissed)+' 次全漏。建议固定距离后再比较点数档，排查是否与稀疏观测相关。'):'')+
 hint(fmt(s.cohort.observations)+' 次实例观测 · '+fmt(s.joint.length)+' 个非空分组。按漏分数展示前 10 组，* 表示不足 30 次观测。按水平距离分组，速度档按类别定义。')+
 table(['类别','距离 m','速度','点数','观测','全漏率','召回率','漏分点'],s.joint.slice(0,10).map((g,i)=>[g.fn?jump(g.category,'joint',i):g.category,g.distance,g.speed,g.density,fmt(g.observations)+(g.observations<30?' *':''),pc(g.missRate),pc(g.recall),fmt(g.fn)])));
}
export function temporal(s){
 const x=s.incidents,c=s.cohort,r=s.recovery,u=s.common;
 const lead=s.examples.events[0],v=s.examples.recovery[0],h=s.examples.common[0];
 const sample=lead?'同一实例的连续观测有关联。前五个目标贡献了 '+pc(x.topFiveShare)+' 的事件漏分点。'+(x.topFiveShare>=50?'建议先抽查不同实例，避免少量长轨迹主导结论。':'优先在不同轨迹上复核。'):'当前条件没有完整命中的归并事件。';
 return block('时序归并与覆盖',kpis([['归并前',fmt(x.rawCount),'重叠可重复'],['归并后',fmt(x.count),fmt(x.targets)+' 个目标'],['复核条目减少',pc(x.reduction),'按片段计数'],['漏分覆盖',pc(x.coverage),fmt(x.missed)+' 个去重漏点']])+
 hint('分母为所选帧段与类别的全部漏分点，包含未关联到实例的点。'+sample)+
 (lead?statement('事件',jump(smallScene(lead.scene)+' / '+lead.first+'–'+lead.last,'events')+' 有 '+lead.raw+' 个重叠片段，去重后漏分 '+fmt(lead.errors)+' 点。'):'')+
 (u?statement('共性',u.count+' 段涉及 '+u.targets+' 个目标、'+u.scenes+' 个场景。'+(h?jump('复核最长片段','common')+'，先核对多份预测所用真值是否一致，再检查可见点数与背景混淆。':'')):'')+
 hint(definitions.events+' '+definitions.common))+
 group(block('动静态错分 · 复核优先级',bars(s.risk.priority.map(([n,v])=>[n,v,fmt(v),null,'warm']),Math.max(1,...s.risk.priority.map(r=>r[1])))+hint(gate+topGate))+
 block('疑似遮挡后的恢复',bars([['点数骤降',r.possible,fmt(r.possible)],['点数恢复',r.restored,fmt(r.restored)],['稳定命中',r.confirmed,fmt(r.confirmed)]],r.possible)+
 hint('已确认样本的延迟中位数 '+(r.median_s==null?'—':r.median_s+' s')+'。未恢复或观察不足者不计为零。'+definitions.recovery)+
 (v&&v.recovery.delay_s!=null?statement('案例',jump('查看最长延迟','recovery')+' · 点数于 '+v.recovery.restored+' 帧恢复，稳定起点 '+v.recovery.stable+' 帧，确认帧 '+v.recovery.confirmed+'。'):'')))+
 block('行为条件',table(['行为候选','观测数','真值点','漏分点','召回率','全漏率'],s.behavior.map(b=>[link(b.behavior,'data-behavior="'+esc(b.tag)+'"'),fmt(b.observations),fmt(b.gt),fmt(b.fn),pc(b.recall),pc(b.missRate)]))+
 hint('共 '+fmt(c.targets)+' 个关联目标，行为可重叠。点击行为按逐帧条件重新筛查。横穿、遮挡均为候选，不等于人工标注。'))+
 block('诊断规则命中','<div class="srules">'+s.rules.map(r=>'<button data-rule="'+r.rule+'"><span>'+String(r.rule).padStart(2,'0')+'　'+r.name+'</span><b>'+fmt(r.count)+'</b></button>').join('')+'</div>'+hint('前 16 项检索完整落入范围的原始片段，可多重命中。第 17 项按观测重新分段，不纳入原始片段合计。'));
}
export function recommendation(s){return riskList(s)}
const hues=['#16847c','#5273ad','#b77a42'];
const label=(v,i)=>'<span class="slegend" style="--color:'+hues[i]+'">'+names[v.dataset]+'</span>';
const heatColor=p=>p==null?'var(--da-bg)':'hsl(185 34% '+(97-64*p/100)+'%)';
// Keep missing distances as gaps, including in printed reports.
function curve(scope,title,value,unit,ceiling,kind){
 const sets=scope.map(s=>s[kind].map(value)),ticks=scope[0][kind].map(r=>kind==='distance'?r.label:r.stride);
 const top=ceiling||Math.max(1,...sets.flat().filter(v=>v!=null));
 const x=i=>54+i*372/(ticks.length-1),y=v=>164-140*v/top;
 const axis=(v,i)=>'<path d="M48 '+y(v)+'H435" stroke="var(--line)"/><text x="42" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(+v.toFixed(1))+'</text>';
 const lines=sets.map((arr,i)=>{
  const d=arr.map((v,j)=>v==null?'':(arr[j-1]==null?'M':'L')+x(j)+' '+y(v)).join(' ');
  const pts=arr.map((v,j)=>v==null?'':'<circle r="4.2" cx="'+x(j)+'" cy="'+y(v)+'" fill="'+hues[i]+'" stroke="var(--paper)"><title>'+names[scope[i].dataset]+' · '+ticks[j]+(kind==='distance'?' m':' 帧取一帧')+' · '+fmt(v)+unit+'</title></circle>').join('');
  return '<path d="'+d+'" stroke="'+hues[i]+'" fill="none" stroke-width="2.3"/>'+pts;
 }).join('');
 return '<div><h3>'+title+'</h3><svg class="scurve" viewBox="0 0 458 201" role="img" aria-label="'+title+'">'+[0,top/4,top/2,3*top/4,top].map(axis).join('')+
  ticks.map((v,i)=>'<text x="'+x(i)+'" y="187" text-anchor="middle">'+v+'</text>').join('')+lines+'</svg></div>';
}
function curves(scope){
 return '<div class="skey">'+scope.map(label).join('　')+'</div>'+group(
  curve(scope,'单目标点数中位数 · 距离 (m)',r=>r.size.p50,' 点',0,'distance')+
  curve(scope,'点级召回率 (%) · 距离 (m)',r=>r.recall,'%',100,'distance'));
}
function cadence(scope){
 const examples=scope.filter(s=>s.review[0].episodes);
 return block('抽帧复核会漏掉多少完全漏分片段？',
  group(curve(scope,'片段遗漏比例 (%) · 每 N 帧取 1 帧',r=>r.hiddenPct,'%',100,'review')+
  '<div><div class="skey">'+scope.map(label).join('　')+'</div>'+
  table(['归档','原片段','隔 1 帧','每 5 帧取 1 帧'],scope.map(r=>[names[r.dataset],fmt(r.review[0].episodes),pc(r.review[1].hiddenPct),pc(r.review[3].hiddenPct)]))+
  hint(examples.length?'短时失效容易被间隔抽查跳过。先用完整序列挖掘，再看定位帧和相邻帧。':'当前没有满足条件的完全漏分片段。')+'</div>')+
  hint('按同一目标连续零命中分段。每 N 帧保留一帧，遍历所有起始偏移，平均计算没有一帧被抽中的原片段占比。保持预测不变，衡量复核遗漏，不代表雷达降频后的模型表现。'),'scadence');
}
function heatMap(cells,attrs){
 const show=v=>v==null?'—':v===0?'0%':v===100?'100%':v<1?'&lt;1%':v>99?'&gt;99%':Math.round(v)+'%';
 return '<div class="sheat"><span>米</span>'+cells.slice(0,6).map(x=>'<span>'+x.density+'</span>').join('')+cells.map((v,g)=>{
  const desc=esc(v.distance+' m · '+v.density+' 点 · '+v.miss+' / '+v.n+' 次全漏 · '+pc(v.missPct));
  return (g%6===0?'<span>'+v.distance+'</span>':'')+'<button '+attrs(g)+' style="background:'+heatColor(v.missPct)+';color:'+(v.missPct==null?'inherit':v.missPct>79?'#fff':'#11363b')+'" title="'+desc+'" aria-label="'+desc+'" '+(!v.n?'disabled':'')+'>'+show(v.missPct)+'<small>'+(v.n?fmt(v.n):'')+'</small></button>';
 }).join('')+'</div>';
}
export function sampling(s){
 const a=s.sampling;
 if(!a?.total.n)return block('采样分析',hint('所选类别与范围内没有关联目标观测。可在「错误分布」查看逐点结果。'));
 const set=[{...a,dataset:s.dataset}];
 const worst=a.cells.filter(r=>r.n>=30).sort((x,y)=>y.missPct-x.missPct||y.n-x.n)[0];
 return block('采样与漏分 · '+a.category,kpis([['帧点数中位数',fmt(a.framePoints.p50),'原始归档帧'],['帧间隔中位数',a.interval_s.n?fmt(a.interval_s.p50)+' s':'—','同场景相邻评测帧'],['单目标点数中位数',fmt(a.total.size.p50),fmt(a.total.n)+' 次关联观测'],['实例帧全漏率',pc(a.total.missPct),fmt(a.total.miss)+' 次完全漏分']])+
 curves(set)+hint('本页聚焦 '+a.category+'，可在顶部切换类别。采样间隔反映有评测结果的帧，不能反推原始雷达频率。曲线缺口表示无观测。'))+
 block('距离 × 单目标真值点数 · '+a.category,
 heatMap(a.cells,g=>'data-cell="'+g+'"')+
 hint('每格显示全漏率和实例帧观测数。点击有样本的格子复核原始证据。')+
 (worst?statement('排查',worst.distance+' m、'+worst.density+' 点的全漏率为 '+pc(worst.missPct)+'（'+fmt(worst.miss)+' / '+fmt(worst.n)+'），在至少 30 次观测的分组中最高。建议对照同一距离内的相邻点数档，再抽查标注和背景混淆。'):hint('各格均不足 30 次观测，暂不排序。')))+cadence(set);
}


export function compareCharts(res){
 const {scope,bins,match,cls,weight}=res;
 const ordered=scope.filter(v=>v.total.n).slice().sort((x,y)=>y.total.missPct-x.total.missPct),h=ordered[0];
 const byColumn=(name,get,unit='')=>{
  const max=Math.max(1,...scope.map(get));
  return '<div><h3>'+name+'</h3>'+scope.map((s,i)=>'<div class="scompare">'+label(s,i)+'<b>'+fmt(get(s))+unit+'</b>'+bar(get(s),max,'set'+i)+'</div>').join('')+'</div>';
 };
 const best=match.filter(x=>x.weight).sort((x,y)=>y.weight-x.weight)[0];

 const launch=(i,g)=>'data-drill="'+i+'" data-bin="'+g+'"';
 const heat=scope.map((s,i)=>'<div><h3>'+label(s,i)+'</h3>'+heatMap(match.map(x=>x.cells[i]),g=>launch(i,g))+'</div>').join('');
 const ratios=scope.map((v,i)=>[names[v.dataset],fmt(v.total.n),pc(v.total.missPct),fmt(v.covered),pc(v.coverage),pc(v.adjustedMissPct)]);
 return kpis([['验证范围',fmt(res.frames)+' 帧',scope.length+' 套独立归档'],['全帧有效点',fmt(res.points),'每套数据只计一次'],['共同语义类别',equivalents[cls],scope.map(s=>s.category).join(' / ')],['可对照分组',bins+' / 42','每库每格 ≥ '+res.min+' 次观测']])+
 block('不同采样条件下，哪些目标更容易漏分？',
  (ordered.length>1?statement('现象',names[h.dataset]+' 的关联'+equivalents[cls]+'全漏率最高，为 '+pc(h.total.missPct)+'（'+fmt(h.total.miss)+' / '+fmt(h.total.n)+' 次观测）。其中 '+pc(h.total.sparsePct)+' 的观测只有 1–10 个点。下方按相同距离与点数档对照。'):hint('共同类别观测不足，无法排序。'))+
  '<div class="smeasures">'+byColumn('归档点数中位数 / 帧',s=>s.framePoints.p50)+byColumn('相邻评测帧间隔中位数',s=>s.interval_s.p50,' s')+byColumn('单目标点数中位数',s=>s.total.size.p50)+'</div>'+
  hint('相邻间隔仅取同场景连续的评测帧。归档帧间隔受关键帧选取影响，不能反推雷达原始扫描频率。帧点数也受有效回波、裁剪和预处理影响。'))+
 block('距离与实例点数 · 全漏率', '<div class="sheats" style="--sets:'+scope.length+'">'+heat+'</div>'+
 hint('行是水平距离，列是单个实例的真值点数。每格上行为全漏率，下行为观测数，— 表示无样本。点击任意有样本的格子进入单库复核。')+
 (best?statement('同档',best.distance+' m、'+best.density+' 点条件下，'+scope.map((s,i)=>link(names[s.dataset]+' '+pc(best.cells[i].missPct),launch(i,match.indexOf(best)))+'（'+best.cells[i].miss+'/'+best.cells[i].n+'）').join('，')+'。'):''))+
 block('控制距离与点数分布后',table(['数据集','观测数','原始全漏率','入组观测','覆盖率','标准化全漏率'],ratios)+
 hint(bins?'仅保留每库都有至少 '+res.min+' 次观测的格子。各库使用相同权重，取每格最小样本量，权重合计 '+fmt(weight)+'。标准化值是各格全漏率的加权平均。':'没有满足最低样本量的共同分组，不给出标准化全漏率。')+
 (bins?statement('覆盖','可对照分组仅覆盖各库 '+pc(Math.min(...scope.map(s=>s.coverage)))+' 至 '+pc(Math.max(...scope.map(s=>s.coverage)))+' 的观测。结果只适用于这些距离与点数档，不能外推到未入组的目标。'):'')+
 statement('解读','标准化仅平衡已观测的距离和点数分布。实例关联、视场、类别定义、训练权重和采样策略仍可能不同。若要验证传感器影响，应固定场景与模型，对同一帧做受控抽稀后重新推理。'))+
 block('同距离下的点数和召回',curves(scope)+table(['距离 m',...scope.map(v=>names[v.dataset]+' · 点数 / 召回')],scope[0].distance.map((d,j)=>[d.label,...scope.map((s,i)=>{
   const r=s.distance[j];return r.n?link(fmt(r.size.p50)+' / '+pc(r.recall),launch(i,-1-j)):'—';
 })]))+hint('单个目标真值点数中位数 / 关联实例的点级召回率。全漏率按实例帧统计。'))+
 cadence(scope)+block('评测范围与可比性',table(['归档','评测模型','帧数','总体 mIoU','观测目标','全漏次数'],scope.map((s,i)=>[link(names[s.dataset],launch(i,99)),esc(short(s.model)),fmt(s.frames),pc(s.miou),fmt(s.targets),fmt(s.total.miss)]))+
 hint('nuScenes 使用标注框关联，SemanticKITTI 使用原生实例 ID，Waymo 根据聚类与位姿估计关联，极稀疏目标可能未关联。保留每库自身的类别体系与 mIoU，不跨库求平均。'));
}
