import {fmt,pct,pc} from './archive.js?v=122306';
import {esc,table,bar} from './report.js?v=122407';
import {btn,hint,block} from './scan-charts.js?v=122451';
import {tiles} from './road-view.js?v=122451';
import {branches,diagnosis} from './trace-core.js';

export function traceView(s,d,print=false){
 const z=s.trace,r=z.counter,n=s.counts.all,p=s.pair;
 const first=Object.entries(z.classes).filter(([,a])=>a.noBox).sort((a,b)=>b[1].noBox-a[1].noBox)[0];
 const example=diagnosis(d,s.focus);
 const buttons=print?'':'<div class="srow rjumps">'+Object.entries(branches).map(([key,label])=>btn(label+'　'+fmt(s.counts[key]),'data-jtopic="'+key+'" '+(s.counts[key]?'':'disabled'))).join('')+'</div>';
 const head=block('失效传播　·　'+(s.focus?'多帧':'单帧')+'输入',tiles([
  ['有语义证据',fmt(z.known),'无点 '+fmt(z.unknown)+' 个目标帧'],['召回 ≤ 50%',fmt(z.weak),pc(pct(z.weak,z.known))+' 有效观测'],
  ['低召回仍检出',fmt(z.retained),'仍保留 ID '+fmt(s.counts.covered)],['低召回且漏框',fmt(z.noBox),'可跟踪类无 ID '+fmt(z.blind)]
 ])+(first?'<p>先复核 <b>'+esc(first[0])+'</b>，这类有 '+fmt(first[1].noBox)+' 个目标帧同时漏框且语义弱，占全部双失效的 '+pc(pct(first[1].noBox,z.noBox))+'。先确认是否还保留在线 ID，再查看目标可见点和邻近目标。</p>':hint('当前无双失效证据。请检查类别和帧段。'))+
 (example?'<p class="lab-note"><b>当前目标　'+esc(d.scene)+' / '+d.n+'</b>　'+esc(example)+'</p>':'')+buttons+
 hint('分母为目标帧。ID 仅检查七个可跟踪类别。“仅换号”要求相邻两帧均检出、语义命中过半且在线 ID 不同。并发关系不能证明因果。'));
 const row=z.threshold.find(i=>i.cut===.25);
 const second=block('分数试验　·　保持原有框配对',table(['检出线','过线目标帧','占当前范围','其中语义弱','相对 0.45'],z.threshold.map(c=>[c.cut.toFixed(2),fmt(c.hits),bar(pct(c.hits,n)),fmt(c.weak),fmt(c.hits-s.overall.s[s.focus].hit)]))+
 '<p>将分数线降到 0.25，额外有 <b>'+fmt(row.hits-s.overall.s[s.focus].hit)+'</b> 个支持框过线。共有 '+fmt(z.lowSupport)+' 个低分支持框，其中 '+fmt(z.lowTrack)+' 个已有在线 ID。'+fmt(z.missing)+' 个未匹配到 ≥ 0.10 的同类框，单靠此区间的调分无法恢复。</p>'+
 hint('这是固定匹配下的敏感性检查。原始 NMS 前候选和低分误报不全，不能推断精确率、最佳阈值或 NMS 原因。'));
 const compare=block('对照证据　·　固定输入与替换中心',
 (p.pairs?'<p>冻结单帧框后，汽车 '+fmt(p.pairs)+' 个可比帧对中，旧版与双阈值分别换号 '+fmt(p.legacy)+'、'+fmt(p.dual)+' 次。消除 '+fmt(p.fixed)+' 次，新增 '+fmt(p.added)+' 次。'+(p.changed.length?'优先核对 '+esc(p.changed[0][0])+' 的 '+p.changed[0][1]+' 次新增。':'')+'</p>':hint('当前没有冻结检测的汽车帧对。'))+
 (print?'':'<div class="srow"><strong>中心距离上限</strong>'+[3,5,8].map(k=>btn(k+' m','data-jgate="'+k+'" aria-pressed="'+(k===r?.gate)+'"')).join('')+'</div>')+
 (r?.common?table(['几何回放 · '+r.gate+' m','连对','错连','未连','正确占比'],r.runs.map((a,i)=>[['预测中心','仅校正已匹配中心','全部真值中心'][i],fmt(a.correct),fmt(a.other),fmt(a.unlinked),bar(pct(a.correct,r.common))]))+
 '<p>同一批 '+fmt(r.common)+' 对汽车均在相邻两帧检出。只校正中心后恢复 '+fmt(r.restored)+' 对，同时损失 '+fmt(r.lost)+' 对。'+(r.restored?'这部分对定位偏差敏感，复核框中心是否在两车之间跳动。':'当前未见仅靠校正中心恢复的帧对。')+'</p>'+
 scenarios(r,print):hint('此范围没有连续两帧均检出的汽车对，无法进行中心替换实验。'))+
 hint('上表为独立几何基线。在世界坐标下按最近距离全局排序、一对一贪心连接相邻帧，保留同场干扰框。第三组替换为所有真值中心，仍只在共同帧对上计分。该结果不能代替原跟踪器指标。两份联合权重不同，历史扫描的独立影响尚需同权重对照。'));
 return head+second+compare;
}

function scenarios(r,print){
 const rows=[];
 for(const [k,label] of [['examples','恢复'],['lossExamples','损失']]){
  for(const [i,q] of r[k].slice(0,print?1:2).entries()){
   const desc=q.scene+' · '+q.n+' 帧';
   const distance=d=>d.toFixed(2)+' m';
   const link=v=>v===1?'正确':v<0?'错连':'未连';
   const reason=q.distance[0]>r.gate?'原中心超限':q.distance[1]>r.gate?'校正后超限':'核查邻车竞争';
   rows.push([label,print?esc(desc):btn(desc,'data-jprobe="'+i+'" data-jset="'+k+'" class="slink"'),
    distance(q.distance[0])+' → '+distance(q.distance[1]),link(q.values[0])+' → '+link(q.values[1]),reason]);
  }
 }
 return rows.length?table(['变化','定位后帧','同车帧间位移','关联结果','复核方向'],rows):'';
}
