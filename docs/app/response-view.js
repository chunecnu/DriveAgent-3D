import {fmt,pc,pct} from './archive.js?v=122306';
import {esc,table,bar} from './report.js?v=122407';
import {hint,block,btn} from './scan-charts.js?v=122451';
import {tiles} from './road-view.js?v=122451';
const val=(v,u='')=>v==null?'—':v.toFixed(2)+u;
export function responsePage(s,print=false){
 const a=s.response,c=a.counts,o=a.opts,first=s.examples.response[0],items=s.examples.response;
 const go=(k,t)=>btn(t+'　'+fmt(c[k]),'data-queue="'+k+'"'+(c[k]?'':' disabled'));
 const select=(k,name,values)=>'<label>'+name+'<select id="r'+k+'">'+values.map(v=>'<option '+(o[k]===v?'selected':'')+'>'+v+'</option>').join('')+'</select></label>';
 return block('从低召回到稳定识别', (print?'':'<div class="srow">'+select('seconds','观察窗口 / 秒',[1,2,3,5])+select('width','路径半宽与接近半径 / m',[1.5,2,2.5])+btn('重新计算','id="rapply" class="dprimary daction"')+'</div>')+
 tiles([['已确认恢复',fmt(c.response),fmt(a.valid)+' 段有起始观测'],['仍待确认',fmt(c.pending),'另缺起始证据 '+fmt(a.total-a.valid)+' 段'],['响应距离中位数',val(a.median,' m'),'P90　'+val(a.p90,' m')],['恢复延迟中位数',val(a.medianDelay,' s'),'只统计已确认片段']])+
 (first?'<p><b>优先核对 '+esc(first.scene)+' · '+esc(first.category)+'</b>。从第 '+first.first+' 帧低召回到第 '+first.response.start+' 帧进入稳定恢复，自车已行驶 '+val(first.response.meters,' m')+'，第 '+first.response.confirm+' 帧才确认。先检查恢复前的目标点数与主要错类，再查跟踪证据。</p>':hint('当前范围未观察到完整恢复，请检查窗口长度或未确认原因。'))+
 (print?'':'<div class="srow rjumps">'+go('response','按响应距离复核')+go('pending','未确认')+'</div>')+
 hint('每段以第一次低召回为锚点，之后连续 3 帧召回 > 50% 才确认，起点回记首帧。沿自车位姿逐段累加水平行程。跟随同一目标，恢复观测可超出初始实例条件。再次跌落、缺观测或窗口结束单列。距离不是制动距离。'))+
 block('实际路径与匀速外推　·　'+o.seconds+' 秒',table(['证据来源','命中 / 可评估','占比'],[
 ['实驶路径半宽 '+o.width+' m',fmt(c.inBand)+' / '+fmt(a.eligible),bar(pct(c.inBand,a.eligible))],
 ['带内且通过时差 ≤ 0.5 s',fmt(c.closePass)+' / '+fmt(a.eligible),bar(pct(c.closePass,a.eligible))],
 ['匀速进入 '+o.width+' m 圆域',fmt(c.forecast)+' / '+fmt(a.velocities),bar(pct(c.forecast,a.velocities))]])+
 (print?'':'<div class="srow rjumps">'+go('inBand','带内')+go('closePass','时间接近')+go('forecast','按进入时间复核')+btn('反向检查环境误报','data-sview="road"')+'</div>')+
 hint('用锚点及上一帧在世界系的相对位置估计匀速轨迹。DCA 是窗口内最近中心距离，TTC 代理是首次进入圆域的时间。实驶记录用完整未来窗口，位移不足 1 m 排除，仅唯一内部投影计算通过时差。三行可能重叠，无法据此断言碰撞或规划响应。'))+
 block('恢复与暴露按类别拆分',table(['类别','片段','确认','未确认','带内','时差近','外推进入'],a.rows.map(r=>[esc(r.category),r.n,r.confirmed,r.unconfirmed,r.inside,r.near,r.forecast]))+
 (items.length?table(['自车行程前三','帧段','恢复起点 / 确认','延迟','行程'],items.map((e,i)=>{
  const v=e.response;return [print?esc(e.category):btn(e.category+' · '+(i+1),'data-queue="response" data-index="'+i+'"'),e.first+'–'+e.last,v.start+' / '+v.confirm,val(v.delay,' s'),val(v.meters,' m')];
 })):hint('无已确认样本。'))+hint('路径按实际位姿事后复核。'+(s.dataset==='waymo'?'Waymo 关联由估计得到，请逐帧验证。':'')));
}
function timing(v,print){
 if(!v.steps?.length)return '';
 const ticks=v.steps.map(([n,t,x,g,h])=>{
  const color=2*h>g?'#277e76':'#bd784c';
  const label=n===v.start?'恢复':n===v.confirm?'确认':n===v.anchor?'起点':'';
  const title='第 '+n+' 帧，'+t+' 秒，自车行驶 '+x+' 米，命中 '+h+' / '+g+' 点';
  const text='<i style="height:'+Math.max(2,Math.round(h*34/g))+'px;background:'+color+'"></i><span>'+n+'</span><small>'+label+'</small>';
  return print?'<span>'+text+'</span>':'<button type="button" data-seek="'+n+'" title="'+title+'">'+text+'</button>';
 }).join('');
 return '<div class="rtiming">'+ticks+'</div>'+hint('柱高为逐帧召回。棕色 ≤ 50%，青色 > 50%。'+(print?'':'点击柱形可定位原始帧。'));
}
export function responseNote(ev,print){
 const v=ev.case.response,g=v.forecast,t=ev.road;
 const markers=[['低召回',v.anchor],['恢复起点',v.start],['确认',v.confirm],['最近',v.observedFrame]].filter(([,n])=>n!=null&&n>=ev.first&&n<=ev.last);
 return '<div class="rnote"><b>'+esc(v.status)+'</b>　'+(v.start!=null?'起点延迟 '+val(v.delay,' s')+'，自车行程 '+val(v.meters,' m')+'，恢复时目标距自车 '+val(v.effective,' m'):'只观察到 '+val(v.observedSeconds,' s')+' 内自车行驶 '+val(v.observedMeters,' m')+'，恢复时间未知。')+
 hint('锚点 '+v.anchor+'　·　'+v.projection+'　·　观测最近 '+val(v.observedMin,' m')+'　·　'+(g?'匀速 DCA '+val(g.dca,' m')+'，进入圆域 '+(g.ttc==null?'窗口内未进入':val(g.ttc,' s')):'无相邻速度')+(t?.offset!=null?'　·　当前距路径 '+val(t.offset,' m'):''))+
 timing(v,print)+'<div class="srow">'+markers.map(([name,n])=>print?name+' '+n:btn(name+' '+n,'data-seek="'+n+'"')).join('　')+'</div></div>';
}
