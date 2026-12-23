import {points,unpack,camera,draw,controls} from './cloud.js?v=122407';
import {pc,fmt,names,short,pct,tagName} from './archive.js?v=122306';
import {esc,table} from './report.js?v=122407';
import {lists,definitions,btn,hint,smallScene} from './scan-charts.js?v=122407';

export const options=(data,val)=>Object.entries(data).map(([k,v])=>'<option value="'+esc(k)+'"'+(k===String(val)?' selected':'')+'>'+esc(v)+'</option>').join('');
import {annotation} from './road-view.js?v=122407';
const showNum=(n,unit='')=>n==null?'—':fmt(n)+unit;
const ids=(name,options)=>'<select id="'+name+'">'+options+'</select>';
export const listQuery=(list,rule=0,sort='')=>({list,rule,sort});
export function queueView(s,query,res,offset,index){
 const {list,rule,sort}=query;
 const values=Object.fromEntries(Object.entries(lists).filter(([k])=>s.counts[k]!=null).map(([k,v])=>[k,v+'　'+fmt(s.counts[k])]));
 const rules=Object.fromEntries([[0,'全部规则'],...s.rules.slice(0,16).map(x=>[x.rule,x.name])]);
 return '<div class="srow"><h2>案例复核</h2>'+ids('slist',options(values,list))+
  (list==='raw'?ids('srule',options(rules,rule)):'')+ids('ssort',options({'':'默认排序',errors:'错误量降序',frames:'帧数降序',duration:'时长降序',near:'距离升序',time:'帧序'},sort))+
  '<span class="spush">'+btn('CSV','data-save="csv"')+btn('JSON','data-save="json"')+'</span></div>'+
  hint(definitions[list])+hint('导出范围为此清单的全部 '+fmt(res.total)+' 条记录。'+(s.dataset==='waymo'?'Waymo 轨迹 ID 为估计关联。':''))+
  (res.total&&res.items.some(v=>v.uid)?'<div class="srow"><input id="suid" aria-label="按实例定位" placeholder="实例 ID 或唯一前缀">'+btn('定位实例','id="sfindid"')+'</div>':'')+
  (res.total?'<div id="sdetail"></div>'+table(['序号','场景 / 类别','实例','帧段','跨度','错误量','定位帧'],res.items.map((v,j)=>{
   const i=j+offset;return [btn(i+1,'data-pick="'+i+'" aria-pressed="'+(i===index)+'"'),
    btn(smallScene(v.scene)+' / '+v.category,'data-pick="'+i+'"'),esc(v.uid?.slice(0,8)||'整帧'),v.first+'–'+v.last,
    v.duration_s.toFixed(2)+' s',fmt(v.errors),btn(v.worst,'data-pick="'+i+'"')];
  }))+ '<div class="srow sright">'+btn('上一页','data-pick="'+(offset-10)+'"'+(offset?'':' disabled'))+
  (offset+1)+'–'+(offset+res.items.length)+' / '+fmt(res.total)+btn('下一页','data-pick="'+(offset+10)+'"'+(offset+10<res.total?'':' disabled'))+'</div>':
  '<div class="sempty">当前没有匹配的记录。可切换清单或调整筛选条件。</div>');
}
export function insight(ev){
 const r=ev.current,d=ev.case;
 if(d.ghost)return '真值 '+esc(d.category)+' → '+esc(d.ghost.to)+'。同一米格累计 '+fmt(d.errors)+' 点，峰值帧 '+fmt(d.ghost.peak)+' 点。路径带内 '+fmt(d.ghost.inside)+' / '+fmt(d.ghost.eligible)+' 个可评估点。按每个观测时刻重建路径。';
 if(r.absent)return '当前帧没有该目标的关联观测。不可把缺失的观测记成全漏。';
 const top=r.predictions.filter(x=>x[0]!==r.category)[0];
 const text=top?'其中 '+fmt(top[1])+' 点分入 '+esc(top[0])+'。':'';
 const main=d.recovery?'点数恢复 '+(d.recovery.restored??'未观察到')+'，稳定起点 '+(d.recovery.stable??'未确认')+'，延迟 '+showNum(d.recovery.delay_s,' s')+'。':
  d.pair?'该帧从 '+d.category+' 到 '+d.pair.to+' 的错分为 '+fmt(d.pair.count)+' 点。':
  r.gt&&r.tp===r.gt?'当前目标全部命中。沿时间轴复核相邻帧，区分稳定命中与短暂恢复。':
  d.sustained_s>=.5?'持续错入环境 '+showNum(d.sustained_s,' s')+'。建议对照目标轨迹及相邻帧检查障碍物语义是否连续丢失。':
  d.focusGT<=10?'定位帧关联点稀少，先与同距离、点数更多的观测对照，避免误判为距离效应。':
  d.focusHits===0?'定位帧无命中。检查邻帧是否持续分入同一背景或相似类别，再核对标注与预测的点序。':
  '可切换真值和预测，区分边界误分与整目标失效。';
 return '当前帧真值 '+fmt(r.gt)+'，命中 '+fmt(r.tp)+'，漏分 '+fmt(r.fn)+'，召回 '+pc(r.recall)+'。'+text+main;
}
export function view(ev,mode,local){
 const d=ev.case,r=ev.current;
 const locate=new URLSearchParams({d:ev.ds,c:d.category,u:d.uid||'',s:d.scene,f:r.frame,m:ev.mi,l:ev.first,h:ev.last});
 return '<div class="srow"><strong>'+esc(d.category)+' · '+esc(smallScene(d.scene))+' / '+r.frame+'</strong><small title="'+esc(d.uid)+'">'+(d.uid?'#'+esc(d.uid.slice(0,10)):'整帧')+'</small>'+
  (local?'':'<a class="slink spush" href="#inspect/'+locate+'">在工作台打开 ↗</a>')+'</div>'+
  annotation(ev)+(ev.road?hint('蓝带 · 实驶路径　虚线 · 未来段　黄 · 目标轨迹　'+(ev.road.offset!=null?'距路径 '+ev.road.offset.toFixed(2)+' m':'')):'')+
  '<div class="sviewer"><div class="scloud"><canvas id="spoints"></canvas><div class="srow">'+ids('spaint',options({diff:'正误对照',gt:'真值',pred:'预测',all:'整帧错误'},mode))+
  btn('聚焦','id="sfocus"')+btn('俯视','id="sbev"')+(ev.road?btn('轨迹对齐','id="salign" aria-pressed="true"'):'')+'</div><small id="squality">读取点云…</small></div>'+
  '<div class="sside">'+hint('第 '+d.first+'–'+d.last+' 帧　·　定位 '+d.worst+' 帧')+'<p>'+insight(ev)+'</p>'+
  (r.distance_m!=null?hint('水平距离 '+r.distance_m.toFixed(2)+' m　速度 '+showNum(r.speed_mps,' m/s')+'　接近 '+showNum(r.closing_mps,' m/s')):'')+
  hint(esc(d.rules?.join(' · ')||d.priority||''))+
  table(['预测去向','点数'],(r.predictions||[]).slice(0,4).map(([n,v])=>[esc(n),fmt(v)]))+'</div></div>'+
  '<div class="srow">'+btn('‹','id="sprev" aria-label="上一帧"'+(r.frame<=ev.first?' disabled':''))+
  '<input aria-label="复核帧" type="range" id="sframe" min="'+ev.first+'" max="'+ev.last+'" value="'+r.frame+'">'+
  btn('›','id="snext" aria-label="下一帧"'+(r.frame>=ev.last?' disabled':''))+btn('定位帧','data-seek="'+d.worst+'"')+'</div>'+
  '<div class="sstrip">'+ev.frames.map(([n,gt,tp,p])=>'<button data-seek="'+n+'" aria-pressed="'+(n===r.frame)+'" title="'+(gt?tp+'/'+gt:'无目标观测')+'"><i style="height:'+Math.max(2,(p??0)*.32)+'px;background:'+(p==null?'var(--da-line)':p<50?'var(--da-badbar)':'var(--da-goodbar)')+'"></i>'+n+'</button>').join('')+'</div>'+
  (ev.comparison?'<details><summary>当前帧各模型命中情况</summary>'+table(['模型','命中 / 真值','召回率','预测类别'],ev.comparison.map(([m,tp,gt,ps])=>[esc(short(m)),fmt(tp)+' / '+fmt(gt),pc(pct(tp,gt)),esc(ps.map(p=>p.join(' × ')).join('、'))]))+'</details>':'');
}
export async function paintProof(canvas,ev,pack,cam,mode,interactive=false){
 const {f,c,id,ds,track,meta:m,mi}=ev;
 const a={ds,m,mi,at:(i)=>track.find(t=>t[0]===i),track:()=>track,continuous:(i,j)=>j===i+1};
 let cloud;
 if(pack){
  if(!pack.geometry)throw Error('计数包没有点云。请打开含 3D 的 .dascan 文件。');
  cloud=unpack(await pack.part(String(f),true),0,m.models.length);
  if(cloud[0].length!==ev.rawCount)throw Error('点云长度校验未通过');
 }else{
  a.frames={[f]:[null,null,null,ev.rawCount]};
  const fallback=()=>points(a,f,false);
  if(interactive){
   const full=points(a,f,true).catch(()=>null);
   cloud=await Promise.race([full,new Promise(r=>setTimeout(()=>r(null),4000))])||await fallback().catch(()=>full);
  }else cloud=await fallback();
 }
 if(!cloud)throw Error('点云未加载。');
 const focus=a.at(f);
 if(focus){
  let gt=0,tp=0;
  for(let j=0;j<cloud[3].length;j++)if(cloud[3][j]===focus[3]&&cloud[4][j]===c){
   gt++;tp+=Number(cloud[5+mi][j]===c);
  }
  if(gt!==ev.current.gt||tp!==ev.current.tp)throw Error('实例点数与归档不一致，已暂停绘制。');
 }
 if(ev.poses)a.frames=ev.poses;
 const drawNow=()=>draw(canvas,cam,{a,cloud,f,c,id,mi,mode,mark:mode==='diff'&&ev.ghost?{cls:c,to:ev.ghost.pred,...ev.ghost}:mode==='diff'&&ev.case.pair?{cls:c,to:m.names.indexOf(ev.case.pair.to)}:null,align:!!ev.road&&cam.align!==false,road:ev.road});
 drawNow();
 return {draw:drawNow,quality:(ev.rawCount===cloud[0].length?'完整':'预览')+' · '+fmt(cloud[0].length)+' / '+fmt(ev.rawCount)+' 点',
  observer:interactive?controls(canvas,cam,drawNow):null};
}
export function download(file,blob){
 const url=URL.createObjectURL(blob),el=document.createElement('a');
 el.download=file;el.href=url;el.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
