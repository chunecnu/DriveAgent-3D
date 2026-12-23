import {points,unpack,camera,controls,draw,colors} from './cloud.js?v=122407';
import {short,fmt,pc} from './archive.js?v=122306';
import {btn,block,hint} from './scan-charts.js?v=122407';
import {options} from './scan-view.js?v=122407';
import {esc} from './report.js?v=122407';

// A bounded read-ahead queue only. Point buffers never go into the chat state.
export function replay(root,s,frames,m,mi,local,call,onFrame){
 if(!frames.length||!s.hasPoints){
  root.innerHTML=block('点云回放',hint(s.hasPoints?'当前帧段为空。':'已打开计数归档。请使用「打开本机归档」选择带 3D 的文件。'));
  return {destroy(){},seek(){throw Error('没有可播放的点云。')}};
 }
 const $=id=>root.querySelector('#'+id),firstByScene=new Map(),cache=new Map();
 frames.forEach((v,i)=>{if(!firstByScene.has(v[1]))firstByScene.set(v[1],i)});
 const sel=(k,data,v)=>'<select id="'+k+'">'+options(data,v)+'</select>';
 const cls=s.scope.categories.length===1?m.names.indexOf(s.scope.categories[0]):m.names.findIndex(n=>/^(person|pedestrian)$/.test(n));
 const others=Object.fromEntries(m.models.map((v,i)=>[i,short(v)]).filter(([i])=>i!==mi));
 root.innerHTML=block('连续回放','<div class="srow rjumps">'+
  sel('rpScene',Object.fromEntries([...firstByScene].map(([n,j])=>[j,n])),0)+
  '<small>'+firstByScene.size+' 个场景 · '+fmt(frames.length)+' 帧</small>'+
  btn('选择多个场景及帧段','id="sscenes" class="spush"')+'</div>'+
  '<div class="srow rjumps">'+sel('rpMode',{gt:'语义真值',pred:'模型预测',all:'整帧错误',diff:'类别正误',mark:'类别高亮',...(m.models.length>1?{changed:'模型差异'}:{})},'gt')+
  sel('rpRef',others,Object.keys(others)[0])+sel('rpClass',m.names,Math.max(0,cls))+
  '<small id="rpMetric"></small></div><div class="scloud rplayer"><canvas id="rpCanvas"></canvas>'+
  '<div class="srow">'+sel('rpView',{bev:'BEV 俯视',orbit:'自由视角',chase:'第三人称 · 跟车'},'bev')+btn('复位','id="rpReset"')+'</div></div>'+
  '<div class="srow rjumps">'+btn('‹','id="rpPrev" aria-label="上一帧"')+btn('播放','id="rpPlay"')+btn('›','id="rpNext" aria-label="下一帧"')+
  '<input type="range" aria-label="连续帧" id="rpSlider" min="0" max="'+(frames.length-1)+'" value="0"><b id="rpCounter"></b>'+
  sel('rpRate',{'.5':'0.5×',1:'1×',2:'2×',4:'4×'},1)+'</div><p id="rpStatus"></p><div class="rkey" id="rpLegend"></div>'+
  hint('拖动旋转，Shift 拖动平移，滚轮缩放。按所选场景的原始顺序逐帧播放，场景边界重新起算。切换模型使用顶部选择器。'));
 const canvas=$('rpCanvas'),cam=camera(),a={ds:s.dataset,m,mi,at:()=>null};
 let scrub,alive=true,token=0,running=false,timer,at=0,loaded=-1,cloud;
 function fetchAt(i){
  if(!cache.has(i)){
   const [f,,,,count]=frames[i],a1={...a,frames:{[f]:[null,null,null,count]}};
   const promise=(local?local.part(String(f),true).then(buf=>unpack(buf,0,m.models.length)):
    points(a1,f,true).catch(()=>points(a1,f,false))).then(data=>{
     if(local&&data[0].length!==count)throw Error('点云数量不一致');
     return data;
    });
   cache.set(i,promise);
   promise.catch(()=>{if(cache.get(i)===promise)cache.delete(i)});
  }
  return cache.get(i);
 }
 function paint(){
  if(!alive||!cloud)return;
  const mode=$('rpMode').value,c=+$('rpClass').value;
  draw(canvas,cam,{a,f:frames[loaded][0],id:-1,c,cloud,mode,ref:+$('rpRef').value,track:false,mark:mode==='mark'?{cls:c}:null});
 }
 function reset(){
  const view=$('rpView').value;
  Object.assign(cam,camera(),view==='bev'?{top:true,yaw:0}:view==='chase'?{yaw:0,tilt:.34,py:canvas.clientHeight*.23,zoom:1.5}:{});
  paint();
 }
 reset();
 const observer=controls(canvas,cam,paint);
 function stop(){
  running=false;clearTimeout(scrub);clearTimeout(timer);if(alive)$('rpPlay').textContent='播放';
 }
 async function go(i){
  if(!alive||i<0||i>=frames.length)return;
  clearTimeout(timer);clearTimeout(scrub);
  const my=++token,start=performance.now(),c=+$('rpClass').value;
  const [f,scene,n,t,count]=frames[i];at=i;
  for(const j of cache.keys())if(j<i-1||j>i+2)cache.delete(j);
  $('rpSlider').value=String(i);
  $('rpStatus').textContent='读取第 '+n+' 帧…';
  try{
   const [buf,ev]=await Promise.all([fetchAt(i),call({kind:'play',f,c})]);
   if(!alive||my!==token)return;
   loaded=i;cloud=buf;paint();onFrame(ev);
   $('rpScene').value=firstByScene.get(scene);
   $('rpPrev').disabled=!i;$('rpNext').disabled=i===frames.length-1;
   $('rpCounter').textContent='第 '+n+' 帧';
   $('rpStatus').textContent=scene+'　·　'+(i+1)+' / '+fmt(frames.length)+'　·　'+(buf[0].length===count?'完整点云':'预览')+' '+fmt(buf[0].length)+' / '+fmt(count)+' 点';
   const v=ev.current;
   $('rpMetric').textContent='真值 '+fmt(v.gt)+' · 命中 '+fmt(v.tp)+' · 召回 '+pc(v.recall);
   for(const j of cache.keys())if(j<i-1||j>i+2)cache.delete(j);
   for(let j=i+1;j<=Math.min(frames.length-1,i+2);j++)fetchAt(j);
   if(running){
    const next=frames[i+1];if(!next)return stop();
    const dt=(next[1]===scene?next[3]-t:.5)*1000/Number($('rpRate').value);
    timer=setTimeout(()=>go(i+1),Math.max(0,dt-(performance.now()-start)));
   }
  }catch(e){
   if(alive&&my===token){stop();cloud=null;canvas.width=canvas.width;$('rpStatus').textContent=e.message}
  }
 }
 function legend(){
  const v=$('rpMode').value;$('rpRef').hidden=v!=='changed';
  $('rpLegend').innerHTML=['gt','pred'].includes(v)?m.names.map((name,i)=>'<span><b style="background:'+colors[i]+'"></b>'+esc(name)+'</span>').join(''):
   ({mark:'青色 · 真值类别',diff:'绿色 · 命中　橙色 · 漏分　黄色 · 误报',changed:'只显示预测有变化的点。绿色 · 当前模型正确　橙色 · 当前模型错误',all:'橙色 · 所有真值有效的错分点'})[v];
  paint();
 }
 const jump=i=>{stop();return go(i)};
 $('rpView').onchange=$('rpReset').onclick=reset;
 $('rpMode').onchange=$('rpRef').onchange=legend;
 $('rpClass').onchange=()=>jump(at);
 $('rpPlay').onclick=()=>{
  if(running)return stop();running=true;$('rpPlay').textContent='暂停';go(at===frames.length-1?0:at);
 };
 $('rpScene').onchange=e=>jump(+e.target.value);
 $('rpSlider').oninput=e=>{
  stop();token++;
  const i=+e.target.value;
  $('rpStatus').textContent='定位至 '+frames[i][1]+' · 第 '+frames[i][2]+' 帧…';
  scrub=setTimeout(()=>jump(i),65);
 };
 $('rpSlider').onchange=e=>jump(+e.target.value);
 $('rpPrev').onclick=()=>jump(at-1);$('rpNext').onclick=()=>jump(at+1);
 legend();
 return {ready:go(0),pause:stop,async seek(n){
  const i=frames.findIndex(v=>v[1]===frames[at][1]&&v[2]===n);
  if(i<0)throw Error('指定帧不在当前场景或所选范围内。');
  await jump(i);if(loaded!==i)throw Error('该帧没有成功加载。');
 },destroy(){stop();alive=false;observer.disconnect();cache.clear();cloud=null}};
}
