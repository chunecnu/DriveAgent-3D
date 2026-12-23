// Browser-only review of a local, counts-only file. No asset URLs or persistent storage.
function checked(data){
 const ok=(s)=>typeof s==='string'&&/^[a-zA-Z0-9_.-]{1,110}$/.test(s);
 if(data.format!=='driveagent-counts-v1'||!ok(data.model)||!data.sets?.length)throw Error();
 return {model:data.model,sets:data.sets.map(({uid,category,focus,frames})=>{
  if(uid!=null&&(!ok(uid)||!ok(category))||!frames?.length)throw Error();
  const rows=frames.map(([scene,frame,counts])=>{
   if(!ok(scene)||!Number.isSafeInteger(frame)||frame<0||!Object.keys(counts).length||
     Object.entries(counts).some(([k,v])=>!ok(k)||!Number.isSafeInteger(v)||v<=0||v>1e7))throw Error();
   const gt=Object.values(counts).reduce((x,y)=>x+y,0),tp=uid?(counts[category]||0):null;
   return uid?{scene,frame,gt,tp,fn:gt-tp,predictionCounts:counts}:{scene,frame,validPoints:gt,semanticGT:counts};
  });
  if(!rows.some(x=>x.frame===focus))throw Error();
  return {uid,category,focus,rows};
 })};
}
const association=category=>{
 const small=['pedestrian','bicyclist','motorcyclist'].includes(category);
 return {id:'非原生，系统估计。同类真值 XY 网格八连通聚类，至少 3 点。中位中心用自车位姿转世界系，按速度外推，距离门限内从近到远一对一关联。超过 1.6 s 失效。遮挡、并行、合并及拆分需人工复核。',grid_m:small?.35:.65,gate:small?'1 + 3dt 米':'2 + 12dt 米'};
};
export function mountPersonal(panel,clear){
 const node=document.createElement('section');
 node.innerHTML='<div class="dline"><label class="daction">打开本机评测计数<input type="file" id="w-file" accept=".dapr" hidden></label><span id="w-note" class="dsub">个人 .dapr 文件只在浏览器内读取。提问时，所选帧的统计、场景名和轨迹编号会交给 GPT 分析。</span></div>'+
  '<div id="w-controls" hidden><div class="dline"><select aria-label="本地评测片段" id="w-clip"></select><button class="daction" id="w-prev">上一帧</button><input type="range" aria-label="当前清单位置" id="w-range" min="0"><button class="daction" id="w-next">下一帧</button><button id="w-clear" class="daction">关闭本地文件</button></div><p id="w-status"></p><p class="dsub" id="w-count"></p></div>';
 panel.before(node);
 const get=k=>node.querySelector('#w-'+k),slider=get('range'),clip=get('clip'),note=get('note').textContent;
 let data,at=0,revision=0;
 const active=()=>data?.sets[+clip.value];
 function go(i){
  const {rows,uid,category}=active(),r=rows[i];if(!r)return false;
  at=i;revision++;slider.max=rows.length-1;slider.value=i;
  get('prev').disabled=i===0;get('next').disabled=i===rows.length-1;
  get('status').textContent=data.model+' · '+r.scene+' / 第 '+r.frame+' 帧 · 清单 '+(i+1)+' / '+rows.length;
  get('count').textContent=uid?category+' #'+uid+' · 真值 '+r.gt+' · 命中 '+r.tp+' · 漏分 '+r.fn+' · 估计关联轨迹':Object.keys(r.semanticGT).length+' 个非空类别 · '+r.validPoints.toLocaleString('en-US')+' 个有效点';
  return true;
 }
 const select=()=>{clear();go(active().rows.findIndex(r=>r.frame===active().focus))};
 get('prev').onclick=()=>go(at-1);get('next').onclick=()=>go(at+1);
 slider.oninput=()=>go(+slider.value);clip.onchange=select;
 function close(){
  revision++;data=null;get('controls').hidden=true;clip.replaceChildren();get('file').value='';
  for(const k of ['status','count'])get(k).textContent='';
  panel.querySelector('h3').textContent='Waymo · 汇总问答';get('note').textContent=note;clear();
 }
 get('clear').onclick=close;
 get('file').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  close();
  const seq=revision;
  try{
   if(file.size>8e6)throw Error();
   const stream=file.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
   const parts=[];let size=0;
   for(;;){const {done,value}=await stream.read();if(done)break;
    size+=value.length;if(size>24000000){await stream.cancel();throw Error()}parts.push(value)}
   const raw=await new Blob(parts).text();
   if(seq!==revision)return;
   data=checked(JSON.parse(raw));
   data.sets.forEach((s,i)=>clip.add(new Option(s.uid?s.category+' #'+s.uid+' · '+s.rows[0].scene.slice(8,20):'场景清单 · '+s.rows.length+' 帧',i)));
   get('controls').hidden=false;panel.querySelector('h3').textContent='Waymo · 本机逐帧计数';select();
  }catch{if(seq===revision)get('note').textContent='文件无效。请使用本机导出的 .dapr 评测计数。'}
 };
 function scenes(){return [...new Set(active().rows.map(v=>v.scene))]}
 return {active,version:()=>revision,context:()=>({dataset:'Waymo',localCounts:true,uid:active().uid,category:active().category,
   scene:active().rows[at].scene,frame:active().rows[at].frame,playlistPosition:at+1,sceneCount:scenes().length,order:'场景序号从1开始用 sceneOrdinal，场景内原始帧号从0开始用 frame'}),run(plan,previous){
   const {uid,rows,category}=active(),names=scenes();
   const scene=plan.sceneOrdinal!=null?names[plan.sceneOrdinal-1]:plan.scene||rows[at].scene;
   let i=plan.sceneOrdinal!=null||plan.scene||plan.frame!=null?rows.findIndex(r=>r.scene===scene&&(plan.frame==null||r.frame===plan.frame)):at;
   if(i<0||!go(i+(plan.relative||0)))return {issue:'本机片段不含请求的帧，请重新选择。'};
   const now=rows[at],ev={source:'个人本地计数，只保留按帧统计，无图像、点云或检测结果。',model:data.model,current:now,playlistPosition:at+1,sceneOrdinal:names.indexOf(now.scene)+1,selectedFrames:rows.length};
   if(uid){
    Object.assign(ev,{uid,category,association:association(category),adjacent:rows.filter(r=>r.scene===now.scene&&Math.abs(r.frame-now.frame)===1)});
    const total={};
    for(const r of rows)for(const [k,v] of Object.entries(r.predictionCounts))total[k]=(total[k]||0)+v;
    ev.track={first:rows[0].frame,last:rows.at(-1).frame,gt:rows.reduce((n,r)=>n+r.gt,0),predictionCounts:total};
    if(previous?.uid===uid&&previous.current?.scene===now.scene)ev.change={previousFrame:previous.current.frame,previousFN:previous.current.fn,currentFN:now.fn,fewerMissedPoints:previous.current.fn-now.fn};
   }
   return ev;
  }};
}
