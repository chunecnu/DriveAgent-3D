'use strict';
const $=s=>document.getElementById(s);
const send=(type,data)=>parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...data},'*');
const canvas=$('cloud');
let args={},frames=[],index=0,drag=null,playing=false,timer=null,box=false,revision='';
let rot=0,tilt=.6,scale=10,panX=0,panY=0,center=[0,0,0],follow=true,home=false;
let filter=null,detail=null,pin=null,navigation=[],switching=false,hoverTick=null;
let caseMode=0,frameMode=3;
const tr=(zh,en)=>args.en?en:zh, whole=()=>!!args.navigation;
const panels=()=>$('mode').selectedIndex===3?[1,2,0]:[$('mode').selectedIndex];
const bytes=str=>{const raw=atob(str),out=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)out[i]=raw.charCodeAt(i);return out;};
const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,preserveDrawingBuffer:true});
let prog,buf;
if(gl){
  prog=gl.createProgram();
  function shader(type,source){
    let s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));gl.attachShader(prog,s);
  }
  shader(gl.VERTEX_SHADER,'#version 300 es\n'+
   'layout(location=0)in vec3 p;layout(location=1)in vec3 rgb;uniform vec3 O,A,B;uniform vec2 offset;uniform float size;out vec3 color;'+
   'void main(){vec3 d=p-O;gl_Position=vec4(dot(A,d)+offset.x,dot(B,d)+offset.y,0.,1.);gl_PointSize=size;color=rgb;}');
  shader(gl.FRAGMENT_SHADER,'#version 300 es\nprecision highp float;in vec3 color;out vec4 frag;void main(){frag=vec4(color,1.);}');
  gl.linkProgram(prog);gl.useProgram(prog);buf=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.enableVertexAttribArray(0);gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(0,3,gl.FLOAT,false,12,0);gl.clearColor(.125,.145,.165,1);
}
const ctx=gl?null:canvas.getContext('2d');
const colorBuf=gl&&[gl.createBuffer(),gl.createBuffer(),gl.createBuffer()], selectedBuf=gl&&gl.createBuffer();
const uploaded=[null,null,null];
let vertexSource=null,indexSource=null;
function decode(f){
  if(f.xyz)return;
  const q=new Int16Array(bytes(f.q).buffer);
  f.xyz=new Float32Array(q.length);
  for(let i=0;i<q.length;i++)f.xyz[i]=q[i]*f.step+f.origin[i%3];
  f.m=bytes(f.labels);
  if(q.length!==f.m.length)throw Error('Scan and labels have different lengths');
  f.stats=compareLabels(f.m,args.names.length,whole());
  const selected=[];
  for(let i=2;i<f.m.length;i+=3)if(whole()?f.m[i]===1:f.m[i])selected.push((i-2)/3);
  f.selected=Uint32Array.from(selected);
  f.cache={}; f.filter=null; f.picked=f.selected;
  delete f.q;delete f.labels;
}
function prepare(f){
  decode(f);
  if(f.filter===filter)return;
  f.filter=filter;
  f.cache={};
  if(!filter){f.picked=f.selected;return;}
  const selection=[];
  for(let i=0;i<f.m.length;i+=3)if(matches(f.m,i,filter,whole()))selection.push(i/3);
  f.picked=Uint32Array.from(selection);
}
function highlightSize(sz){return Math.min(7,sz+(whole()&&!filter?0.7:1.5));}
function colors(f,mode){
  if(f.cache[mode])return f.cache[mode];
  const v=new Uint8Array(f.xyz.length),legend=args.palette;
  for(let i=0;i<v.length;i+=3){
    const label=f.m[i+mode-1];
    let c=mode?(legend[label]||[92,103,114]):args.colors[f.m[i+2]];
    if(!mode && whole() && !f.m[i+2])c=args.colors[0];
    if(filter&&!matches(f.m,i,filter,whole()))c=[67,78,88];
    v[i]=c[0];v[i+1]=c[1];v[i+2]=c[2];
  }
  return f.cache[mode]=v;
}
function axes(){const s=Math.sin(rot),c=Math.cos(rot),u=Math.sin(tilt),v=Math.cos(tilt);return [[s,-c,0],[c*u,s*u,v]]}
let axis=axes();
function project(p,i,w,h){
  const [a,b]=axis,x=p[i]-center[0],y=p[i+1]-center[1],z=p[i+2]-center[2];
  return [w/2+panX+scale*(a[0]*x+a[1]*y),h/2+panY-scale*(b[0]*x+b[1]*y+b[2]*z)];
}
function layout(){
  const layers=panels(),vertical=layers.length>1&&matchMedia('(max-width:620px)').matches;
  const w=canvas.clientWidth/(vertical?1:layers.length),h=canvas.clientHeight/(vertical?layers.length:1);
  return {w,h,views:layers.map((mode,j)=>({mode,x:vertical?0:j*w,y:vertical?j*h:0}))};
}
function at(x,y){
  const {w,h,views}=layout();
  return views.find(v=>x>=v.x&&x<v.x+w&&y>=v.y&&y<v.y+h);
}
// Bounds of the full cloud, or exactly the points picked in the transition table.
function extent(f,ids){
  const p=f.xyz;
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity,z0=Infinity,z1=-Infinity;
  const count=ids?ids.length:p.length/3;
  for(let j=0;j<count;j++){
    const i=3*(ids?ids[j]:j);
    x0=Math.min(x0,p[i]);x1=Math.max(x1,p[i]);
    y0=Math.min(y0,p[i+1]);y1=Math.max(y1,p[i+1]);
    z0=Math.min(z0,p[i+2]);z1=Math.max(z1,p[i+2]);
  }
  return {mid:[(x1+x0)/2,(y1+y0)/2,(z1+z0)/2],width:Math.max(6,y1-y0),height:Math.max(6,x1-x0)};
}
function autoScale(){
  const f=frames[index],{w,h}=layout();
  if(w<1||h<1)return;
  if(home){
    const b=filter&&f.picked.length?extent(f,f.picked):(f.bounds??=extent(f));
    center=b.mid;scale=Math.min(w/b.width,h/b.height)*.91;
  }else if(follow){
    center=f.center;scale=Math.max(.6,Math.min(w,h)/f.width);
  }
}
function fit(wide=false){
  const f=frames[index];if(!f)return;
  prepare(f);
  home=wide;follow=!home;
  panX=panY=rot=0;tilt=home?Math.PI/2:.5;
  autoScale();draw();
}
function focusOnFilter(){
  refresh();
  fit(whole()||!!filter);
}
function draw(){
  const f=frames[index];if(!f)return;
  prepare(f);axis=axes();
  const {w,h,views}=layout(),dpi=Math.min(2,devicePixelRatio||1);
  if(w<1||h<1)return;
  if(canvas.width!==Math.round(canvas.clientWidth*dpi)||canvas.height!==Math.round(canvas.clientHeight*dpi)){
    canvas.width=Math.round(canvas.clientWidth*dpi);canvas.height=Math.round(canvas.clientHeight*dpi);
  }
  const sz=+$('size').value;
  if(gl){
    gl.clear(gl.COLOR_BUFFER_BIT);
    if(vertexSource!==f.xyz){
      gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,f.xyz,gl.STATIC_DRAW);vertexSource=f.xyz;
    }
    if(indexSource!==f.picked){
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,selectedBuf);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,f.picked,gl.STATIC_DRAW);indexSource=f.picked;
    }
    const loc=n=>gl.getUniformLocation(prog,n);
    gl.uniform3fv(loc('O'),center);gl.uniform3fv(loc('A'),axis[0].map(x=>x*scale*2/w));gl.uniform3fv(loc('B'),axis[1].map(x=>x*scale*2/h));
    gl.uniform2f(loc('offset'),panX*2/w,-panY*2/h);gl.uniform1f(loc('size'),sz*dpi);
    gl.enable(gl.SCISSOR_TEST);
  }else{
    ctx.setTransform(dpi,0,0,dpi,0,0);ctx.fillStyle='#20252a';ctx.fillRect(0,0,canvas.clientWidth,canvas.clientHeight);
  }
  const bigSize=highlightSize(sz);
  views.forEach(({mode,x:ox,y:oy})=>{
    const color=colors(f,mode);
    const overlay=(mode===0||filter)&&f.picked.length;
    if(gl){
      const rect=[Math.round(ox*dpi),canvas.height-Math.round((oy+h)*dpi),Math.round(w*dpi),Math.round(h*dpi)];
      gl.viewport(...rect);gl.scissor(...rect);
      gl.bindBuffer(gl.ARRAY_BUFFER,colorBuf[mode]);
      if(uploaded[mode]!==color){gl.bufferData(gl.ARRAY_BUFFER,color,gl.STATIC_DRAW);uploaded[mode]=color;}
      gl.vertexAttribPointer(1,3,gl.UNSIGNED_BYTE,true,3,0);gl.drawArrays(gl.POINTS,0,f.xyz.length/3);
      if(overlay){
        const pointSize=gl.getUniformLocation(prog,'size');
        gl.uniform1f(pointSize,bigSize*dpi);
        gl.drawElements(gl.POINTS,f.picked.length,gl.UNSIGNED_INT,0);
        gl.uniform1f(pointSize,sz*dpi);
      }
    }else{
      ctx.save();ctx.beginPath();ctx.rect(ox,oy,w,h);ctx.clip();
      const dot=(i,size)=>{
        const [x,y]=project(f.xyz,i,w,h);
        if(x>=0&&x<w&&y>=0&&y<h){
          ctx.fillStyle='rgb('+color[i]+','+color[i+1]+','+color[i+2]+')';
          ctx.fillRect(x+ox-size/2,y+oy-size/2,size,size);
        }
      };
      for(let i=0;i<f.xyz.length;i+=3)dot(i,sz);
      if(overlay)for(const i of f.picked)dot(3*i,bigSize);
      ctx.restore();
    }
  });
  if(gl)gl.disable(gl.SCISSOR_TEST);
  if(pin!=null)showTip(pin);
}

// Hover is local. One picking pass per animation frame, in the same draw order as the cloud.
// If multiple returns cover one pixel, prefer the point actually painted on top.
function pick(x,y){
  const view=at(x,y);if(!view)return null;
  const f=frames[index],p=f.xyz,{w,h}=layout(),[a,b]=axis;
  const tx=x-view.x,ty=y-view.y,dx=w/2+panX,dy=h/2+panY;
  let best=6*6,bestIndex=null,painted=null;
  function scan(ids,size){
    const length=ids?ids.length:p.length/3;
    for(let j=0;j<length;j++){
      const idx=ids?ids[j]:j,i=idx*3;
      const xx=p[i]-center[0],yy=p[i+1]-center[1],zz=p[i+2]-center[2];
      const sx=dx+scale*(a[0]*xx+a[1]*yy);
      if(sx<0||sx>w||Math.abs(sx-tx)>6)continue;
      const sy=dy-scale*(b[0]*xx+b[1]*yy+b[2]*zz);
      if(sy<0||sy>h)continue;
      const distance=(sx-tx)**2+(sy-ty)**2;
      if(distance<=best){best=distance;bestIndex=idx;}
      if(Math.abs(sx-tx)<=size/2&&Math.abs(sy-ty)<=size/2)painted=idx;
    }
  }
  const size=+$('size').value;
  scan(null,size);
  if(view.mode===0||filter)scan(f.picked,highlightSize(size));
  return painted??bestIndex;
}
function hideTip(){
  cancelAnimationFrame(hoverTick);
  $('tip').hidden=true;$('markers').replaceChildren();
}
function showTip(id){
  hideTip();
  if(id==null)return;
  const {w,h,views}=layout(),f=frames[index],a=f.m[3*id],b=f.m[3*id+1];
  const [x,y]=project(f.xyz,3*id,w,h);
  if(x<0||x>w||y<0||y>h)return;
  for(const view of views){
    const dot=document.createElement('i');
    dot.style.left=x+view.x+'px';dot.style.top=y+view.y+'px';$('markers').append(dot);
  }
  const tip=$('tip'),label=document.createElement('b');
  label.textContent=a===255?tr('不计分','Ignored'):a===b?tr('正确','Correct'):tr('错误','Wrong');
  label.style.color=a===255?'#c5cdd2':a===b?'#7bd2af':'#ff9383';
  tip.replaceChildren(tr('点 #','Point #')+id,...evidence.transition(a,b),label);
  if(pin!=null)tip.append(tr('· 再点取消','· Click to clear'));
  tip.hidden=false;
  tip.style.left=Math.max(6,(canvas.clientWidth-tip.offsetWidth)/2)+'px';
  const ys=views.map(v=>v.y+y);
  tip.style.top=ys.some(v=>v>canvas.clientHeight-tip.offsetHeight-26)?'8px':(canvas.clientHeight-tip.offsetHeight-8)+'px';
}
function notify(extra={}){
  send('setComponentValue',{value:{rev:revision,n:frames[index].n,index,...extra},dataType:'json'});
}
function pause(){playing=false;clearTimeout(timer);$('play').textContent='▶';}
function position(){return (args.navigation?.offset||0)+index;}
function describe(pos){
  const [s,n]=navigation[pos];
  const scene=args.navigation.scenes[s][0];
  $('scene').selectedIndex=s;$('scene').title=scene;
  if(document.activeElement!==$('native')){$('native').setCustomValidity('');$('native').value=n;}
  $('info').textContent='#'+(pos+1)+' / '+navigation.length+' · '+tr('第 '+n+' 帧','Frame '+n);
}
function refresh(){
  const f=frames[index];if(!f)return;
  prepare(f);
  const mode=whole();
  $('canvas').classList.toggle('compare',panels().length===3);
  $('labels').replaceChildren(...panels().map(m=>{
    const el=document.createElement('div'),label=document.createElement('span');
    label.textContent=$('mode').options[m].text;
    el.append(label);return el;
  }));
  $('slider').value=position();
  if(mode)describe(position());
  else $('info').textContent=tr('第 ','Frame ')+f.n+tr(' 帧','');
  $('prev').disabled=index===0&&!args.before;
  $('next').disabled=index===frames.length-1&&!args.after;
  const total=(f.xyz.length/3).toLocaleString('en-US');
  $('count').textContent=(mode?tr('整帧 ','Full frame '):f.hits.toLocaleString('en-US')+tr(' 个目标点　·　',' targeted · '))+total+tr(' 点',' pts');
  if(mode&&args.navigation.missing)$('count').textContent+=' · '+args.navigation.missing+tr(' 帧不可用',' unavailable scans');
  $('help').textContent=box?tr('框选包含投影范围内所有深度的点','Selection includes all depths'):
    tr('悬停查类别 · 单击锁定同一点 · 拖动旋转 · Shift 平移 · 滚轮缩放','Hover to inspect · Click to pin · Drag to orbit · Shift to pan · Scroll to zoom');
  evidence.render(f);
}
function set(i,emit=false){
  if((i>=frames.length&&args.after)||(i<0&&args.before)){
    const resume=playing;pause();
    const seek=whole()?args.navigation.offset+i:frames[index].n+(i<0?-1:1);
    notify({seek,resume});return false;
  }
  index=Math.min(frames.length-1,Math.max(i,0));
  pin=null;hideTip();refresh();
  if(home||follow)autoScale();
  draw();if(emit)notify();return true;
}
function tick(){
  if(!playing)return;
  let dt=frames[index+1]?frames[index+1].time-frames[index].time:.2;
  if(whole()&&navigation[position()]?.[0]!==navigation[position()+1]?.[0])dt=.5;
  timer=setTimeout(()=>{if(!playing)return;
    if(index===frames.length-1&&!args.after){pause();notify();return;}
    if(set(index+1))tick();
  },Math.max(35,Math.min(1000,dt*1000)/Number($('speed').value)));
}
function play(){playing=true;$('play').textContent='Ⅱ';tick();}
$('play').onclick=()=>{
  if(playing){pause();notify();return;}
  if(index===frames.length-1&&!args.after){
    if(whole()&&args.before){notify({seek:0,resume:true});return;}
    set(0);
  }
  play();
};
$('prev').onclick=()=>{pause();set(index-1,true);};
$('next').onclick=()=>{pause();set(index+1,true);};
function go(pos,commit){
  pause();
  const i=pos-(args.navigation?.offset||0);
  if(whole()&&(i<0||i>=frames.length)&&!commit){
    const [s,n]=navigation[pos];
    $('info').textContent=tr('松开前往 ','Release to go to ')+'#'+(pos+1)+' · '+tr('场景 ','Scene ')+(s+1)+' / '+n;
    return;
  }
  set(i,commit);
}
$('slider').oninput=e=>go(+e.target.value,false);
$('slider').onchange=e=>go(+e.target.value,true);
$('scene').onchange=e=>{
  const s=e.target.selectedIndex;
  go(navigation.findIndex(([j])=>s===j),true);
};
function jumpNative(){
  const n=$('native').valueAsNumber,s=$('scene').selectedIndex;
  const pos=navigation.findIndex(([j,k])=>s===j&&k===n);
  if(pos>=0){$('native').setCustomValidity('');go(pos,true);}
  else{
    $('native').setCustomValidity(tr('该帧不在有效评测范围内。','No available prediction for this scan.'));
    $('native').reportValidity();
  }
}
$('native').oninput=()=>$('native').setCustomValidity('');
$('native').onchange=jumpNative;
$('native').onkeydown=e=>{if(e.key==='Enter')e.target.blur();};
$('native').onfocus=()=>{if(playing){pause();notify();}};
function scope(name){
  if((name==='frame')===whole()||switching)return;
  pause();switching=true;notify({scope:name});
}
$('case').onclick=()=>scope('case');
$('whole').onclick=()=>scope('frame');
$('focus').onclick=()=>{if(filter)evidence.select(null);else fit(whole());};
$('bev').onclick=()=>fit(true);
$('size').oninput=draw;
$('mode').onchange=()=>{
  if(whole())frameMode=$('mode').selectedIndex;else caseMode=$('mode').selectedIndex;
  refresh();autoScale();draw();
};
for(const key of ['pairs','classes'])$(key).onclick=()=>{
  if(playing){pause();notify();}
  detail=detail===key?null:key;
  refresh();
};
$('clear-filter').onclick=()=>evidence.select(null);
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('all').requestFullscreen?.();
function mark(v){box=v;$('roi').classList.toggle('on',box);canvas.classList.toggle('rect',box);refresh();}
$('roi').onclick=()=>{pause();pin=null;hideTip();mark(!box);};
canvas.onwheel=e=>{
  e.preventDefault();home=follow=false;hideTip();
  const view=at(e.offsetX,e.offsetY);if(!view)return;
  const {w,h}=layout(),x=e.offsetX-view.x-w/2,y=e.offsetY-view.y-h/2;
  const next=Math.max(.1,Math.min(700,scale*Math.exp(-e.deltaY*.001)));
  panX=x+(panX-x)*next/scale;panY=y+(panY-y)*next/scale;
  scale=next;draw();
};
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{
  if(box)pause();
  canvas.setPointerCapture(e.pointerId);
  drag={x:e.offsetX,y:e.offsetY,a:rot,b:tilt,px:panX,py:panY,pan:e.shiftKey||e.button===2,moved:false};
  hideTip();
};
canvas.onpointermove=e=>{
  if(!drag){
    if(pin==null&&!playing&&!box){
      cancelAnimationFrame(hoverTick);
      const x=e.offsetX,y=e.offsetY;
      hoverTick=requestAnimationFrame(()=>showTip(pick(x,y)));
    }
    return;
  }
  const dx=e.offsetX-drag.x,dy=e.offsetY-drag.y;
  if(!drag.moved&&Math.hypot(dx,dy)<3)return;
  drag.moved=true;
  if(box){
    $('box').hidden=false;
    Object.assign($('box').style,{left:Math.min(drag.x,e.offsetX)+'px',top:Math.min(drag.y,e.offsetY)+'px',
      width:Math.abs(dx)+'px',height:Math.abs(dy)+'px'});
    return;
  }
  home=follow=false;
  if(drag.pan){panX=drag.px+dx;panY=drag.py+dy;}
  else{rot=drag.a+dx/130;tilt=Math.min(Math.PI/2,Math.max(-Math.PI/2,drag.b+dy/130));}
  draw();
};
canvas.onpointerleave=()=>{if(pin==null)hideTip();};
canvas.onpointerup=e=>{
  if(drag&&box){
    const p=frames[index].xyz,{w,h}=layout(),view=at(drag.x,drag.y);
    if(view){
      const bits=new Uint8Array(Math.ceil(p.length/24));
      for(let i=0;i<p.length/3;i++){
        const [a,b]=project(p,i*3,w,h);
        if(a>=0&&a<w&&b>=0&&b<=h&&(a+view.x-drag.x)*(a+view.x-e.offsetX)<=0&&(b+view.y-drag.y)*(b+view.y-e.offsetY)<=0)bits[i>>3]|=128>>(i&7);
      }
      let data='';for(let i=0;i<bits.length;i+=4096)data+=String.fromCharCode(...bits.subarray(i,i+4096));
      notify({roi:btoa(data)});
    }
    mark(false);
  }else if(drag&&!drag.moved&&!drag.pan){
    if(playing){pause();notify();}
    const id=pick(e.offsetX,e.offsetY);
    pin=pin===id?null:id;showTip(pin);
  }
  $('box').hidden=true;drag=null;
};
canvas.onkeydown=e=>{if(e.key==='Escape'){pin=null;hideTip();mark(false);}};
canvas.onpointercancel=()=>{drag=null;$('box').hidden=true;};
new ResizeObserver(()=>{
  if(frames.length){autoScale();draw();}
}).observe(canvas);
new ResizeObserver(()=>{
  if(!document.fullscreenElement)send('setFrameHeight',{height:Math.ceil($('all').getBoundingClientRect().height)+2});
}).observe($('all'));
function configure(){
  const mode=whole();
  document.body.classList.toggle('dark',args.dark);
  document.documentElement.lang=args.en?'en':'zh';
  $('case').textContent=tr('案例聚焦','Case');
  $('whole').textContent=tr('整帧对比','Full frame');
  $('case').setAttribute('aria-pressed',!mode);
  $('whole').setAttribute('aria-pressed',mode);
  $('case').disabled=!args.hasCase;
  $('focus').textContent=mode?tr('全景','Fit'):tr('聚焦','Focus');
  $('roi').textContent=tr('框选','Select');
  $('bev').textContent=tr('俯视','BEV');
  $('full').title=tr('全屏','Fullscreen');
  $('clear-filter').textContent=tr('取消筛选 ×','Clear ×');
  $('native-label').textContent=tr('原始帧','Scan');
  $('browse').hidden=!mode;
  const labels=[mode?tr('分类正误','Correctness'):tr('错误点','Errors'),tr('原始标注','Ground truth'),tr('模型预测','Prediction'),tr('同步对照','Compare')];
  labels.forEach((s,i)=>$('mode').options[i].text=s);
  $('mode').selectedIndex=mode?frameMode:caseMode;
  $('mode').title=args.modelLabel || args.model;
  $('cloud').setAttribute('aria-label',tr('点云 · 悬停或单击查看类别','Point cloud · hover or click to inspect'));
}
window.addEventListener('message',ev=>{
  if(ev.source!==parent||ev.data?.type!=='streamlit:render')return;
  const wasWhole=whole(),oldModel=args.model;
  args=ev.data.args;
  switching=false;
  configure();
  if(revision!==args.rev){
    const ongoing=args.resume&&!!revision;
    pause();box=false;$('box').hidden=true;$('roi').classList.remove('on');canvas.classList.remove('rect');pin=null;hideTip();
    frames=args.frames;revision=args.rev;index=args.restore??args.index;
    if(wasWhole!==whole()||oldModel!==args.model||!whole()){
      filter=null;detail=null;
    }
    if(whole()){
      navigation=args.navigation.scenes.flatMap(([,ns],j)=>ns.map(n=>[j,n]));
      $('scene').replaceChildren(...args.navigation.scenes.map(([name])=>{
        const option=document.createElement('option');
        option.textContent=name.replace(/^segment-/,'').replace(/_with_camera_labels$/,'');
        option.title=name;
        return option;
      }));
    }else navigation=[];
    $('slider').max=(whole()?navigation:frames).length-1;
    refresh();
    if(!ongoing&&(!whole()||!wasWhole||oldModel!==args.model))fit(whole());
    else set(index);
    if(ongoing)play();
  }else{refresh();draw();}
});
send('componentReady',{apiVersion:1});
