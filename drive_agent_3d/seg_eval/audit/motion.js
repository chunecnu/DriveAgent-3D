export default function({parentElement,data,setTriggerValue}) {
  const root=parentElement.querySelector('.motion'), $=s=>root.querySelector(s);
  root.classList.toggle('dark',data.dark);
  const t=(zh,en)=>data.en?en:zh, fmt=x=>x==null?'—':x.toFixed(2);
  const {rows,frames,cls,names,focus}=data, lo=rows[0].n, hi=rows.at(-1).n;
  const local=$('.local'),bird=$('.bird'),curve=$('.track canvas'),slider=$('input');
  const modes=[...root.querySelectorAll('.tabs button')], [prev,play,next,seek]=root.querySelectorAll('.transport button');
  const clamp=(x,l,h)=>Math.min(h,Math.max(l,x)), hit='#69e0c2', error='#ff876e';
  const other=['#ffb865','#c7b3ff','#8dbfff','#ef96cb','#f6e883'];
  const memory=root._pose??={yaw:-1.02,pitch:.18,zoom:1,scale:1,dx:0,dy:0,mode:0};
  let current=data.current,timer,raf,loading=false,lastReported;
  const start=frames[0].n,end=frames.at(-1).n;
  const theme=name=>getComputedStyle(root).getPropertyValue('--'+name).trim();
  function decode(p){
    if(p.buf)return p.buf;
    let bytes;
    if(Uint8Array.fromBase64)bytes=Uint8Array.fromBase64(p.xyz);
    else{
      const raw=atob(p.xyz);
      bytes=new Uint8Array(raw.length);
      for(let j=0;j<raw.length;j++)bytes[j]=raw.charCodeAt(j);
    }
    return p.buf=new Int16Array(bytes.buffer);
  }
  function pen(el) {
    const w=el.clientWidth,h=el.clientHeight,d=clamp(devicePixelRatio,1.5,2);
    el.width=w*d;el.height=h*d;
    const g=el.getContext('2d');g.scale(d,d);g.font='12px system-ui';return [g,w,h];
  }
  function stroke(g,pts,color,width=1) {
    g.beginPath();let pen=false;
    for(const p of pts){if(!p){pen=false;continue;}if(pen)g.lineTo(...p);else g.moveTo(...p);pen=true;}
    g.strokeStyle=color;g.lineWidth=width;g.stroke();
  }
  function marker(g,x,y,r,color) {
    g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=color;g.fill();
  }
  function cloud(f) {
    const [g,w,h]=pen(local),{yaw,pitch,zoom,mode}=memory;
    const a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),d=Math.sin(pitch);
    const [x,y,z]=f.center, obj=decode(f.target), s=f.target.step;
    let radius=1.3;
    for(let i=0;i<obj.length;i+=3) radius=Math.max(radius,Math.hypot(obj[i]*s-x,obj[i+1]*s-y,obj[i+2]*s-z));
    const scale=Math.min(w,h)*.33*zoom/radius;
    const palette=new Map(f.errors.map(([name],i)=>[names.indexOf(name),other[i%other.length]]));
    for(const pack of [f.background,f.target]){
      const buf=decode(pack),step=pack.step,bg=pack===f.background,size=bg?1.4:2.8;
      g.fillStyle='#93a6b29c';
      for(let i=0;i<buf.length;i+=3){
        const X=buf[i]*step-x,Y=buf[i+1]*step-y,Z=buf[i+2]*step-z;
        if(bg && X*X+Y*Y>Math.max(64,16*radius*radius))continue;
        const u=w/2+scale*(a*X-b*Y),v=h/2-scale*(d*(b*X+a*Y)+c*Z);
        if(!bg)g.fillStyle=mode===1||f.pred[i/3]===cls?hit:mode===2?palette.get(f.pred[i/3]):error;
        g.fillRect(u-size/2,v-size/2,size,size);
      }
    }
    const legend=$('.legend'); legend.replaceChildren();
    const labels=mode===0?[[hit,t('命中','Hit')],[error,t('漏分','Miss')]]:[[hit,names[cls]],...(mode===2?f.errors.slice(0,4).map(([name],i)=>[other[i],name]):[])];
    for(const [col,label] of labels){const span=document.createElement('span');span.style.color=col;span.textContent='● '+label+'  ';legend.append(span);}
  }
  function bev(f,r) {
    const [g,w,h]=pen(bird),{dx,dy,scale}=memory;
    if(w<=65||h<=83)return;
    const s=Math.min((w-65)/(Math.abs(r.y)+9),(h-83)/(Math.abs(r.x)+9),Math.min(w,h)/23)*scale;
    const ox=w/2+s*r.y/2+dx,oy=h/2+s*r.x/2+dy;
    const xy=([x,y])=>[ox-y*s,oy-x*s];
    const metres=s>28?1:s>10?2:s>5?5:10,step=metres*s;
    if(step<=0)return;
    for(let x=ox%step;x<w;x+=step)stroke(g,[[x,0],[x,h]],'#25343c');
    for(let y=oy%step;y<h;y+=step)stroke(g,[[0,y],[w,y]],'#25343c');
    // No historical clouds: all points are from this scan in current ego axes.
    for(const pack of [f.background,f.target]){
      const buf=decode(pack),unit=pack.step*s,bg=pack===f.background,sz=bg?1.05:2.2;
      g.fillStyle='#9eb2bdad';
      for(let j=0;j<buf.length;j+=3){
        const u=ox-unit*buf[j+1],v=oy-unit*buf[j];
        if(u<0||v<0||u>w||v>h)continue;
        if(!bg)g.fillStyle=f.pred[j/3]===cls?hit:error;
        g.fillRect(u-sz/2,v-sz/2,sz,sz);
      }
    }
    const pts=memory.relative?rows.map(v=>xy([v.x,v.y])):f.trail.map(p=>p&&xy(p)),idx=current-lo;
    $('.reference').textContent=memory.relative?t('位姿对齐','Align'):t('相对轨迹','Relative');
    $('article+article .tag').textContent=memory.relative?t('BEV · 逐帧相对','BEV · relative'):t('原始 BEV · 对齐','BEV · aligned');
    const pos=xy([r.x,r.y]);
    stroke(g,pts.slice(0,idx+1),'#0c222b',5);stroke(g,pts.slice(0,idx+1),'#69e9e3',2);
    g.setLineDash([5,4]);stroke(g,pts.slice(idx),"#172127",4);stroke(g,pts.slice(idx),'#ffce78',2);g.setLineDash([]);
    for(let j=Math.max(0,idx-12); j<=Math.min(pts.length-1,idx+12); j++){
      if(j!==idx && pts[j]) marker(g,...pts[j],1.9,j<idx?'#69e9e3':'#ffce78');
    }
    g.beginPath();g.arc(...pos,11,0,2*Math.PI);g.strokeStyle='#fff';g.lineWidth=1.5;g.stroke();
    g.fillStyle='#fff';g.beginPath();g.moveTo(ox,oy-9);g.lineTo(ox-5,oy+6);g.lineTo(ox,oy+3);g.lineTo(ox+5,oy+6);g.fill();
    g.fillText(t('自车','Ego'),ox+8,oy+5);
    stroke(g,[[w-14-step,h-16],[w-14,h-16]],'#f4f6f8',2);
    g.textAlign='right';g.fillText(metres+' m',w-14,h-21);
    $('.axis').textContent=memory.relative?t('各帧以当时自车为原点','Each frame’s own ego axes'):pts[idx]?t('实线 历史  ·  虚线 后续','Solid past · dashed future'):t('缺少位姿','Pose unavailable');
  }
  function graph(){
    const [g,w,h]=pen(curve),x=n=>hi===lo?w/2:42+(n-lo)*(w-62)/(hi-lo),y=m=>10+(100-m)*(h-34)/100;
    g.fillStyle=theme('muted');
    for(const a of [0,100]){g.fillText(a+'%',4,y(a)+4);stroke(g,[[42,y(a)],[w-20,y(a)]],theme('edge'));}
    g.fillText(lo,41,h-6);if(lo!==hi){g.textAlign='right';g.fillText(hi,w-17,h-6);}
    g.setLineDash([3,4]);stroke(g,[[42,y(data.low)],[w-20,y(data.low)]],'#b58458');g.setLineDash([]);
    stroke(g,rows.map(v=>[x(v.n),y(v.recall)]),theme('line'),1.7);
    stroke(g,[[x(current),4],[x(current),h-18]],theme('muted'));
    marker(g,x(current),y(rows[current-lo].recall),4.5,theme('line'));
    if(current!==focus)marker(g,x(focus),y(rows[focus-lo].recall),3,error);
  }
  function draw(){
    const f=frames[current-start],r=rows[current-lo];if(!f)return;
    slider.value=current;$('.transport b').textContent=String(current).padStart(6,'0');
    $('header strong').textContent=names[cls]+'  ·  '+t('召回率 ','Recall ')+r.recall.toFixed(1)+'%';
    $('.interval').textContent=lo+' – '+hi+'  /  '+f.original.toLocaleString('en-US')+t(' 点',' points');
    const info=$('.info');info.replaceChildren();
    for(const [label,val] of [[t('距离','Range'),fmt(r.distance)+' m'],[t('速度估计','Est. speed'),fmt(r.speed)+' m/s'],[t('接近速度','Closing'),fmt(r.closing)+' m/s'],[t('命中 / 真值','Hit / GT'),r.hits+' / '+r.points],[t('漏分去向','Missed as'),f.errors.slice(0,3).map(p=>p.join(' × ')).join(' · ')||'—']]){
      const span=document.createElement('span'),b=document.createElement('b');span.textContent=label;b.textContent=val;span.append(b);info.append(span);
    }
    $('.measure').textContent=t('各区域召回率　','Recall   ')+['top','middle','bottom','left','right','near','far'].map((k,i)=>(data.en?k:['上','中','下','左','右','近','远'][i])+' '+(f.parts[k].gt?f.parts[k].recall.toFixed(1)+'%':'—')).join('   ·   ')+t('　命中点质心偏差 ','   Centroid Δ ')+fmt(f.centroid_shift_m)+' m';
    modes.forEach((b,i)=>b.setAttribute('aria-pressed',i===memory.mode));
    cloud(f);bev(f,r);graph();
    if(current!==lastReported){
      lastReported=current;
      document.dispatchEvent(new CustomEvent('drive-motion-frame',{detail:frameSnapshot()}));
    }
  }
  function frameSnapshot(){
    return {scope:data.scope,index:current-lo,frame:current,mode:'motion'};
  }
  function snapshotRequest(event){
    if(event.detail.scope!==data.scope || loading)return;
    if(event.detail.pause) stop();
    event.detail.accept(frameSnapshot());
  }
  function stop(){clearTimeout(timer);timer=null;play.textContent='▶';}
  function go(n,auto=false){
    stop();n=clamp(n,lo,hi);
    if(n<start||n>end){loading=true;play.textContent="…";setTriggerValue('seek',{n,auto});return;}
    loading=false;
    const began=performance.now();current=n;root._current=n;draw();
    if(auto&&n<hi){play.textContent='Ⅱ';timer=setTimeout(()=>go(n+1,true),clamp(1000*(rows[n+1-lo].time-rows[n-lo].time)-(performance.now()-began),10,900));}
  }
  slider.min=lo;slider.max=hi;slider.oninput=()=>{stop();if(+slider.value>=start&&+slider.value<=end){current=+slider.value;draw();}};
  slider.onchange=()=>go(+slider.value);
  curve.onclick=ev=>go(lo+Math.round(clamp((ev.offsetX-42)/(curve.clientWidth-62),0,1)*(hi-lo)));
  play.onclick=()=>timer?stop():go(current===hi?lo:current,true);
  prev.onclick=()=>go(current-1);next.onclick=()=>go(current+1);seek.onclick=()=>go(focus);
  seek.textContent=t('最差帧','Worst');
  [prev,play,next,slider].forEach((el,i)=>el.setAttribute('aria-label',(data.en?['Previous','Play / pause','Next','Frame']:['上一帧','播放或暂停','下一帧','定位帧'])[i]));
  modes.forEach((el,i)=>{el.textContent=(data.en?['Errors','GT','Prediction']:['正误对照','真值','预测'])[i];el.onclick=()=>{memory.mode=i;draw();};});
  $('.tag').textContent=t('局部点云 · 拖动旋转','Detail · rotate');
  $('article+article .tag').textContent=t('原始 BEV · 对齐轨迹','Raw BEV · aligned path');
  $('.reference').onclick=()=>{memory.relative=!memory.relative;draw();};
  $('.reset').onclick=()=>{Object.assign(memory,{dx:0,dy:0,scale:1,zoom:1,yaw:-1.02,pitch:.18});draw();};
  $('.reset').title=t('复位视角','Reset views');
  for(const el of [local,bird]){
    el.onpointerdown=e=>el.setPointerCapture(e.pointerId);
    el.onpointermove=e=>{
      if(!el.hasPointerCapture(e.pointerId))return;
      if(el===local){memory.yaw+=e.movementX*.014;memory.pitch=clamp(memory.pitch+.012*e.movementY,-1.57,1.57);}
      else {memory.dx+=e.movementX;memory.dy+=e.movementY;}
      cancelAnimationFrame(raf);raf=requestAnimationFrame(draw);
    };
    el.onwheel=e=>{e.preventDefault();const key=el===bird?'scale':'zoom';memory[key]=clamp(memory[key]*Math.exp(-e.deltaY*.001),.25,8);draw();};
  }
  const ro=new ResizeObserver(draw);ro.observe(local);
  document.addEventListener('drive-motion-snapshot',snapshotRequest);
  go(root._current>=start&&root._current<=end&&!data.auto?root._current:current,data.auto);
  return ()=>{stop();ro.disconnect();cancelAnimationFrame(raf);document.removeEventListener('drive-motion-snapshot',snapshotRequest);};
}
