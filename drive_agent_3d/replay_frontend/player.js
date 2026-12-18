"use strict";
const $ = id => document.getElementById(id);
const tr = Appearance.text, frameLabel = Appearance.frame;
const canvas = $("cloud"), overlay = $("overlay"), hud = overlay.getContext("2d");
const gl = canvas.getContext("webgl", {alpha:false, antialias:false, powerPreference:"high-performance"});
const send = (type, fields={}) => parent.postMessage({isStreamlitMessage:true, type:"streamlit:"+type, ...fields}, "*");
const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
const mix = (a,b,t) => a.map((v,i)=>v+(b[i]-v)*t);
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const palette = ["#ff7396","#58afff","#ffbf5b","#cf98ff","#4debc2","#ff975b",
                 "#9bafff","#a5e979","#ff94d2","#60ddeb","#ff877b","#ded974"];
const edges = [[0,1],[0,2],[1,3],[2,3],[4,5],[4,6],[5,7],[6,7],[0,4],[1,5],[2,6],[3,7]];
let args, clouds=[], dataFrames=[], now=0, playing=false, lastTick, pending=false, lastSent;
let yaw=0, elevation=Math.PI/2, radius=48, center=[0,0,0], baseCenter=center, baseRadius=radius;
let width=0, height=0, dpr=1, px, right, up, eye, program, pos, color, uniforms={};
let segments=[], activeSegment=-1, pendingCursor;
let pendingQuestion, deferredCommit=false;
let viewMode="orbit", azimuth=0, pitch=0, followDistance=15.6, driverFov=65;
let origin=[0,0,0], focal=1;
let showIds=true, drag, appliedFocus="";
function shader(type, source) {
  const s=gl.createShader(type); gl.shaderSource(s,source); gl.compileShader(s);
  if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
  return s;
}
let instancing, cubeBuffer, corner, lastVolumeView;
function prepareCube() {
  const vertices=[];
  // Each face uses its own four corners for a constant shade across both triangles.
  for(const [axis,sign,shade] of [[0,1,.86],[0,-1,.78],[1,1,.92],[1,-1,.82],[2,1,1],[2,-1,.72]]){
    for(const [a,b] of [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]]){
      const point=[0,0,0];
      point[axis]=sign*.5;point[(axis+1)%3]=a*sign*.5;point[(axis+2)%3]=b*.5;
      vertices.push(...point,shade);
    }
  }
  cubeBuffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,cubeBuffer);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(vertices),gl.STATIC_DRAW);
}
function initializeGL() {
  if (!gl) throw Error("当前浏览器未能启用 WebGL。请开启硬件加速并刷新。");
  program=gl.createProgram();
  gl.attachShader(program,shader(gl.VERTEX_SHADER,`
    attribute vec3 p; attribute vec3 c; attribute vec4 corner; uniform mat3 basis; uniform float edge; uniform vec3 origin,r,u,e;
    uniform bool perspective; uniform vec2 depth; uniform vec2 scale; uniform float stepSize,diameter; varying vec3 rgb;
    void main(){vec3 q=p*stepSize+origin+edge*(basis*corner.xyz);
      float d=-dot(q,e);
      gl_Position=vec4(dot(q,r)*scale.x,dot(q,u)*scale.y,
                       perspective ? depth.x*d+depth.y : d*0.001,perspective ? d : 1.);
      gl_PointSize=diameter;rgb=c*(edge>0. ? corner.w : 1.);}`));
  gl.attachShader(program,shader(gl.FRAGMENT_SHADER,`
    precision mediump float; varying vec3 rgb; uniform float opacity;
    void main(){gl_FragColor=vec4(rgb,opacity);}`));
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);pos=gl.getAttribLocation(program,"p");color=gl.getAttribLocation(program,"c");
  corner=gl.getAttribLocation(program,"corner");instancing=gl.getExtension("ANGLE_instanced_arrays");
  if(instancing)prepareCube();
  for(const k of ["perspective","depth","edge","basis","origin","r","u","e","scale","stepSize","diameter","opacity"]) uniforms[k]=gl.getUniformLocation(program,k);
  gl.enableVertexAttribArray(pos);gl.enableVertexAttribArray(color);
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(18/255,25/255,31/255,1);
}
function bytesFromBase64(encoded) {
  const raw=atob(encoded), bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  return bytes;
}
function upload(bytes){
  const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,bytes,gl.STATIC_DRAW);
  return b;
}
function surfaceBuffers(c){
  const xyz=new Int16Array(bytesFromBase64(c.xyz).buffer), rgb=bytesFromBase64(c.rgb);
  const faces=bytesFromBase64(c.faces);
  return Array.from({length:6},(_,face)=>{
    const bit=1<<face;
    let n=0;
    for(const mask of faces)if(mask&bit)n++;
    const packed=new Uint8Array(10*n), coords=new Int16Array(packed.buffer);
    for(let i=0,k=0;i<faces.length;i++){
      if(!(faces[i]&bit))continue;
      for(let axis=0;axis<3;axis++){
        coords[5*k+axis]=xyz[i*3+axis];packed[10*k+6+axis]=rgb[i*3+axis];
      }
      k++;
    }
    return {buffer:upload(packed),n};
  });
}
function loadFrames(frames) {
  const old=clouds;
  clouds=frames.map((frame,i)=>frame.clouds.map((c,j)=>{
    const previous=old[i]?.[j];
    if(previous && previous.source.xyz===c.xyz && previous.source.rgb===c.rgb && previous.source.faces===c.faces){
      previous.source=c;return previous;
    }
    const n=c.rgb.length/4;
    if(c.voxelEdge)return {source:c,faces:surfaceBuffers(c),n};
    return {source:c,pos:upload(bytesFromBase64(c.xyz)),color:upload(bytesFromBase64(c.rgb)),n};
  }));
  const live=new Set(clouds.flat());
  for(const b of old.flat())if(!live.has(b)){
    if(b.faces)b.faces.forEach(f=>gl.deleteBuffer(f.buffer));
    else {gl.deleteBuffer(b.pos);gl.deleteBuffer(b.color);}
  }
  dataFrames=frames.map(f=>({...f,byId:new Map(f.boxes.filter(b=>b.tracked).map(b=>[b.id,b]))}));
  segments=[];
  for(const [i,f] of dataFrames.entries()){
    if(!i || f.scene!==dataFrames[i-1].scene)segments.push({start:i,end:i,name:f.scene});
    f.segment=segments.length-1;
    segments[f.segment].end=i;
  }
  for(const s of segments){
    const origins=dataFrames.slice(s.start,s.end+1).map(f=>f.ego);
    const xs=origins.map(p=>p[0]),ys=origins.map(p=>p[1]);
    const low=[Math.min(...xs),Math.min(...ys)],high=[Math.max(...xs),Math.max(...ys)];
    s.center=[(low[0]+high[0])/2,(low[1]+high[1])/2,0];
    s.radius=(args.paired?54:42)+.5*Math.max(high[0]-low[0],high[1]-low[1]);
  }
}
function activateSegment(index){
  const n=dataFrames[index].segment;
  if(n===activeSegment)return;
  const s=segments[n];
  center=center.map((v,i)=>v+s.center[i]-baseCenter[i]);
  baseCenter=s.center;baseRadius=s.radius;activeSegment=n;
  $("segment").value=String(n);
  $("segment").title=s.name||"";
}
function scanLabel(index){
  const frame=dataFrames[index], local=frameLabel(frame.local??args.numbers[index]);
  return frame.playlistPosition!=null ? "#"+frame.playlistPosition+" · "+local : local;
}
function clockIndex() {
  let i=0, hi=args.times.length;
  while(i+1<hi) {
    const mid=(i+hi)>>1;
    if(args.times[mid]<=now)i=mid; else hi=mid;
  }
  const j=Math.min(i+1,args.times.length-1);
  if(dataFrames[j].segment!==dataFrames[i].segment)return [i,i,0];
  const fraction=i===j?0:clamp((now-args.times[i])/(args.times[j]-args.times[i]),0,1);
  return [i,j,fraction];
}
function commit(){
  if(!args.sync)return;
  // An automatic end-of-play cursor update must not interrupt an in-flight agent turn.
  if(pendingQuestion){deferredCommit=true;return;}
  const [i,j,t]=clockIndex(), index=t<.5?i:j;
  now=args.times[index];
  if(lastSent!==index){
    lastSent=index;pendingCursor={index, revision:performance.timeOrigin+performance.now()};
    send("setComponentValue",{value:pendingCursor,dataType:"json"});
  }
}
function playLabel() {
  const label=playing ? tr("暂停","Pause") : tr("播放","Play");
  $("play").dataset.playing=String(playing);
  $("play").title=label;
  $("play").setAttribute("aria-label",label);
  $("play").firstElementChild.textContent=playing ? "Ⅱ" : "▷";
}
function viewLabels(){
  $("viewpoint").options[0].text=elevation>1.564?tr("BEV 俯视","BEV · Overhead"):tr("自由视角","Free orbit");
  $("hint").textContent=viewMode==="driver"?tr("拖动环顾 · 滚轮调节视野","Drag to look around · Scroll to change field of view"):
    viewMode==="follow"?tr("拖动环绕自车 · 滚轮调节跟车距离","Drag to orbit the vehicle · Scroll to change following distance"):
    tr("拖动旋转 · Shift 或右键拖动平移 · 滚轮缩放","Drag to rotate · Shift-drag or right-drag to pan · Scroll to zoom");
}
function play(value){
  playing=value;lastTick=undefined;
  playLabel();
  if(value && now>=args.times.at(-1))now=0;
  if(!value)commit();
  request();
}
function setView(mode){
  viewMode=mode;$("viewpoint").value=mode;
  azimuth=0;pitch=mode==="driver"?Math.atan2(-.85,19.35):Math.atan2(-4.3,15);
  followDistance=Math.hypot(15,4.3);driverFov=65;
  viewLabels();
  if(mode==="orbit")reset();
  request();
}
function reset(){
  yaw=0;elevation=Math.PI/2;viewLabels();radius=baseRadius;center=[...baseCenter];request();
}
function resize(){
  const r=overlay.getBoundingClientRect();
  dpr=Math.min(devicePixelRatio||1,1.5);width=r.width;height=r.height;
  for(const c of [canvas,overlay]){
    c.width=Math.max(1,Math.round(width*dpr));c.height=Math.max(1,Math.round(height*dpr));
  }
  hud.setTransform(dpr,0,0,dpr,0,0);
  request();
}
function cameraDepth(p){
  return -dot(p.map((v,i)=>v-origin[i]),eye);
}
function project(p){
  const q=p.map((v,i)=>v-origin[i]);
  const depth=-dot(q,eye);
  if(viewMode!=="orbit" && depth<VehicleCamera.near*.999)return null;
  const scale=viewMode==="orbit"?px:focal/depth;
  return [width/2+scale*dot(q,right),height/2-scale*dot(q,up)];
}
function line(a,b){
  if(viewMode!=="orbit"){
    const d=cameraDepth(a),e=cameraDepth(b),near=VehicleCamera.near;
    if(d<near && e<near)return;
    if(d<near)a=mix(a,b,(near-d)/(e-d));
    else if(e<near)b=mix(a,b,(near-d)/(e-d));
  }
  const p=project(a),q=project(b);
  if(p && q){hud.moveTo(...p);hud.lineTo(...q);}
}
function path(points){
  hud.beginPath();
  for(let i=1;i<points.length;i++)line(points[i-1],points[i]);
  hud.stroke();
}
function carOutline(car, offset=0){
  hud.save();hud.translate(offset,0);hud.globalAlpha=1;hud.strokeStyle="#ffe289";hud.lineWidth=2;
  path([[2.2,0],[1.45,.94],[-2,.94],[-2,-.94],[1.45,-.94],[2.2,0]].map(([x,y])=>car.at(x,y,.25)));
  hud.restore();
}
function drawVoxels(b){
  if(!b.n)return;
  gl.uniform3fv(uniforms.origin,b.source.origin.map((v,i)=>v-origin[i]));
  gl.uniform1f(uniforms.stepSize,b.source.step);
  gl.uniform1f(uniforms.opacity,1);
  gl.uniform1f(uniforms.edge,b.source.voxelEdge);
  gl.uniformMatrix3fv(uniforms.basis,false,b.source.voxelRotation);
  instancing.vertexAttribDivisorANGLE(pos,1);instancing.vertexAttribDivisorANGLE(color,1);
  gl.bindBuffer(gl.ARRAY_BUFFER,cubeBuffer);gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner,4,gl.FLOAT,false,0,0);
  gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);
  for(let face=0;face<6;face++){
    const axis=face>>1;
    const normal=b.source.voxelRotation.slice(3*axis,3*axis+3);
    const surface=b.faces[face];
    if(!surface.n || (viewMode==="orbit" && dot(eye,normal)*(face%2?-1:1)<=0))continue;
    gl.bindBuffer(gl.ARRAY_BUFFER,surface.buffer);
    gl.vertexAttribPointer(pos,3,gl.SHORT,false,10,0);
    gl.vertexAttribPointer(color,3,gl.UNSIGNED_BYTE,true,10,6);
    instancing.drawArraysInstancedANGLE(gl.TRIANGLES,face*6,6,surface.n);
  }
  gl.disable(gl.CULL_FACE);gl.disable(gl.DEPTH_TEST);gl.disableVertexAttribArray(corner);
  instancing.vertexAttribDivisorANGLE(pos,0);instancing.vertexAttribDivisorANGLE(color,0);
  gl.uniform1f(uniforms.edge,0);
}
function drawPoints(b,first,count,alpha,diameter){
  if(!count || alpha<.01)return;
  gl.bindBuffer(gl.ARRAY_BUFFER,b.pos);gl.vertexAttribPointer(pos,3,gl.SHORT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,b.color);gl.vertexAttribPointer(color,3,gl.UNSIGNED_BYTE,true,0,0);
  gl.uniform3fv(uniforms.origin,b.source.origin.map((v,i)=>v-origin[i]));
  gl.uniform1f(uniforms.stepSize,b.source.step);gl.uniform1f(uniforms.diameter,diameter*dpr);
  gl.uniform1f(uniforms.opacity,alpha);gl.drawArrays(gl.POINTS,first,count);
}
// Full scans travel as binary media. Keep only a small playback window on the GPU.
const returnBuffers = new Map();
const scanCountFormat = new Intl.NumberFormat("en-US");
function prepareReturns(index){
  if (args.stream) return SceneStream.need(index);
  const wanted = new Map();
  for(const offset of [0,1,2,-1]){
    const frame=dataFrames[index+offset];
    for(const packet of [frame?.semanticScan,frame?.returns]){
      if(packet?.url)wanted.set(packet.url,packet);
    }
  }
  for(const [url,item] of returnBuffers){
    if(wanted.has(url))continue;
    item.controller?.abort();
    if(item.buffer)gl.deleteBuffer(item.buffer);
    if(item.color)gl.deleteBuffer(item.color);
    returnBuffers.delete(url);
  }
  for(const [url,packet] of wanted){
    const previous=returnBuffers.get(url);
    if(previous && !(previous.retryAt && performance.now()>=previous.retryAt))continue;
    const item={controller:new AbortController()};
    returnBuffers.set(url,item);
    fetch(url,{signal:item.controller.signal}).then(async response=>{
      if(!response.ok)throw Error(String(response.status));
      const data=await response.arrayBuffer();
      if(data.byteLength!==packet.count*(packet.groups ? 9 : 6))throw Error("点数不匹配");
      if(returnBuffers.get(url)!==item)return;
      item.buffer=upload(new Uint8Array(data,0,packet.count*6));
      if(packet.groups)item.color=upload(new Uint8Array(data,packet.count*6));
      lastVolumeView=null;request();
    }).catch(error=>{
      if(item.controller.signal.aborted)return;
      item.error=error.message;
      if(packet.groups){
        item.retryAt=performance.now()+3000;
        setTimeout(()=>{if(returnBuffers.get(url)===item)request();},3100);
      }
      request();
    });
  }
  const packet=dataFrames[index].semanticScan ?? dataFrames[index].returns;
  const item=returnBuffers.get(packet?.url);
  const failure = (entry, grouped) => entry?.error && ((grouped ? tr("点云加载失败","Point cloud failed to load") :
    tr("回波加载失败","LiDAR returns failed to load")) + " · " + observationLabel(entry.error));
  const label=packet?.url && !item?.buffer ? (failure(item,false) || tr("正在加载实测回波…","Loading measured returns…")) : returnNote(packet?.note);
  let note=label||"";
  if(packet?.groups){
    const next=dataFrames[index+1]?.semanticScan;
    const pendingNext=playing && next && !returnBuffers.get(next.url)?.buffer;
    const counts=scanCountFormat.format(packet.count)+" / "+scanCountFormat.format(packet.rawCount)+tr(" 点"," points");
    note=item?.buffer ? scanLabel(index)+tr(" · 显示 "," · Displaying ")+counts : (failure(item,true) || tr("正在加载当前帧点云…","Loading this frame…"));
    if(item?.buffer && pendingNext)note+=" · "+(failure(returnBuffers.get(next.url),true) || tr("正在缓冲下一帧","Buffering next frame"));
  }
  $("returns-note").toggleAttribute("data-warning",!!note && (!packet?.groups || item?.error || note.includes("缓冲") || note.includes("Buffering")));
  if($("returns-note").textContent!==note)$("returns-note").textContent=note;
}
function drawReturns(packet, onVolume=false, alpha=1){
  const buffer=returnBuffers.get(packet?.url)?.buffer;
  if(!buffer || alpha<.01)return;
  gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  gl.vertexAttribPointer(pos,3,gl.SHORT,false,0,0);
  gl.disableVertexAttribArray(color);
  gl.uniform3fv(uniforms.origin,packet.origin.map((v,i)=>v-origin[i]));
  gl.uniform1f(uniforms.stepSize,packet.step);
  gl.uniform1f(uniforms.diameter,dpr*(onVolume?1.25:1.55));
  gl.uniform1f(uniforms.opacity,alpha*(onVolume ? .48 : .55));
  gl.vertexAttrib3f(color,.52,.66,.71);
  gl.drawArrays(gl.POINTS,packet.current,packet.count-packet.current);
  gl.vertexAttrib3f(color,.84,.94,.99);
  gl.uniform1f(uniforms.opacity,alpha*(onVolume ? .65 : .93));
  gl.drawArrays(gl.POINTS,0,packet.current);
  gl.enableVertexAttribArray(color);
}
// Cuboid axes are reconstructed at each sample, keeping turns rigid and
// treating opposite detector headings as equivalent for the box footprint.
function interpolateBox(first,second,t){
  const delta=(p,q)=>p.map((v,i)=>v-q[i]);
  const normalized=v=>{const n=Math.hypot(...v);return v.map(x=>x/n);};
  const axes=box=>[1,2,4].map(k=>delta(box[k],box[0]));
  const a=axes(first), b=axes(second);
  if(dot(a[0],b[0])<0){b[0]=b[0].map(x=>-x);b[1]=b[1].map(x=>-x);}
  const x=normalized(mix(normalized(a[0]),normalized(b[0]),t));
  const y0=mix(normalized(a[1]),normalized(b[1]),t), along=dot(x,y0);
  const y=normalized(y0.map((v,k)=>v-along*x[k]));
  const z=[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]];
  const size=a.map((v,k)=>(Math.hypot(...v)*(1-t)+Math.hypot(...b[k])*t)*.5);
  const middle=mix(mix(first[0],first[7],.5),mix(second[0],second[7],.5),t);
  return first.map((_,k)=>middle.map((v,d)=>v+((k&1)?1:-1)*size[0]*x[d]
    +((k&2)?1:-1)*size[1]*y[d]+((k&4)?1:-1)*size[2]*z[d]));
}
function boxLayer(b,next,t,alpha,idx,occupied){
  if(alpha<.04)return;
  const corners=next && t>0 ? interpolateBox(b.corners,next.corners,t) : b.corners;
  const selected=((args.fusion ? FusionDesk.selected() : args.focus)===b.id || args.focusIds?.includes(b.id)) && (b.tracked || idx===args.index);
  const tint=selected?"#fff387":b.difference?"#ff4fa0":b.color || (b.source==="annotation"?"#5abfb1":palette[(Number(b.id.slice(1))-1)%palette.length]);
  hud.globalAlpha=alpha*((b.tracked || selected) ? .98 : .7);hud.strokeStyle=tint;
  hud.lineWidth=selected||b.difference?3:b.tracked?1.65:1;const label=project(corners[7]);
  if(b.dashed && !selected)hud.setLineDash([4,3]);
  hud.beginPath();for(const [a,z] of edges){line(corners[a],corners[z]);}hud.stroke();
  if(b.dashed && !selected)hud.setLineDash([]);
  if(b.trail?.length){
    const trail=b.trail;
    if(next?.trail?.length)path([...trail,mix(trail.at(-1),next.trail.at(-1),t)]);else path(trail);
  }
  if(label && (b.tracked && showIds && !b.dashed || selected) && alpha>.5){
    const x=label[0]+3,y=label[1]-3;
    const text=Number.isFinite(b.score) ? FusionDesk.boxName(b)+" "+(b.score*100).toFixed(1)+"%" : b.id;
    const cell=Math.floor(x/(Number.isFinite(b.score)?96:40))+","+Math.floor(y/15);
    if(selected || !occupied.has(cell)){
      occupied.add(cell);hud.fillStyle="#111920eb";hud.fillRect(x-2,y-11,Math.max(33,hud.measureText(text).width+6),15);
      hud.fillStyle=tint;hud.fillText(text,x,y);
    }
  }
}
function draw(ts){
  pending=false;if(!args || !program || !width)return;
  if(playing){
    if(lastTick!==undefined){
      let nextTime=Math.min(now+(ts-lastTick)*Number($("speed").value)/1000,args.times.at(-1));
      const index=visibleIndex(), scan=dataFrames[index].semanticScan;
      if(scan){
        const next=dataFrames[index+1]?.semanticScan;
        if(args.stream ? !SceneStream.ready(scan) || (next && !SceneStream.ready(next)) :
           !returnBuffers.get(scan.url)?.buffer || (next && !returnBuffers.get(next.url)?.buffer))
          nextTime=now;
        else if(next)nextTime=Math.min(nextTime,args.times[index+1]);
      }
      now=nextTime;
    }
    lastTick=ts;
    if(now>=args.times.at(-1)){playing=false;playLabel();commit();}
  }
  const [i,j,t]=clockIndex(), current=dataFrames[i], next=dataFrames[j];
  activateSegment(i);
  const a=Math.sin(yaw),b=Math.cos(yaw),c=Math.cos(elevation),s=Math.sin(elevation);
  right=[a,-b,0];up=[b*s,a*s,c];eye=[-b*c,-a*c,s];px=Math.min(args.paired ? width/2 : width,height)/(2*radius);
  const car=VehicleCamera.pose(current,next,t);
  const perspective=viewMode!=="orbit";
  origin=center;
  if(perspective){
    const camera=VehicleCamera.view(car,viewMode,azimuth,pitch,followDistance);
    origin=camera.position;right=camera.right;up=camera.up;eye=camera.back;
  }
  focal=height/(2*Math.tan((viewMode==="driver"?driverFov:60)*Math.PI/360));
  const pixels=perspective?focal:px;
  const visible=t<.5?i:j;
  if(args.fusion)FusionDesk.displayFrame(dataFrames[visible],args.numbers[visible]);
  else updateActiveCard(visible);
  prepareReturns(visible);
  ReviewDesk.update(visible);
  const returns=dataFrames[visible].returns;
  const volume=clouds[visible].find(buf=>buf.source.voxelEdge);
  const view=[visible,viewMode,pixels,...origin,...right,...up,canvas.width,canvas.height].join(",");
  if(!volume || lastVolumeView!==view){
    gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform3fv(uniforms.r,right);gl.uniform3fv(uniforms.u,up);gl.uniform3fv(uniforms.e,eye);
    gl.uniform1i(uniforms.perspective,perspective?1:0);
    const {far,near}=VehicleCamera;
    gl.uniform2f(uniforms.depth,(far+near)/(far-near),-2*far*near/(far-near));
    gl.uniform2f(uniforms.scale,2*pixels/width,2*pixels/height);
    if(volume){
      if(args.paired){
        const half=Math.floor(canvas.width/2);
        gl.uniform2f(uniforms.scale,4*pixels/width,2*pixels/height);
        clouds[visible].forEach((layer,k)=>{
          gl.viewport(k*half,0,k===0?half:canvas.width-half,canvas.height);
          drawVoxels(layer);drawReturns(returns,true);
        });
      }else {
        drawVoxels(volume);
        drawReturns(returns,true);
        // Native error voxels must stay visible even inside coarser background blocks.
        for(const layer of clouds[visible].slice(1)){
          gl.clear(gl.DEPTH_BUFFER_BIT);
          drawVoxels(layer);
        }
      }
    }else if(dataFrames[visible].semanticScan){
      if(dataFrames[visible].accumulateHistory && !disabledLayers.has("context")){
        const start=segments[dataFrames[visible].segment].start;
        for(let k=start;k<visible;k++){
          for(const buf of clouds[k])drawPoints(buf,0,buf.n,.60,1.35);
        }
      }
      if(!disabledLayers.has("context"))drawReturns(returns);
      const packet=dataFrames[visible].semanticScan, item=returnBuffers.get(packet.url);
      if(item?.buffer){
        const buf={source:packet,pos:item.buffer,color:item.color};
        for(const group of packet.groups)if(!disabledLayers.has(group.layer))
          drawPoints(buf,group.first,group.count,group.opacity??1,group.diameter);
      }
    }else {
      if(i!==j && !clouds[i].length && !clouds[j].length &&
         returnBuffers.get(current.returns?.url)?.buffer && returnBuffers.get(next.returns?.url)?.buffer){
        drawReturns(current.returns,false,1-t);
        drawReturns(next.returns,false,t);
      }else if(!dataFrames[visible].inspection || !disabledLayers.has("context")) drawReturns(returns);
      const foreground=[];
      const drawLayer=(buf,k)=>{
        const n=buf.source.persistent, diameter=buf.source.diameter||1.65;
        const alpha=buf.source.opacity??1;
        drawPoints(buf,0,n,(k<=i?1:t)*alpha,diameter);
        const opacity=k===i?1-t:k===j?t:0;
        drawPoints(buf,n,buf.n-n,opacity*alpha,diameter);
      };
      // A frame-local selection shows that complete keyframe without trails from other observations.
      if(args.fusion || dataFrames[visible].scopedSelection){
        for(const buf of clouds[visible]){
          if(!buf.source.normalView && !disabledLayers.has(buf.source.layer))drawPoints(buf,0,buf.n,buf.source.opacity??1,buf.source.diameter||1.65);
        }
      }else for(let k=segments[current.segment].start;k<=j;k++)for(const buf of clouds[k]){
        if(dataFrames[k].scopedSelection && !buf.source.normalView)continue;
        if(buf.source.foreground)foreground.push([buf,k]);
        else drawLayer(buf,k);
      }
      for(const [buf,k] of foreground)drawLayer(buf,k);
    }
    lastVolumeView=volume?view:null;
  }
  hud.clearRect(0,0,width,height);
  if(args.paired){
    hud.strokeStyle="#536b78";hud.beginPath();hud.moveTo(width/2,0);hud.lineTo(width/2,height);hud.stroke();
    hud.font="bold 15px system-ui";
    [tr("OccProphet 预测","OccProphet prediction"),tr("原始标注","Ground truth")].forEach((label,k)=>{
      const x=k*width/2+12;
      hud.fillStyle="#24292ce8";hud.fillRect(x,48,hud.measureText(label).width+16,26);hud.fillStyle="#e5edf5";hud.fillText(label,x+8,67);
    });
    if(viewMode==="follow"){carOutline(car,-width/4);carOutline(car,width/4);}
    $("frame").textContent=frameLabel(args.numbers[visible])+" · +"+dataFrames[visible].horizon.toFixed(2)+" s";
    $("timeline").value=now;
    if(playing)request();
    return;
  }
  hud.globalAlpha=.18;hud.strokeStyle="#a3b5bd";hud.lineWidth=.65;
  $("grid").hidden=perspective;
  if(!perspective && ReviewDesk.grid){
    const span=radius*Math.max(width,height)/Math.min(width,height)*1.6, step=span>220?50:10;
    for(let x=Math.floor((center[0]-span)/step)*step;x<=center[0]+span;x+=step)
      path([[x,center[1]-span,0],[x,center[1]+span,0]]);
    for(let y=Math.floor((center[1]-span)/step)*step;y<=center[1]+span;y+=step)
      path([[center[0]-span,y,0],[center[0]+span,y,0]]);
  }
  hud.font="10px system-ui";const occupied=new Set();
  if(args.fusion){
    for(const box of dataFrames[visible].boxes)boxLayer(box,null,0,1,visible,occupied);
  }else if (!dataFrames[visible].inspection || !disabledLayers.has("boxes")) {
    for(const box of current.boxes){
      const match=box.tracked?next.byId.get(box.id):undefined;
      boxLayer(box,match,t,match||i===j?1:1-t,i,occupied);
    }
    if(i!==j)for(const box of next.boxes)if(!box.tracked||!current.byId.has(box.id))boxLayer(box,null,0,t,j,occupied);
  }
  if(!perspective){
    if(px>5) ReviewDesk.vehicle(car);
    else {
    const ego=car.origin,[ex,ey]=project(ego);
    const forward=car.forward;
    const heading=project(ego.map((v,d)=>v+forward[d]));
    hud.globalAlpha=1;hud.save();hud.translate(ex,ey);hud.rotate(Math.atan2(heading[1]-ey,heading[0]-ex));
    hud.fillStyle="#fff3ae";hud.strokeStyle="#243240";hud.lineWidth=1.3;
    hud.beginPath();hud.moveTo(8,0);hud.lineTo(-5,4);hud.lineTo(-3,0);hud.lineTo(-5,-4);hud.closePath();hud.fill();hud.stroke();hud.restore();
    }
    hud.globalAlpha=1;
    const meters=[1,2,5,10,20,50,100].find(m=>m*px>=36)||100;
    hud.strokeStyle="#dce9f0";hud.lineWidth=1.5;hud.beginPath();hud.moveTo(12,height-13);hud.lineTo(12+meters*px,height-13);hud.stroke();
    hud.fillStyle="#dce9f0";hud.fillText(meters+" m",12,height-19);
  }else if(viewMode==="follow")carOutline(car);
  ReviewDesk.markers(visible);
  $("frame").textContent=ReviewDesk.number(visible);$("timeline").value=now;
  if(playing)request();
}
const disabledLayers = new Set();
let activeCard = -1, inspectionSignature = "";
function visibleIndex() {
  const [a,b,t] = clockIndex();
  return t < .5 ? a : b;
}
function seekFrame(index) {
  if (!args || index < 0 || index >= dataFrames.length) return;
  now = args.times[index];
  activateSegment(index);
  play(false);
}
const recallLeft=44, recallRight=5;
function recallX(index,width){
  const fraction = dataFrames.length === 1 ? 0.5 : index / (dataFrames.length - 1);
  return recallLeft + (width - recallLeft - recallRight) * fraction;
}
function updateReviewReadout(index){
  const row=dataFrames[index]?.inspection;
  if(row?.kind==="nearest"){
    const scan=row.frameNumber?String(dataFrames[index].local??args.numbers[index]):String(args.numbers[index]).padStart(6,"0");
    const status=row.instanceId==null?tr("无可确定的最近实例","No identifiable nearest instance"):
      (row.estimated?tr("估计实例 ","Estimated ID "):"")+"#"+row.instanceId+" · "+row.points.toLocaleString()+tr(" 个标注点"," labeled points")+" · "+row.distance.toFixed(2)+" m";
    const tie=row.tied>1?tr(" · 并列，取最小实例 ID"," · Distance tie, lowest ID shown"):"";
    $("instance-readout").textContent=(row.frameNumber?tr("帧 ","Frame "):tr("扫描 ","Scan "))+scan+" · "+observationLabel(row.label)+" · "+status+tie;
    const dot=$("layer-controls").querySelector('[data-layer="target"] i');
    if(dot)dot.style.background=row.color||"#85909a";
    return;
  }
  if(row?.kind!=="instance_review")return;
  const parts=[observationLabel(row.label),tr("扫描 ","Scan ")+String(row.scan).padStart(6,"0"),observationLabel(row.status)];
  if(row.points!=null)parts.push(row.points.toLocaleString()+tr(" 个标注点"," annotated points"));
  if(row.distance_m!=null)parts.push(tr("最近点 ","Nearest point ")+row.distance_m.toFixed(2)+" m");
  if(row.models.length){
    const percent=x=>x==null?"—":x.toFixed(2)+"%";
    parts.push((row.isRetest?tr("旧模型 ","Original "):"A ")+percent(row.recall_a),(row.isRetest?tr("复测 ","Retest "):"B ")+percent(row.recall_b));
    if(row.corrected!=null){
      parts.push((row.isRetest?tr("修复 ","Repaired "):tr("纠正 ","Corrected "))+row.corrected+tr(" 点"," points"),tr("新增漏分 ","New misses ")+row.regressed+tr(" 点"," points"));
      if(row.isRetest)parts.push(tr("仍漏 ","Still missed ")+row.still_missed+tr(" 点"," points"));
    }
  }
  $("instance-readout").textContent=parts.join(" · ");
  $("recall-cursor").style.left=recallX(index,$("recall-chart").clientWidth)+"px";
}
function drawRecallChart(){
  const area=$("recall-chart"),canvas=$("recall-lines");
  if($("instance-review").hidden || area.hidden || !area.clientWidth || !dataFrames[0]?.inspection?.models?.length)return;
  const w=area.clientWidth,h=area.clientHeight,ratio=Math.min(devicePixelRatio||1,2);
  canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
  const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);
  const rows=dataFrames.map(f=>f.inspection);
  const values=rows.flatMap(r=>[r.recall_a,r.recall_b]).filter(Number.isFinite);
  const low=values.length?Math.max(0,Math.min(99,Math.floor(Math.min(...values)))):0;
  const high=values.length?Math.min(100,Math.max(low+1,Math.ceil(Math.max(...values)))):100;
  const y=v=>7+(h-15)*(high-v)/(high-low);
  ctx.font="10px system-ui";ctx.textBaseline="middle";const style=getComputedStyle(document.documentElement);ctx.fillStyle=style.getPropertyValue("--sub");
  for(const v of [low,high]){
    ctx.fillText(v+"%",1,y(v));ctx.strokeStyle=style.getPropertyValue("--rule");ctx.beginPath();
    ctx.moveTo(recallLeft,y(v));ctx.lineTo(w-recallRight,y(v));ctx.stroke();
  }
  for(const [field,color,dash] of [["recall_a",style.getPropertyValue("--ink"),[]],["recall_b",style.getPropertyValue("--sub"),[4,3]]]){
    ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=1.8;ctx.setLineDash(dash);ctx.beginPath();
    let connected=false;
    rows.forEach((r,i)=>{
      if(r[field]==null){connected=false;return;}
      const x=recallX(i,w),v=y(r[field]);
      if(connected)ctx.lineTo(x,v);else ctx.moveTo(x,v);
      if(!connected || rows.length<32)ctx.fillRect(x-1,v-1,2,2);
      connected=true;
    });
    ctx.stroke();
  }
  updateReviewReadout(visibleIndex());
}
$("recall-chart").onclick=e=>{
  const r=e.currentTarget.getBoundingClientRect();
  const fraction=clamp((e.clientX-r.left-recallLeft)/Math.max(1,r.width-recallLeft-recallRight),0,1);
  seekFrame(Math.round(fraction*(dataFrames.length-1)));
};
new ResizeObserver(drawRecallChart).observe($("recall-chart"));
function updateActiveCard(index) {
  if(args.stream)return SceneStream.rail(index);
  if (activeCard === index) return;
  const rail = $("frame-cards"), old = rail.children[activeCard], card = rail.children[index];
  if (old) old.removeAttribute("aria-current");
  selectProfileFrame(index);
  activeCard = index;
  updateReviewReadout(index);
  $("prev").disabled = index === 0;
  $("next").disabled = index === dataFrames.length - 1;
  if (!card) return;
  card.setAttribute("aria-current", "true");
  const left = card.getBoundingClientRect().left - rail.getBoundingClientRect().left;
  if (left < 0 || left + card.offsetWidth > rail.clientWidth)
    rail.scrollLeft += left < 0 ? left : left + card.offsetWidth - rail.clientWidth;
}
function profileCount(frame,kind) {
  const row=frame.inspection;
  if (!row) return null;
  if(kind==="errors") return (row.fn||0)+(row.fp||0);
  return row.points;
}
function buildFrameProfile(kind) {
  const bars=$("profile-bars"), axis=$("profile-axis"), panel=$("frame-profile");
  const values=dataFrames.map(frame=>profileCount(frame,kind));
  bars.replaceChildren();axis.replaceChildren();
  panel.hidden=dataFrames.length<2 || !values.some(Number.isFinite) || $("frame-cards").hidden;
  if(dataFrames.length<2 || !values.some(Number.isFinite))return;
  const peak=Math.max(1,...values.filter(Number.isFinite));
  $("profile-metric").textContent=kind==="errors"?tr("逐帧错误点数","Error points by frame"):
    kind==="instance_review"?tr("逐帧实例标注点数","Instance points by frame"):tr("逐帧目标点数","Target points by frame");
  bars.replaceChildren(...values.map((value,i)=>{
    const bar=document.createElement("button"), fill=document.createElement("i");
    bar.type="button";bar.tabIndex=-1;
    bar.title=scanLabel(i)+" · "+(value==null?"—":value.toLocaleString()+tr(" 点"," points"));
    bar.setAttribute("aria-label",bar.title);
    if(kind==="nearest")fill.style.background=dataFrames[i].inspection.color||"#85909a";
    fill.style.setProperty("--bar-height",(100*(value??0)/peak)+"%");
    bar.append(fill);bar.onclick=()=>seekFrame(i);return bar;
  }));
  for(const i of [0,dataFrames.length-1]){const label=document.createElement("span");label.textContent=scanLabel(i);axis.append(label);}
}
function selectProfileFrame(index){
  const bars=$("profile-bars"),current=bars.children[index];
  if(!current)return;
  bars.children[activeCard]?.removeAttribute("aria-current");
  current.setAttribute("aria-current","true");$("profile-value").textContent=current.title;
}
function buildFrameRail() {
  if(args.stream)return SceneStream.rail(visibleIndex(),true);
  const inspected = dataFrames.filter(f => f.inspection);
  const kind = inspected[0]?.inspection.kind;
  const review=kind==="instance_review"?inspected[0].inspection:null;
  $("instance-review").hidden=!review && kind!=="nearest";
  $("recall-series").hidden=$("recall-chart").hidden=!review?.models.length;
  if(review?.models.length){
    $("series-a").textContent=(review.isRetest?"":"A · ")+review.models[0];
    $("series-b").textContent=(review.isRetest?tr("复测 · ","Retest · "):"B · ")+review.models[1];
    drawRecallChart();
  }
  const signature = JSON.stringify([args.queryScope, kind, args.seekToken]);
  if (signature !== inspectionSignature) {
    disabledLayers.clear();
    if (kind === "errors") disabledLayers.add("boxes");
  }
  inspectionSignature = signature;
  const rail = $("frame-cards"), controls = $("layer-controls");
  $("inspection").hidden = dataFrames.length < 2 && !review;
  $("rail-title").textContent = (kind ? tr("逐帧结果 · ","Frame results · ") + inspected.length + " / " + dataFrames.length + tr(" 帧"," frames") :
                                tr("关键帧 · ","Keyframes · ") + dataFrames.length) + (rail.hidden ? " ▸" : " ▾");
  const layers = review ? [["target","实例","#ffd166"]] : kind === "errors" ? [["fn","漏分","#ffae37"],["fp","误检","#ec579e"]] :
                 kind === "nearest" ? [["target","目标",inspected[0].inspection.color||"#85909a"]] :
                 kind === "selection" ? [["target","目标",inspected[0].inspection.color||"#168b73"]] : [];
  if(review?.models.length)layers.push(["corrected",review.isRetest?"已修复":"纠正","#20c997"],["regressed","新增漏分","#ff8b43"]);
  if (kind && inspected.some(f => f.clouds.some(c => c.layer === "context") || f.semanticScan?.groups.some(g => g.layer === "context") || f.returns)) layers.push(["context","背景","#87939e"]);
  if (kind && inspected.some(f => f.boxes.length)) layers.push(["boxes","目标框","#5abfb1"]);
  controls.replaceChildren(...layers.map(([id,name,color]) => {
    const button = document.createElement("button"), dot = document.createElement("i");
    button.type = "button"; button.dataset.layer = id; dot.style.background = color;
    button.append(dot, observationLabel(name));
    button.setAttribute("aria-pressed", String(!disabledLayers.has(id)));
    button.onclick = () => {
      if (disabledLayers.has(id)) disabledLayers.delete(id); else disabledLayers.add(id);
      button.setAttribute("aria-pressed", String(!disabledLayers.has(id)));
      request();
    };
    return button;
  }));
  const errorPeak = Math.max(1,...inspected.map(f => (f.inspection.fn || 0) + (f.inspection.fp || 0)));
  rail.replaceChildren(...dataFrames.map((frame,i) => {
    const button = document.createElement("button"), info = document.createElement("span"), row = frame.inspection;
    const label = scanLabel(i);
    if(frame.playlistPosition!=null && i && frame.scene!==dataFrames[i-1].scene)button.dataset.sceneStart="true";
    button.className = "frame-card"; button.type = "button";
    const badge=document.createElement("b");badge.textContent=ReviewDesk.number(i);
    button.append(badge);button.setAttribute("aria-label",label);
    if(review){
      info.textContent=row.status!=="可见"?observationLabel(row.status):row.corrected!=null?tr("纠 ","Fixed ")+row.corrected+tr(" · 漏 "," · New ")+row.regressed:row.points+tr(" 个标注点"," annotated points");
      button.append(info);
    }else if (row?.kind === "nearest") {
      info.textContent=row.instanceId==null?tr("无可确定实例","No target"):"#"+row.instanceId+" · "+row.points.toLocaleString()+tr(" 点"," pts");
      info.style.borderInlineStart="3px solid "+(row.color||"#85909a");
      info.style.paddingInlineStart="4px";
      button.append(info);
    }else if (row?.kind === "errors") {
      info.textContent = tr("漏 ","FN ") + row.fn.toLocaleString() + tr(" · 误 "," · FP ") + row.fp.toLocaleString();
      const bar = document.createElement("span"); bar.className = "mix";
      for (const [value,tint] of [[row.fn,"#ffae37"],[row.fp,"#ec579e"]]) {
        const part = document.createElement("i");
        part.style.width = (100 * value/errorPeak) + "%"; part.style.background = tint; bar.append(part);
      }
      button.append(info,bar);
    } else {
      info.textContent = row ? row.points.toLocaleString() + tr(" 个目标点"," target points") :
                         kind ? tr("范围外","Out of scope") : frame.boxes.length ? frame.boxes.length + tr(" 个框"," boxes") : (args.times[i]-args.times[0]).toFixed(2) + " s";
      button.append(info);
    }
    button.title = [frame.scene, label, observationLabel(row?.category || row?.label), info.textContent].filter(Boolean).join(" · ");
    button.onclick = () => seekFrame(i);
    return button;
  }));
  ReviewDesk.strip(kind);
  buildFrameProfile(kind);
  activeCard = -1;
}
$("rail-title").onclick = () => {
  const rail = $("frame-cards");
  rail.hidden = !rail.hidden;
  $("strip").setAttribute("aria-expanded", String(!rail.hidden));
  $("frame-profile").hidden = rail.hidden || !$("profile-bars").childElementCount;
  $("rail-title").setAttribute("aria-expanded", String(!rail.hidden));
  $("rail-title").textContent = $("rail-title").textContent.slice(0,-1) + (rail.hidden ? "▸" : "▾");
};
$("prev").onclick = () => seekFrame(visibleIndex()-1);
$("next").onclick = () => seekFrame(visibleIndex()+1);
function request(){if(!pending){pending=true;requestAnimationFrame(draw);}}
// Read by the local chat control synchronously when the user sends a question.
window.driveAgentSnapshot = (scope, requestId) => {
  if (!scope || scope!==args?.queryScope || !dataFrames.length || pendingQuestion) return null;
  const index=visibleIndex();
  if (args.fusion && args.stream) {
    if (!returnBuffers.get(dataFrames[index].semanticScan.url)?.buffer) return null;
    seekFrame(index);
  }
  pendingQuestion=requestId;
  const selection=FusionDesk.selected();
  return {scope:args.queryScope,index,mode:viewMode,
    selection:args.fusion && dataFrames[index].byId.has(selection) ? selection : undefined};
};
function update(data){
  if(!program)return;
  if(data.frames[0]?.clouds.some(c=>c.voxelEdge) && !instancing)throw Error("显示占用体素需要浏览器支持 WebGL 实例化渲染，请开启硬件加速。");
  $("error").hidden=true;lastVolumeView=null;
  const previous=args;args=data;loadFrames(data.frames);ReviewDesk.reset();
  const fresh=!previous || previous.key!==data.key;
  FusionDesk.configure(data,previous);
  $("segment").hidden=!data.frames[0].scene;
  $("segment").replaceChildren(...segments.map((s,i)=>new Option((data.frames[0].playlistPosition!=null?(i+1)+" · ":"")+(s.name||""),String(i))));
  $("boundaries").replaceChildren(...segments.slice(1).map(s=>new Option(s.name,data.times[s.start])));
  $("segment").value=String(activeSegment);
  $("play").disabled=data.frames.length<2;
  const targetIndex=fresh ? (data.initialIndex ?? data.index) : data.index;
  if(fresh){activeSegment=-1;activateSegment(targetIndex);reset();if(data.fusion){setView("follow");showIds=!!data.frames[0]?.showBoxScores;}}
  if(fresh || data.cursorAck?.revision===pendingCursor?.revision)pendingCursor=undefined;
  if(fresh || (!pendingCursor && previous.index!==data.index && lastSent!==data.index) ||
     JSON.stringify(previous?.seekToken)!==JSON.stringify(data.seekToken)){
    now=data.times[targetIndex];activateSegment(targetIndex);playing=false;playLabel();
  }
  if(!pendingCursor)lastSent=data.index;
  if(data.focus==="tracked_pair" && (data.focus!==appliedFocus || previous?.index!==data.index || previous?.seekToken!==data.seekToken)){
    const corners=data.frames[data.index].boxes.flatMap(box=>box.corners);
    if(corners.length){
      const low=[0,1,2].map(axis=>Math.min(...corners.map(p=>p[axis])));
      const high=[0,1,2].map(axis=>Math.max(...corners.map(p=>p[axis])));
      center=mix(low,high,.5);
      radius=Math.max(9,.75*Math.hypot(...high.map((v,i)=>v-low[i])));
    }
  }else if(data.focus && (data.focus!==appliedFocus || previous?.index!==data.index)){
    const box=data.frames[data.index].boxes.find(b=>b.id===data.focus);
    if(box){center=mix(box.corners[0],box.corners[7],.5);radius=13;}
  }else if(!data.focus && appliedFocus)reset();
  const selection=data.highlightCommand;
  if(selection && selection.id===data.focus && selection.revision!==previous?.highlightCommand?.revision){
    const [i,j,t]=clockIndex();
    // If the analysed car has left the screen during the reply, show the observation that matched.
    if(!dataFrames[t<.5?i:j].byId.has(selection.id) && dataFrames[selection.index]?.byId.has(selection.id)){
      now=data.times[selection.index];activateSegment(selection.index);play(false);
    }
  }
  if(data.cameraCommand && data.cameraCommand.revision!==previous?.cameraCommand?.revision){
    setView(data.cameraCommand.mode);
  }
  if(previous?.queryScope!==data.queryScope){
    pendingQuestion=undefined;deferredCommit=false;
  }
  if(pendingQuestion && data.questionAck===pendingQuestion){
    pendingQuestion=undefined;
    if(deferredCommit && !playing)commit();
    deferredCommit=false;
  }
  if(!data.fusion)buildFrameRail();
  if(data.frames[targetIndex]?.targets && data.seekToken!==previous?.seekToken)ReviewDesk.fitTargets();
  if(data.playRequest && previous?.playRequest!==data.playRequest){
    now=data.times[0];activateSegment(0);play(true);
  }
  appliedFocus=data.focus;
  $("timeline").max=data.times.at(-1);
  const boxLabels = !!(data.fusion && data.frames[0]?.showBoxScores);
  $("ids").dataset.en = boxLabels ? "Box labels" : "IDs";
  $("ids").textContent = boxLabels ? tr("框标签","Box labels") : tr("编号","IDs");
  $("ids").setAttribute("aria-pressed",String(showIds));
  $("ids").hidden=!(data.fusionMeta?.hasBoxes ?? data.frames.some(f=>f.boxes.some(b=>b.tracked)));
  renderLegend(data);
  request();
}
function renderLegend(data){
  const legend=[...data.legend];
  if(data.frames.some(f=>f.returns?.count))legend.push(["实测雷达回波","#a5bec8"]);
  if(data.intensity)legend.push(["反射强度  0 → 255","linear-gradient(90deg,#440154,#fde725)"]);
  if(data.frames.some(f=>f.boxes.some(b=>b.source==="annotation")))legend.push([data.fusion?"标注框":"G · 原始标注轨迹",data.fusion?"#62d4bf":"#5abfb1"]);
  if(data.frames.some(f=>f.boxes.some(b=>b.source==="prediction" && !b.detector)))legend.push([data.fusion?(data.frames[0].detector || "模型")+" 预测框":"T · 模型预测轨迹",data.fusion?"#ffa45e":palette[0]]);
  if(!data.paired)legend.push(["自车 · 箭头为车头方向","#fff3ae"]);
  $("legend").replaceChildren(...legend.map(([label,tint])=>{
    const row=document.createElement("div"),swatch=document.createElement("i");
    swatch.style.background=tint;row.append(swatch,document.createTextNode(observationLabel(label)));return row;
  }));
  request();
}
overlay.onpointerdown=e=>{
  overlay.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2||e.button===1};
};
overlay.onpointermove=e=>{
  if(!drag||!right)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(viewMode!=="orbit"){
    azimuth-=dx*.008;pitch=clamp(pitch+dy*.006,-1.38,viewMode==="follow"?-.03:1.38);
  }else if(drag.pan)center=center.map((v,i)=>v+(-dx*right[i]+dy*up[i])/px);
  else{
    yaw+=dx*.008;elevation=clamp(elevation+dy*.009,.04,Math.PI/2);
    const label=elevation>1.564?tr("BEV 俯视","BEV · Overhead"):tr("自由视角","Free orbit");
    if($("viewpoint").options[0].text!==label)$("viewpoint").options[0].text=label;
  }
  drag.x=e.clientX;drag.y=e.clientY;request();
};
overlay.onlostpointercapture=()=>{drag=null;};overlay.oncontextmenu=e=>e.preventDefault();
function zoom(scale){
  if(viewMode==="driver")driverFov=clamp(driverFov*scale,32,95);
  else if(viewMode==="follow")followDistance=clamp(followDistance*scale,6,70);
  else radius=clamp(radius*scale,2,350);
  request();
}
overlay.addEventListener("wheel",e=>{e.preventDefault();zoom(Math.exp(clamp(e.deltaY,-300,300)*.0016));},{passive:false});
$("closer").onclick=()=>zoom(.78);
$("farther").onclick=()=>zoom(1/.78);
$("viewpoint").onchange=e=>{
  if(e.target.value!=="oblique")return setView(e.target.value);
  setView("orbit");yaw=.45;elevation=.46;radius=Math.min(21,baseRadius);
  center=[...dataFrames[visibleIndex()].ego];viewLabels();request();
};
$("home").onclick=()=>setView("orbit");$("play").onclick=()=>play(!playing);
$("segment").onchange=e=>{
  now=args.times[segments[Number(e.target.value)].start];play(false);
};
$("timeline").oninput=e=>{playing=false;playLabel();now=Number(e.target.value);request();};
$("timeline").onchange=()=>{commit();request();};
$("ids").onclick=()=>{showIds=!showIds;$("ids").setAttribute("aria-pressed",showIds);request();};
$("layers").onclick=()=>{$("legend").hidden=!$("legend").hidden;$("layers").setAttribute("aria-expanded",!$("legend").hidden);};
document.addEventListener("visibilitychange",()=>{if(document.hidden && playing)play(false);});
let lastError;
function showError(e){lastError=e;$("error").hidden=false;$("error").textContent=observationLabel(e.message||String(e));}
window.addEventListener("replay-appearance", ({detail})=>{
  if (detail.languageChanged){
    playLabel();viewLabels();
    if (!$("error").hidden && lastError) showError(lastError);
    if (args){
      if (!args.fusion) {buildFrameRail();updateActiveCard(visibleIndex());}
      renderLegend(args);
    }
  }
  if(args?.fusion) FusionDesk.refreshAppearance();
  drawRecallChart();
  request();
});
viewLabels();playLabel();
try{initializeGL();}catch(e){showError(e);}
window.addEventListener("message",e=>{
  if(e.source===parent && e.data?.type==="streamlit:render"){
    try{if(e.data.args.stream)SceneStream.receive(e.data.args);else update(e.data.args);}catch(err){showError(err);console.error(err);}
  }
});
new ResizeObserver(resize).observe($("viewer"));
send("componentReady",{apiVersion:1});resize();
