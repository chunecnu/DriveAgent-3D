"use strict";
// Small previews and UI telemetry never participate in point masking or GPU buffer eviction.
const ReviewDesk = (() => {
  const el = key => document.getElementById(key);
  let last, grid = true;
  const number = i => {
    const frame = dataFrames[i], n = frame.local ?? args.numbers[i];
    if (args.dataset === "semantickitti") return String(n).padStart(6,"0");
    return scanLabel(i);
  };
  const previews = new IntersectionObserver(entries => {
    for(const {target,isIntersecting} of entries) {
      if(!target.isConnected || !isIntersecting)continue;
      previews.unobserve(target);
      preview(target,dataFrames[Number(target.dataset.frameIndex)]);
    }
  },{root:el("frame-cards"),rootMargin:"0px 120px"});
  async function preview(card,frame){
    const url=frame.semanticScan?.preview;
    if(url) {
      const img=new Image();
      img.alt="";img.decoding="async";
      if(url.startsWith("data:image/jpeg;base64,"))img.src=url;
      else {
        try {
          const response=await fetch(url,{credentials:"same-origin",cache:"no-store"});
          if(!response.ok || !card.isConnected)return;
          const path=URL.createObjectURL(new Blob([await response.arrayBuffer()],{type:"image/jpeg"}));
          img.onload=img.onerror=()=>URL.revokeObjectURL(path);
          img.src=path;
        } catch {return;}
      }
      card.prepend(img);return;
    }
    // Already-inline clouds (detection, occupancy, tracking). Read at most 12k samples.
    const canvas=document.createElement("canvas");
    canvas.width=168;canvas.height=88;
    const ctx=canvas.getContext("2d");
    ctx.fillStyle="#12191f";ctx.fillRect(0,0,168,88);
    const bitmap=ctx.getImageData(0,0,168,88);
    function place(x,y,z){
      x-=frame.ego[0];y-=frame.ego[1];z-=frame.ego[2];
      return [Math.round(84-2.55*y+.7*x),Math.round(47-1.23*x-.35*y-2.5*z)];
    }
    for(const c of frame.clouds){
      const xyz=new Int16Array(bytesFromBase64(c.xyz).buffer),rgb=bytesFromBase64(c.rgb);
      const step=3*Math.max(1,Math.ceil(rgb.length/36000));
      for(let n=0;n<rgb.length;n+=step){
        const [x,y]=place(xyz[n]*c.step+c.origin[0],xyz[n+1]*c.step+c.origin[1],xyz[n+2]*c.step+c.origin[2]);
        if(x<0 || x>=168 || y<0 || y>=88)continue;
        const p=(y*168+x)*4;
        bitmap.data[p]=rgb[n];bitmap.data[p+1]=rgb[n+1];bitmap.data[p+2]=rgb[n+2];
      }
    }
    ctx.putImageData(bitmap,0,0);
    for(const box of frame.boxes){
      if(!box.corners)continue;
      ctx.strokeStyle=box.color||(box.source==="annotation"?"#57cab8":"#ffa461");
      ctx.beginPath();
      for(const [a,b] of edges){ctx.moveTo(...place(...box.corners[a]));ctx.lineTo(...place(...box.corners[b]));}
      ctx.stroke();
    }
    const img=new Image();img.alt="";img.src=canvas.toDataURL("image/jpeg",.83);
    card.prepend(img);
  }
  function strip(kind){
    previews.disconnect();
    el("strip").hidden=el("inspection").hidden;
    el("inspection").classList.toggle("measured",!!kind);
    const ranked=dataFrames.some(f=>f.targets?.length);
    el("inspection").classList.toggle("ranked",ranked);
    // Keep the original visibility controls available, even on a single scan.
    const controls=el("layer-controls");
    if (ranked) {
      el("viewer").append(controls);
      const target=controls.querySelector('[data-layer="target"]');
      const dot=color=>{const i=document.createElement("i");i.style.background=color;return i;};
      target?.replaceChildren(dot("#ff863b"),tr("已选车辆","Selected"),dot("#63e1e5"),tr("其他目标","Others"));
    } else {
      el("inspection").querySelector(".inspection-head").append(controls);
    }
    const rail=el("frame-cards");
    if(el("inspection").hidden)return;
    for(const [i,card] of Array.from(rail.children).entries()){
      card.dataset.frameIndex=i;previews.observe(card);
    }
  }
  function update(i){
    const extent=args.times.at(-1);
    el("timeline").style.setProperty("--progress",(extent>0?100*now/extent:0)+"%");
    const f=dataFrames[i], packet=f.semanticScan;
    const status = packet ? returnBuffers.get(packet.url) : null;
    const pending = packet && !status?.buffer;
    const label = number(i);
    const isolated=disabledLayers.has("context");
    const key = [i,label,isolated,!!pending,el("returns-note").textContent].join("|");
    if(last===key)return;
    last=key;
    const count = packet ? packet.count : clouds[i].reduce((n,c)=>n+c.n,0);
    const voxels = f.clouds.some(c=>c.voxelEdge);
    const units=voxels ? tr(" 体素"," voxels") : tr(" 点"," pts");
    const points=count ? scanCountFormat.format(count)+(packet && packet.rawCount!==count?" / "+scanCountFormat.format(packet.rawCount):"")+units : "";
    el("scene-count").textContent=pending?el("returns-note").textContent:points;
    el("scene-count").title=el("returns-note").textContent;
    el("overlay").title=el("hint").textContent;
    parent.postMessage({type:"driveagent:review",isolated,scene:f.scene,sceneCount:args.stream?segments.length:null,label:args.dataset==="semantickitti"?tr("扫描 ","Scan ")+label:label,
      position:(i+1)+" / "+dataFrames.length,points,boxes:f.boxes.length,
      summary:el("frame-cards").children[i]?.querySelector("span")?.textContent || ""},"*");
  }
  el("strip").onclick=()=>el("rail-title").click();
  el("grid").onclick=()=>{
    grid=!grid;el("grid").setAttribute("aria-pressed",String(grid));request();
  };
  function expanded(value){
    el("expand").setAttribute("aria-pressed",String(value));
    const label=value?tr("退出全屏","Exit full screen"):tr("全屏","Full screen");
    el("expand").title=label;el("expand").setAttribute("aria-label",label);
  }
  const hostSurface=()=>window.frameElement?.closest(".st-key-drive_replay_surface");
  document.addEventListener("fullscreenchange",()=>expanded(!!document.fullscreenElement));
  el("expand").onclick=async()=>{
    const host=hostSurface();
    if(host?.hasAttribute("data-maximized")){host.removeAttribute("data-maximized");expanded(false);return;}
    if(document.fullscreenElement)return document.exitFullscreen();
    try {await document.documentElement.requestFullscreen();}
    catch {if(host){host.setAttribute("data-maximized","");expanded(true);}}
  };
  document.addEventListener("keydown",e=>{
    if(e.key==="Escape" && hostSurface()?.hasAttribute("data-maximized"))el("expand").click();
  });
  function fitTargets() {
    const index=dataFrames.findIndex(f=>f.targets?.length);
    if(index<0)return;
    const frame=dataFrames[index], selected=frame.targets.find(row=>row.selected);
    if(!selected)return;
    const f=frame.forward;
    setView("orbit");
    yaw=Math.atan2(f[1],f[0])+.36;
    elevation=.47;
    center=mix(frame.ego,selected.center,.46);
    radius=Math.max(12,Math.min(62,Math.max(...frame.targets.map(row=>
      Math.hypot(row.center[0]-center[0],row.center[1]-center[1])))+4));
    viewLabels();
  }
  window.addEventListener("message",e=>{
    if(e.source!==parent||e.data?.type!=="driveagent:vehicle")return;
    const index=dataFrames.findIndex(f=>f.targets?.length);
    if(index<0)return;
    const target=dataFrames[index].targets.find(t=>t.selected);
    if(!target)return;
    seekFrame(index);
    if(e.data.action==="locate"){
      fitTargets();center=[...target.center];radius=6;
    }else if(e.data.action==="isolate"){
      if(e.data.on)disabledLayers.add("context");else disabledLayers.delete("context");
      el("layer-controls").querySelector('[data-layer="context"]')?.setAttribute("aria-pressed",String(!e.data.on));
    }
    request();
  });
  function markers(index) {
    const targets=dataFrames[index].targets;
    if(!targets||disabledLayers.has("target"))return;
    hud.save();hud.globalAlpha=1;
    for(const row of targets){
      const corners=Array.from({length:8},(_,k)=>project(row.low.map((v,i)=>(k>>i)&1?row.high[i]:v)));
      if(corners.some(p=>!p))continue;
      const xs=corners.map(p=>p[0]),ys=corners.map(p=>p[1]);
      const x1=Math.min(...xs)-3,x2=Math.max(...xs)+3,y1=Math.min(...ys)-3,y2=Math.max(...ys)+3;
      const cx=(x1+x2)/2;
      if(cx<0||cx>width||y2<0||y1>height)continue;
      const color=row.selected?"#ff9349":"#7ee6e8";
      hud.strokeStyle=color;hud.lineWidth=1.3;
      if(row.selected){
        for(const [x,u] of [[x1,1],[x2,-1]])for(const [y,v] of [[y1,1],[y2,-1]]){
          hud.beginPath();hud.moveTo(x+7*u,y);hud.lineTo(x,y);hud.lineTo(x,y+7*v);hud.stroke();
        }
      }
      const text="#"+row.id+(row.selected?"   "+row.near.toFixed(2)+" m":"");
      hud.font=row.selected?"bold 12px system-ui":"11px system-ui";
      const w=hud.measureText(text).width+15,h=row.selected?24:20;
      const x=clamp(cx-w/2,2,width-w-2),y=Math.max(3,y1-h-23);
      hud.beginPath();hud.moveTo(cx,y1);hud.lineTo(cx,y+h);hud.stroke();
      hud.beginPath();hud.roundRect(x,y,w,h,5);hud.fillStyle=row.selected?color:"#132c36ed";hud.fill();
      hud.fillStyle=row.selected?"#182127":color;hud.fillText(text,x+7,y+Math.round(h*.68));
    }
    hud.restore();
  }
  function vehicle(car) {
    // Pose-aligned reference glyph, independent of scene annotations.
    hud.save();hud.globalAlpha=1;
    const offset=args.dataset==="semantickitti"?0:1.75;
    carMesh(hud,(x,y,z)=>project(car.at(x,y,z+offset)),dot(eye,car.left));
    hud.restore();
  }
  return {number,strip,update,vehicle,fitTargets,markers,get grid(){return grid;},reset(){
    last=null;el("strip").hidden=args.fusion||dataFrames.length<2;
    el("layers").title=tr("图例","Legend");el("grid").hidden=args.paired;el("scene-count").hidden=args.fusion;
  }};
})();
const carMesh = (() => {
function path(ctx,pts,stroke,fill,width=1){
  ctx.beginPath();pts.forEach(([x,y],i)=>i===0?ctx.moveTo(x,y):ctx.lineTo(x,y));
  if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}
}
function carMesh(ctx,project,w){
  const q=(x,y,z)=>project(x,y,z);
  function shape(front,back,y,z,cut){
    return [[front,y-cut],[front-cut,y],[back+cut,y],[back,y-cut],[back,-y+cut],[back+cut,-y],[front-cut,-y],[front,-y+cut]].map(([u,v])=>q(u,v,z))
  }
  const center=q(0,0,-1.45);
  const size=Math.hypot(...q(0,1,-1.45).slice(0,2).map((a,i)=>a-center[i]));
  if(size>220)return;
  const shade=shape(2.36,-2.15,1.05,-1.75,.32);
  path(ctx,shade,null,'#0c1217c9');
  const a=shape(2.18,-2.11,.87,-1.51,.25),b=shape(2.26,-2.1,.91,-1.1,.23),c=shape(2.16,-2.07,.88,-.93,.22);
  const glass=shape(1.36,-1.74,.81,-.87,.155),roof=shape(.59,-1.12,.695,-.31,.154);
  const wheel=(x,y)=>{
    const disc=(r,fill,edge)=>{
      const points=[];
      for(let j=0;j<16;j++){
        const phi=j*Math.PI/8;
        points.push(q(x+r*Math.cos(phi),y,-1.425+r*Math.sin(phi)))
      }
      path(ctx,points,edge,fill,.46)
    };
    disc(.332,'#192129','#51606b');disc(.207,'#718592','#b8c5ca');disc(.11,'#2a3841',null)
  };
  const layers=(lo,hi,colors,edges)=>{
    for(let i=0;i<8;i++){
      const j=(i+1)%8;
      path(ctx,[lo[i],lo[j],hi[j],hi[i]],edges,colors[i],.42)
    }
  };
  const light=['#929fa8','#a4b3bd','#939fa9','#87959f','#7a8a96','#a6b5bf','#9eafbc','#aebdc8'];
  layers(a,b,['#707e8c','#748491','#5e6d7c','#596979','#5e6d7c','#7c8f9e','#899ca8','#869ba8'],null);
  layers(b,c,light,'#bfccd5');
  for(const k of [-1,1]){
    if(w*k<0)continue;
    wheel(1.36,.908*k);wheel(-1.32,.908*k);
  }
  path(ctx,c,'#ced8dc','#b7c6d0',.6);
  path(ctx,[q(1.42,.75,-.9),q(1.42,-.75,-.9),q(2.04,-.69,-.93),q(2.04,.69,-.93)],null,'#d7e1e7');
  layers(glass,roof,['#3e515c','#263945','#384b56','#30434f','#30434f','#385060','#5f7281','#587283'],'#a8b6c2');
  path(ctx,roof,'#e5ebef','#d8e3e9',.62);
  path(ctx,shape(.46,-1.02,.61,-.305,.12),null,'#eaf0f3');
  for(const k of [-1,1]){
    path(ctx,[q(-.35,.81*k,-.86),q(-.35,.695*k,-.31)],'#a8b7c2',null,Math.max(.6,size*.043));
    path(ctx,[q(-1.03,.76*k,-.345),q(.48,.76*k,-.345)],'#8b9da7',null,Math.max(.44,size*.034));
    path(ctx,[q(-2.107,.41*k,-1.024),q(-2.107,.70*k,-1.024),q(-1.94,.873*k,-1.024)],'#e06147',null,Math.max(1.1,size*.09))
  }
  path(ctx,[q(-2.125,-.68,-1.41),q(-2.125,.68,-1.41)],'#2d414d',null,Math.max(.7,size*.07));
  path(ctx,[q(-2.12,-.22,-1.19),q(-2.12,.22,-1.19)],'#d3dfe1',null,Math.max(.9,size*.085));
}
return carMesh;})();
