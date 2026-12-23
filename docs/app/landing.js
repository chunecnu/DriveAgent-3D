const root=document.getElementById('da-study-23'),$=s=>root.querySelector(s),all=s=>[...root.querySelectorAll(s)];
const icons={arrow:'M4 12h16m-6-6 6 6-6 6',up:'M12 20V4m-6 6 6-6 6 6',back:'M20 12H4m6-6-6 6 6 6',diag:'M5 19 19 5m-11 0h11v11',doc:'M5 2h9l5 5v15H5ZM14 2v6h5M8 12h8m-8 4h6',moon:'M20 14A8.8 8.8 0 0 1 10 4 9 9 0 1 0 20 14Z',sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M7 12a5 5 0 1 0 10 0a5 5 0 1 0-10 0',agent:'M3 4h18v13H9l-5 4V17H3ZM7 9l2 2-2 2m5 0h5',focus:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6m5-3a4 4 0 1 0 8 0 4 4 0 0 0-8 0',reset:'M4 11a8 8 0 1 1 2 7M4 4v7h7',prev:'M16 5l-7 7 7 7',next:'M8 5l7 7-7 7',play:'M7 4v16l13-8Z',pause:'M7 5h3v14H7Zm7 0h3v14h-3Z',check:'M4 12l5 5L20 6',layers:'m3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5'};
const icon=k=>'<svg viewBox="0 0 24 24" aria-hidden="true" class="dico"><path d="'+icons[k]+'"'+(['pause','play'].includes(k)?' style="fill:currentColor;stroke:none"':'')+'/></svg>';
all('i[data-ico]').forEach(a=>a.outerHTML=icon(a.dataset.ico));

export {icon};
export async function landing(){
const response=await fetch('./app/cover.dap');
if(!response.ok)throw Error('Cover data unavailable');
const buf=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
const size=new DataView(buf).getUint32(0,true);
const samples=[JSON.parse(new TextDecoder().decode(new Uint8Array(buf,4,size)))];
const binary=new Uint8Array(buf,4+size);
const bytes=t=>Uint8Array.from(atob(t),a=>a.charCodeAt(0));
const catalog=[{k:'行人'},{k:'骑行者'},{k:'行人'}];
let offset=0;
samples.forEach((s,j)=>{
 s.frames.forEach(f=>{
  const n=f.num;f.cloud=new Float32Array(n*4);f.o=new Int16Array(bytes(f.target).buffer);delete f.target;
  let code=0;
  for(let a=0;a<n;a++){
   code+=binary[offset+a]+(binary[offset+n+a]<<8)+(binary[offset+2*n+a]<<16)+(binary[offset+3*n+a]<<24);
   const k=a*4;f.cloud[k]=(code>>10&1023)*.075-20;f.cloud[k+1]=(code&1023)*.075-38.4;f.cloud[k+2]=(code>>20&127)*.1-3;f.cloud[k+3]=code>>27
  }
  offset+=n*4;
  f.metrics=f.preds.map(p=>{
   let hit=0,wrong={};
   for(const t of p){const label=s.names[parseInt(t,19)];if(label===s.category)hit++;else wrong[label]=(wrong[label]||0)+1}
   return {hit,wrong,rec:100*hit/f.gt}
  })
 })
});
const cover={yaw:.665,pitch:.34,focus:false,proj:0};
const look={height:100,density:1,rad:8};
const symbols=['#637980','#567e89','#a7b0b5','#adc9d0','#5fa993','#f0c078','#97e4d5','#dfa387'];
const draw=(cnv,j,fi,mi,opt,kind)=>{
 const demo=samples[j],f=demo.frames[fi],rec=f.metrics[mi],hero=kind==='lead',rep=kind==='strip',W=Math.round(cnv.clientWidth),H=Math.round(cnv.clientHeight);
 if(!W||!H)return;
 const ratio=Math.min(2,Math.max(window.devicePixelRatio||1,1.5));
 const cw=Math.round(W*ratio),ch=Math.round(H*ratio);
 if(cnv.width!==cw||cnv.height!==ch){cnv.width=cw;cnv.height=ch}
 const ctx=cnv.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);
 const small=hero&&W<500,face=opt.proj===1,zoom=opt.focus,tilt=face?Math.PI*.5:opt.pitch,
 a=opt.yaw,co=Math.cos(a),si=Math.sin(a),til=Math.sin(tilt),alt=Math.cos(tilt),extent=Math.hypot(f.x,f.y),base=hero?Math.min(W/(small?27:46),H/(small?31:17)):Math.min((H-(rep?14:67))/(Math.max(extent+9,j===1?16:29)*Math.max(til,.46)+3),W/Math.max(20,extent*.97+10)),
 scale=zoom?(j===1?Math.min(W/5.1,H/3.7):Math.min(W/7.2,H/4.4)):base,
 mx=hero?f.x:(zoom?f.x:f.x*.54),my=hero?f.y:(zoom?f.y:f.y*.54),mz=zoom?1:.35,
 cx=hero?W*(small?.47:.7):W*.5,cy=hero?H*(small?.77:.49):H*(zoom?.55:.544);
 const A=si*scale,B=-co*scale,D=-co*til*scale,E=-si*til*scale,F=-alt*scale;
 const Ox=cx-A*mx-B*my,Oy=cy-D*mx-E*my-F*mz;
 const x=(u,v)=>Ox+A*u+B*v,y=(u,v,z)=>Oy+D*u+E*v+F*z;
 ctx.fillStyle=hero?'#0d2027':'#102329';ctx.fillRect(0,0,W,H);
 ctx.strokeStyle=hero?'#1c353e':'#213b40';ctx.lineWidth=.7;ctx.beginPath();
 const step=zoom?1:(scale>28?2:5);
 for(let k=-50;k<=72;k+=step){
 ctx.moveTo(x(k,-60),y(k,-60,0));ctx.lineTo(x(k,60),y(k,60,0));ctx.moveTo(x(-45,k),y(-45,k,0));ctx.lineTo(x(85,k),y(85,k,0))
 }
 ctx.stroke();
 const d=f.cloud;let last=-1;
 const r=look.density*(rep?.92:hero?Math.min(2.4,Math.max(1.15,scale*.07)):zoom?1.7:Math.min(1.85,Math.max(1.15,scale*.1)));
 for(let u=0;u<d.length;u+=4){
   const xx=Ox+A*d[u]+B*d[u+1],yy=Oy+D*d[u]+E*d[u+1]+F*d[u+2];
   if(xx<0||xx>W||yy<0||yy>H)continue;
   let z=d[u+3];
   if(z!==last){ctx.fillStyle=hero?symbols[z]:(z<2?'#486069':z>=4?'#879da3':'#6e858c');last=z}
   ctx.fillRect(xx,yy,r,r)
 }
 if(!zoom){
   const ux=x(0,0),uy=y(0,0,0);
   ctx.beginPath();ctx.moveTo(x(2,0),y(2,0,.15));ctx.lineTo(x(-1,.88),y(-1,.88,.15));ctx.lineTo(ux,uy);ctx.lineTo(x(-1,-.88),y(-1,-.88,.15));ctx.closePath();ctx.fillStyle='#edf8fb';ctx.fill();
   if(!rep&&!hero&&ux>25&&ux<W-25&&uy<H-55&&uy>40){ctx.font='11px sans-serif';ctx.textAlign='center';ctx.fillStyle='#d5e3e7';ctx.fillText('自车',ux,uy+22)}
 }
 let avgX=0,avgY=0;
 const tt=f.o,p=f.preds[mi],gtCode=demo.names.indexOf(demo.category),hot=rec.rec<50?'#ff906b':'#62e5ba';
 const targetSize=zoom?Math.max(3,Math.min(6,scale*.047)):(j===1?2.2:rep?2.8:4);
 for(let n=0;n<p.length;n++){
  let tx=x(tt[n*3]/100,tt[n*3+1]/100),ty=y(tt[n*3]/100,tt[n*3+1]/100,tt[n*3+2]/100);
  avgX+=tx;avgY+=ty;ctx.fillStyle=parseInt(p[n],19)===gtCode?'#62e5ba':'#ff825e';
  ctx.fillRect(tx-targetSize*.5,ty-targetSize*.5,targetSize,targetSize)
 }
 avgX/=p.length;avgY/=p.length;
 if(!zoom){
  const rr=rep?11:hero?18:Math.min(27,Math.max(14,scale*(j===1?1.26:1)));
  ctx.lineWidth=1.35;ctx.beginPath();ctx.strokeStyle=hot;ctx.arc(avgX,avgY,rr,0,Math.PI*2);ctx.stroke();
  ctx.strokeStyle=hot+'65';ctx.beginPath();ctx.arc(avgX,avgY,rr+4,0,Math.PI*2);ctx.stroke();
  if(!rep){
   const caption=catalog[j].k+'  '+f.distance.toFixed(2)+' m',side=avgX+154<W?1:-1;
   ctx.font=(hero?13:12)+'px "Noto Sans CJK SC", sans-serif';const width=ctx.measureText(caption).width+20;
   const px=Math.min(W-width-6,Math.max(5,avgX+(rr+22)*side-(side<0?width:0))),py=Math.max(49,Math.min(H-70,avgY-37));
   ctx.strokeStyle=hot;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(avgX+side*rr*.707,avgY-rr*.707);ctx.lineTo(px+(side<0?width:0),py+14);ctx.stroke();
   ctx.beginPath();ctx.roundRect(px,py,width,29,4);ctx.fillStyle='#0a1b21f5';ctx.fill();ctx.textAlign='left';ctx.fillStyle='#fff3eb';ctx.fillText(caption,px+10,py+19)
  }
 }
 if(!hero&&!rep){
  const len=zoom?1:scale<=18?5:2;ctx.fillStyle='#cededf';ctx.font='11px sans-serif';ctx.textAlign='left';ctx.fillText(len+' m',14,H-54);ctx.fillRect(14,H-48,len*scale,1.4)
 }
};

const hero=$('#dvhero');
let start=null;
const render=()=>{if(hero.clientWidth)draw(hero,0,samples[0].frames.findIndex(f=>f.n===20),0,cover,'lead')};
hero.onpointerdown=e=>{hero.setPointerCapture(e.pointerId); start=[e.clientX,e.clientY,cover.yaw,cover.pitch]};
hero.onpointermove=e=>{if(!start)return;cover.yaw=start[2]+(e.clientX-start[0])*.006;cover.pitch=Math.max(.13,Math.min(1.55,start[3]+(e.clientY-start[1])*.005));render()};
hero.onlostpointercapture=()=>{start=null};
new ResizeObserver(render).observe(hero);render();hero.dataset.loaded='true';
}
