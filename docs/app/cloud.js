function disagree(cloud,i,value){for(let j=5;j<cloud.length;j++)if(cloud[j][i]!==value)return true;return false}
import {aligned} from './analysis.js?v=122306';
import {get,fmt} from './archive.js?v=122306';
const host='https://driveagent-lidar.driveagent-3d.workers.dev/';
const lru=new Map();
function fetchPack(url,binary){
 if(!lru.has(url)){
  lru.set(url,get(url,binary).catch(e=>{lru.delete(url);throw e}));
  while(lru.size>9)lru.delete(lru.keys().next().value);
 }
 return lru.get(url);
}
export const boxes=(a,f)=>fetchPack('./archive/boxes/'+(f>>5)+'.dap',false).then(b=>b[f%32]);
export function unpack(buf,index,models){
 let off=0;
 const view=new DataView(buf);
 for(let j=0;j<=index;j++){
  const n=view.getUint32(off,true);off+=4;
  if(j!==index){off+=n*(9+models);continue}
  const result=[];
  for(let d=0;d<3;d++){
   const axis=new Int16Array(buf.slice(off,off+n*2));off+=n*2;
   for(let k=1;k<n;k++)axis[k]+=axis[k-1];
   result.push(axis);
  }
  result.push(new Uint16Array(buf.slice(off,off+n*2)));off+=n*2;
  for(let k=0;k<=models;k++){result.push(new Int8Array(buf,off,n));off+=n}
  return result;
 }
}
// A byte per instance point restores the local pre-quantization bin decisions.
export async function attachSlices(a,f,pts){
 const block=f>>6;
 const raw=new Uint8Array(await fetchPack('./archive/'+a.ds+'/slices/'+block+'.dap',true));
 let off=0;
 const masks=new Map();
 for(let t=block*64;t<Math.min(a.frames.length,(block+1)*64);t++){
  for(const row of a.byFrame[t]){
   if(t===f)masks.set(row[3],raw.subarray(off,off+row[6]));
   off+=row[6];
  }
 }
 if(off!==raw.length)throw Error('空间分组索引长度不匹配');
 pts.slices=masks;
}
export async function points(a,f,full){
 const path=a.ds+'/'+(f>>3)+'.dap',buf=await fetchPack((full?host:'./lite/')+path,true);
 const pts=unpack(buf,f%8,a.m.models.length);
 if(full&&pts[0].length!==a.frames[f][3])throw Error('点数校验失败');
 return pts;
}
export const colors=['#53cbbb','#ffb37d','#66bfea','#f5958e','#e1c258','#c9abea','#e589b3','#a5d5ed','#c1a2e7','#7d9af1','#659795','#778a9a','#9baca6','#bda78b','#7798ae','#92bc84','#9abf82','#c4ab74','#ffdb93','#9fc68c','#cb9ad8','#df9f81'];
export const cls=['car','truck','bus','pedestrian','bicycle','motorcycle','construction_vehicle','traffic_cone','barrier','trailer'];
export function camera(){return {yaw:.23,tilt:.64,zoom:1,px:0,py:0,focus:false,top:false}}
export function controls(canvas,cam,paint){
 let down;
 canvas.oncontextmenu=e=>e.preventDefault();
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);
 if(cam.select){cam.box=[e.offsetX,e.offsetY,e.offsetX,e.offsetY];down={box:true};paint();return}
 down={x:e.clientX,y:e.clientY,p:e.button===2||e.shiftKey,...cam}};
 canvas.onpointermove=e=>{
  if(!down||down.box&&!cam.box)return;
  if(down.box&&cam.box){cam.box[2]=e.offsetX;cam.box[3]=e.offsetY;paint();return}
  if(down.p){cam.px=down.px+e.clientX-down.x;cam.py=down.py+e.clientY-down.y}
  else{cam.yaw=down.yaw+(e.clientX-down.x)*.008;cam.tilt=Math.max(.08,Math.min(1.57,down.tilt+(e.clientY-down.y)*.006))}
  paint();
 };
 canvas.onlostpointercapture=()=>down=null;
 canvas.onwheel=e=>{e.preventDefault();cam.zoom=Math.max(.3,Math.min(40,cam.zoom*Math.exp(-.001*e.deltaY)));paint()};
 const ro=new ResizeObserver(paint);ro.observe(canvas);return ro;
}
export function draw(canvas,cam,{a,f,c,id,cloud,mode='diff',track=true,align=false,rawBoxes,layer='off',threshold=.3,classes=[],mi=a.mi,ref=-1,voxel=false,follow=null,mark=null,road=null}){
 const w=canvas.clientWidth||600,h=canvas.clientHeight||300,dpr=Math.min(devicePixelRatio||1,1.5);
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
 const ctx=canvas.getContext('2d',{alpha:false});
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#102329';ctx.fillRect(0,0,w,h);
 const row=a.at(f,c,id),x0=row?.[4]??0,y0=row?.[5]??0,level=a.ds==='nuscenes'?0:1.73;
 const focus=cam.focus&&row,angle=cam.top?Math.PI/2:cam.tilt,yaw=cam.yaw;
 const scale=cam.zoom*(focus?Math.min(w/9,h/6):Math.min(w/Math.max(50,Math.abs(y0)*2+18),h/(Math.max(42,Math.abs(x0)*1.4+19)*Math.sin(angle)+6)));
 const A=scale*Math.sin(yaw),B=-scale*Math.cos(yaw),C=B*Math.sin(angle),D=-A*Math.sin(angle),E=-scale*Math.cos(angle);
 const k=focus?1:.42,ox=w/2+cam.px-k*(x0*A+y0*B),oy=h*.535+cam.py-k*(x0*C+y0*D)-(focus?1:.4)*E;
 const xy=(x,y,z=0)=>[ox+A*x+B*y,oy+C*x+D*y+E*z];
 ctx.beginPath();ctx.strokeStyle='#21383f';ctx.lineWidth=.8;
 for(let n=-80;n<=80;n+=scale<6?10:5){ctx.moveTo(...xy(n,-80));ctx.lineTo(...xy(n,80));ctx.moveTo(...xy(-80,n));ctx.lineTo(...xy(80,n))}
 ctx.stroke();
 if(!cloud){ctx.fillStyle='#cee3e3';ctx.textAlign='center';ctx.font='14px sans-serif';ctx.fillText('正在加载点云…',w/2,h/2);return}
 const [x,y,z,ids,gt]=cloud,p=cloud[5+mi],r=Math.min(2.2,1.15+scale/30),ordinal=row?.[3];
 const hot=[];
 const rect=cam.box,stats={total:0,errors:0,pairs:{}};
 const [x1,y1,x2,y2]=rect||[0,0,0,0];
 let color='';
 for(let i=0;i<x.length;i++){
  const u=ox+(A*x[i]+B*y[i])/100,v=oy+(C*x[i]+D*y[i]+E*z[i])/100+level*E;
  if(u<0||v<0||u>w||v>h)continue;
  if(voxel&&!mark){
   if(mode==='all'){
    if(gt[i]!==p[i]){hot.push([u,v,gt[i]===-1?'#f4ca63':'#ff805e']);continue}
   }else if((mode==='gt'?gt[i]:p[i])<0)continue;
  }
  if(rect&&gt[i]>=0&&u>=Math.min(x1,x2)&&u<=Math.max(x1,x2)&&v>=Math.min(y1,y2)&&v<=Math.max(y1,y2)){
   stats.total++;
   if(p&&gt[i]!==p[i]){
    stats.errors++;
    const label=a.m.names[gt[i]]+' → '+a.m.names[p[i]];
    stats.pairs[label]=(stats.pairs[label]||0)+1;
   }
  }
  let col;
  if(follow||mark){
   const active=follow?ordinal>0&&ids[i]===ordinal:mark.source==='pred'?gt[i]>=0&&p[i]===mark.cls:gt[i]===mark.cls&&(mark.to==null||p[i]===mark.to);
   const inCell=()=>{
    const m=mark.pose;
    return mark.cell.every((k,j)=>{const l=j*4;return k===Math.floor(m[l]*(x[i]/100)+m[l+1]*(y[i]/100)+m[l+2]*(z[i]/100)+m[l+3])});
   };
   if(active&&(!mark?.cell||inCell())){hot.push([u,v,follow?.get(f)?.color||'#55eaca']);continue}
   col='#71848a';
  }else if(voxel&&mode==='all')col='#617379';
  else if(mode==='gt'||mode==='pred')col=colors[mode==='gt'?gt[i]:p[i]]||'#45565e';
  else if(mode==='changed'){
   if(gt[i]>=0&&(ref>=0?p[i]!==cloud[5+ref][i]:disagree(cloud,i,p[i]))){
    hot.push([u,v,p[i]===gt[i]?'#53dbbd':'#f49c60']);continue;
   }
  }else if(mode==='all'?gt[i]>=0&&gt[i]!==p[i]:(id<0?gt[i]===c:ids[i]===ordinal)){
   hot.push([u,v,gt[i]===p[i]?'#62e5ba':'#ff805e']);continue;
  }else if(mode==='diff'&&id<0&&p[i]===c&&gt[i]>=0){
   hot.push([u,v,'#f4ca63']);continue;
  }
  col=col||(gt[i]<0?'#40565b':'#718890');
  if(col!==color){color=col;ctx.fillStyle=col}ctx.fillRect(u,v,r,r);
 }
 const spot=mode==='diff'&&row?Math.max(2.8,Math.min(6,r*2.1)):2;
 for(const [u,v,col] of hot){ctx.fillStyle=col;ctx.fillRect(u-spot/2,v-spot/2,spot,spot)}
 ctx.fillStyle='#effbfc';ctx.beginPath();ctx.moveTo(...xy(1.8,0));ctx.lineTo(...xy(-1,.8));ctx.lineTo(...xy(-1,-.8));ctx.fill();
 if(road){
  ctx.save();
  const path=(from,to)=>{
   ctx.beginPath();for(const pt of road.way.slice(from,to))ctx.lineTo(...xy(...pt));ctx.stroke();
  };
  ctx.lineCap='round';ctx.lineJoin='round';ctx.strokeStyle='rgba(76,177,237,.21)';
  ctx.lineWidth=2*scale*road.width;path(0);
  ctx.strokeStyle='#80d5fa';ctx.lineWidth=2.1;
  const end=road.way.findIndex(pt=>pt[3]>road.elapsed);
  path(0,end<0?undefined:end);
  if(end>=0){ctx.setLineDash([6,5]);path(Math.max(0,end-1))}
  if(row&&road.foot){
   ctx.strokeStyle='#fcddb0';ctx.setLineDash([2,3]);ctx.beginPath();ctx.moveTo(...xy(row[4],row[5]));
   ctx.lineTo(...xy(...road.foot));ctx.stroke();ctx.fillStyle='#fcddb0';ctx.beginPath();
   ctx.arc(...xy(...road.foot),3,0,Math.PI*2);ctx.fill();
  }
  ctx.restore();
 }
 if(row&&track){
  ctx.beginPath();ctx.strokeStyle='#f6cf7b';ctx.lineWidth=1.4;
  let last=-2;
  for(const b of a.track(f,c,id)){
   if(Math.abs(b[0]-f)>25)continue;
   const pt=align?aligned(b,a.frames[b[0]][4],a.frames[f][4]):[b[4],b[5],.25];
   if(!pt)continue;
   ctx[last>=0&&a.continuous(last,b[0])?'lineTo':'moveTo'](...xy(...pt));last=b[0];
  }ctx.stroke();
 }
 if(row&&!focus){
  const [u,v]=xy(x0,y0,.85);ctx.strokeStyle='#ffcf92';ctx.lineWidth=1.25;
  ctx.beginPath();ctx.arc(u,v,17,0,2*Math.PI);ctx.stroke();
  ctx.font='12px sans-serif';ctx.textAlign='left';ctx.fillStyle='#fff';
  const label=a.m.names[c]+'  '+Math.hypot(x0,y0).toFixed(1)+' m';
  ctx.fillText(label,Math.max(10,Math.min(w-147,u+14)),Math.max(66,v-19));
 }
 if(rawBoxes&&layer!=='off'){
  for(let which=0;which<2;which++){
   if((layer==='truth'&&which)||(layer==='boxes'&&!which))continue;
   for(const b of rawBoxes[which]){
    if(b[1]<threshold||classes.length&&!classes.includes(b[0]))continue;
    const box=[];
    for(let i=0;i<8;i++){
     const xyz=[0,1,2].map(d=>b[3+d]+[0,1,2].reduce((s,j)=>s+b[9+3*d+j]*b[6+j]*(i&(1<<j)?.5:-.5),0));
     box.push(xy(...xyz));
    }
    ctx.beginPath();ctx.strokeStyle=which?colors[Math.max(0,cls.indexOf(b[0]))]:'#e6eeee';ctx.lineWidth=1.25;ctx.setLineDash(which?[]:[3,3]);
    for(let j=0;j<8;j++)for(let k=1;k<=4;k*=2)if(!(j&k)){ctx.moveTo(...box[j]);ctx.lineTo(...box[j+k])}
    ctx.stroke();ctx.setLineDash([]);
   }
  }
 }
 ctx.fillStyle='#d6e5e7';ctx.font='11px sans-serif';ctx.textAlign='left';
 const m=scale>35?1:scale>8?5:10;ctx.fillText(m+' m',14,h-51);ctx.fillRect(14,h-45,scale*m,1);
 if(rect){
  ctx.strokeStyle='#c7f5eb';ctx.fillStyle='rgba(112,210,195,.12)';ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.fillRect(x1,y1,x2-x1,y2-y1);
  return stats;
 }
}
