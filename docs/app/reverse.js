import {pathAt,project} from './road-core.js?v=122407';
import {unpack} from './cloud.js?v=122407';
import {cached} from './archive.js?v=122306';

// Disjoint environment -> actor evidence. Keep single-frame cells and unprojectable points.
export function worldCell(m,x,y,z){
 return [0,4].map(k=>Math.floor(m[k]*x+m[k+1]*y+m[k+2]*z+m[k+3]));
}
export async function reverse(a,run,pack,notify=()=>{}){
 const s=run.summary,opts=s.road.opts,F=a.frames,classes=new Set(s.scope.categories.map(n=>a.m.names.indexOf(n)));
 const out={points:0,inside:0,eligible:0,missingPose:0,groups:0,repeated:0,within:0};
 const segments=[],active=new Map();
 let prev=-2,route,previousScene;
 function observe(f,c,j,x,y,z){
  if(!run.chosen.has(f)||!classes.has(c))return;
  if(!a.actors.has(j)||a.actors.has(c))throw Error('反向索引类别不匹配');
  out.points++;
  const pose=F[f][4];
  if(!pose?.every(Number.isFinite)||pose.length!==12){out.missingPose++;return}
  if(prev!==f){
   if(previousScene!==F[f][0])active.clear();
   previousScene=F[f][0];prev=f;
   route=pathAt(a,f,opts.seconds,run.chosen);
  }
  const [u,v]=worldCell(pose,x,y,z);
  const key=[u,v,c,j].join('/'),ok=route&&route.distance>=1;
  const inside=ok&&project(x,y,route.way).d<=opts.width;
  if(ok)out.eligible++;
  if(inside)out.inside++;
  let e=active.get(key);
  if(!e||e.b!==f&&!a.continuous(e.b,f)){
   e={a:f,b:f,c,id:-1,f,err:0,gt:0,duration:0,ghost:{cell:[u,v],pred:j,to:a.m.names[j],peak:0,inside:0,eligible:0},lastN:0};
   active.set(key,e);segments.push(e);
  }
  if(e.b!==f){e.b=f;e.lastN=0;e.duration=F[f][2]-F[e.a][2]}
  e.err++;e.lastN++;if(ok)e.ghost.eligible++;
  if(inside)e.ghost.inside++;
  if(e.lastN>e.ghost.peak){e.ghost.peak=e.lastN;e.f=f}
 }
 if(!pack){
  const raw=await cached((typeof WorkerGlobalScope==='undefined'?'./':'../')+'archive/'+a.ds+'/reverse'+a.mi+'.dap',true);
  const view=new DataView(raw);
  for(let k=0;k<view.byteLength;k+=10)observe(view.getUint16(k,true),view.getInt8(k+2),view.getInt8(k+3),
    view.getInt16(k+4,true)/100,view.getInt16(k+6,true)/100,view.getInt16(k+8,true)/100);
 }else{
  if(!pack.geometry)throw Error('请先打开 3D 归档，计数包不含误报位置。');
  const actor=Array.from({length:a.k},(_,c)=>a.actors.has(c));
  for(const [i,f] of run.ids.entries()){
   if(i%30===0)notify('本机逐帧核对环境误报　'+(i+1)+' / '+run.ids.length,100*i/run.ids.length);
   const buf=unpack(await pack.part(String(f),true),0,a.m.models.length);
   const [x,y,z,,gt]=buf,p=buf[5+a.mi];
   if(x.length!==F[f][3])throw Error('点云长度不符');
   for(let k=0;k<x.length;k++)if(gt[k]>=0&&!actor[gt[k]]&&actor[p[k]])observe(f,gt[k],p[k],x[k]/100,y[k]/100,z[k]/100);
  }
 }
 if(out.points!==(s.impact['环境 → 参与者']||0))throw Error('反向点数与原始混淆矩阵不一致，停止使用该索引。');
 segments.sort((x,y)=>y.ghost.inside-x.ghost.inside||y.err-x.err||x.f-y.f);
 out.groups=segments.length;out.within=segments.filter(x=>x.ghost.inside).length;
 out.repeated=segments.filter(x=>x.b>x.a).length;
 return {segments,out};
}
