// Retrospective evidence, not a controller or a crash probability estimator.
import {aligned} from './analysis.js?v=122306';
import {pathAt,project} from './road-core.js?v=122407';

const round=x=>x==null?null:+x.toFixed(4);
const valid=p=>p?.length===12&&p.every(Number.isFinite);
const range=r=>Math.hypot(r[4],r[5]);
function pos(r,p){
 return [0,4].map(i=>p[i]*r[4]+p[i+1]*r[5]+p[i+2]*r[13]);
}
// Solve ||r + v t|| <= radius. No extrapolation beyond the requested horizon.
export function approach(x,y,vx,vy,radius,horizon){
 const vv=vx*vx+vy*vy,rv=x*vx+y*vy,d2=x*x+y*y;
 const at=vv>1e-8?Math.min(horizon,Math.max(0,-rv/vv)):0;
 const dca=Math.hypot(x+at*vx,y+at*vy);
 const det=rv*rv-vv*(d2-radius*radius);
 let ttc=null;
 if(d2<=radius*radius)ttc=0;
 else if(rv<0&&vv>1e-8&&det>=0){
  const t=(-rv-Math.sqrt(det))/vv;if(t>=0&&t<=horizon)ttc=t;
 }
 return {dca:round(dca),at:round(at),ttc:round(ttc),closing:d2?round(-rv/Math.sqrt(d2)):null};
}
export function exposure(a,e,chosen,opts){
 const F=a.frames,base=e.a,t=F[base][2],first=a.at(base,e.c,e.id),p=F[base][4];
 if(!first||!valid(p)||!Number.isFinite(first[13]))return null;
 const prior=chosen.has(base-1)&&a.continuous(base-1,base)&&a.at(base-1,e.c,e.id);
 let forecast=null;
 if(prior&&valid(F[base-1][4])&&Number.isFinite(prior[13])){
  const dt=t-F[base-1][2],r=pos(first,p),prev=pos(prior,F[base-1][4]);
  if(dt>0)forecast=approach(...r,(r[0]-prev[0])/dt,(r[1]-prev[1])/dt,opts.width,opts.seconds);
 }
 const route=pathAt(a,base,opts.seconds,chosen);
 const usable=route&&route.distance>=1;
 const steps=[];
 let nearest=null,nearestN,conflict=null,offset=null,pass=null,streak=0,stable=null,confirmed=null,dist=0,gap=null,lastVisible=base,last=base,stop='窗口结束';
 // Continue on the same identity, without filtering out recovered frames by speed/point count.
 for(let f=base;f<F.length;f++){
  if(!chosen.has(f)||f!==base&&!a.continuous(f-1,f)){stop='帧段或场景结束';break}
  const [scene,n,stamp,,pose]=F[f],elapsed=stamp-t;
  if(elapsed>opts.seconds)break;
  const r=a.at(f,e.c,e.id);
  if(!r||!valid(pose)||!Number.isFinite(r[13])){stop='观测或位姿缺失';break}
  const ok=2*a.hits(r)>r[6],d=range(r);
  if(f>e.b&&!ok&&!confirmed){stop='再次低召回';break}
  if(f>base&&!confirmed){
   const prev=F[f-1][4];dist+=Math.hypot(pose[3]-prev[3],pose[7]-prev[7]);
  }
  if(!confirmed){
   last=f;
   steps.push([n,round(elapsed),round(dist),r[6],a.hits(r)]);
   if(!ok){streak=0;stable=null;gap=dist}
   else{
    if(!streak)stable={n,at:elapsed,m:dist,range:d};
    if(++streak===3)confirmed={n,at:elapsed,m:dist};
   }
  }
  lastVisible=f;
  if(nearest==null||d<nearest){nearest=d;nearestN=n}
  if(usable&&f<=e.b){
   const xy=aligned(r,pose,p),q=project(xy[0],xy[1],route.way);
   if(offset==null||q.d<offset)offset=q.d;
   if(q.interior&&q.d<=opts.width){
    const dt=q.t-elapsed;
    if(pass==null||Math.abs(dt)<Math.abs(pass))pass=dt;
    if(Math.abs(dt)<=.5)conflict??=n;
   }
  }
 }
 const v={steps,anchor:F[base][1],range:round(range(first)),forecast,projection:!route?'窗口不足':!usable?'位移不足':offset<=opts.width?'带内':'带外',
  offset:round(offset),delta:round(pass),conflict,observedMin:round(nearest),observedFrame:nearestN,
  lostMeters:round(gap),last:F[last][1],observedSeconds:round(F[last][2]-t),observedMeters:round(dist),status:confirmed?'已确认':stop,
  start:confirmed?stable.n:null,delay:confirmed?round(stable.at):null,meters:confirmed?round(stable.m):null,
  effective:confirmed?round(stable.range):null,confirm:confirmed?.n??null,confirmSeconds:round(confirmed?.at)};
 return {v,last:lastVisible};
}
const byResponse=(a,b)=>b.response.meters-a.response.meters||b.response.delay-a.response.delay||a.a-b.a;
export function responseAudit(a,low,chosen,opts){
 const lists={response:[],pending:[],closePass:[],forecast:[],inBand:[]};
 const byClass=new Map();let valid=0,velocities=0,eligible=0;
 for(const e of low){
  const out=exposure(a,e,chosen,opts);if(!out)continue;
  const {v,last}=out;
  const k=a.m.names[e.c];
  if(!byClass.has(k))byClass.set(k,{category:k,n:0,confirmed:0,unconfirmed:0,inside:0,near:0,forecast:0});
  const row=byClass.get(k);row.n++;valid++;
  if(v.forecast)velocities++;
  if(v.offset!=null)eligible++;
  const rec={...e,response:v,reviewEnd:Math.max(e.b,last),path:{reason:'response',entry:v.anchor}};
  if(v.confirm!=null){lists.response.push(rec);row.confirmed++}else{lists.pending.push(rec);row.unconfirmed++}
  if(v.projection==='带内'){lists.inBand.push(rec);row.inside++}
  if(v.conflict!=null){lists.closePass.push(rec);row.near++}
  if(v.forecast?.ttc!=null){lists.forecast.push(rec);row.forecast++}
 }
 lists.response.sort(byResponse);
 lists.pending.sort((a,b)=>b.response.observedMeters-a.response.observedMeters);
 lists.forecast.sort((a,b)=>a.response.forecast.ttc-b.response.forecast.ttc||a.response.forecast.dca-b.response.forecast.dca);
 lists.closePass.sort((a,b)=>Math.abs(a.response.delta)-Math.abs(b.response.delta));
 lists.inBand.sort((a,b)=>a.response.offset-b.response.offset);
 const quant=(k,p)=>{
  const q=lists.response.map(e=>e.response[k]).sort((x,y)=>x-y);
  return q.length?q[Math.ceil(q.length*p)-1]:null;
 };
 return {lists,summary:{total:low.length,valid,velocities,eligible,counts:Object.fromEntries(Object.entries(lists).map(([k,v])=>[k,v.length])),
   median:quant('meters',.5),p90:quant('meters',.9),medianDelay:quant('delay',.5),rows:[...byClass.values()].sort((x,y)=>y.n-x.n),opts}};
}
