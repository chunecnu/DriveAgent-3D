import {load} from './archive.js?v=122306';
import {scan,evidence,oneCase} from './scan-core.js?v=122451';
import {equivalents,acquisition,canonical} from './scan-compare.js?v=122306';
import {openPack} from './scan-pack.js?v=122306';

import {reverse} from './reverse.js?v=122407';
import {overlay,anchored} from './road-core.js?v=122407';
import {mining} from './mine-worker.js?v=122453';
let a,run,source,privatePack,miner;
const exportFields=['scene','category','uid','first','last','frames','duration_s','points','errors','worst','focusGT','focusHits','focusFN','focusRecall','wrong','rules','priority','static','sustained_s','distance','speed','closing','behavior','recovery','pair','kind','path','gate','ghost','response'];
function exportList(rows,format){
 const csv=format==='csv';
 const field=v=>{
  const s=(typeof v==='object'&&v!=null)?JSON.stringify(v):String(v??'');
  const v2=typeof v==='string'&&/^[=@+\-\t\r]/.test(s)?"'"+s:s;
  return '"'+v2.replaceAll('"','""')+'"';
 };
 const chunks=csv?['\ufeff'+['dataset','model',...exportFields].join(',')+'\r\n']:['{"summary":',JSON.stringify(run.summary),',"list":['];
 for(let i=0;i<rows.length;i+=500){
  const subset=rows.slice(i,i+500).map(e=>oneCase(a,e));
  if(csv)chunks.push(subset.map(r=>[a.ds,a.model,...exportFields.map(f=>r[f])].map(field).join(',')).join('\r\n')+'\r\n');
  else chunks.push((i?',':'')+subset.map(r=>JSON.stringify(r)).join(','));
 }
 if(!csv)chunks.push(']}');
 return new Blob(chunks,{type:csv?'text/csv;charset=utf-8':'application/json'});
}
function queue({list,rule,sort}){
 let rows=run.lists[list];if(!Array.isArray(rows))throw Error('请先选择分析清单');
 if(rule)rows=rows.filter(e=>e.bits&(1<<(rule-1)));
 if(sort){
  const by={errors:(x,y)=>y.err-x.err,frames:(x,y)=>y.b-y.a-(x.b-x.a),time:(x,y)=>x.a-y.a,
   duration:(x,y)=>y.duration-x.duration,near:(x,y)=>a.distance(x)-a.distance(y)};
  if(by[sort])rows=rows.slice().sort(by[sort]);
 }
 return rows;
}
async function dispatch(p,notify){
 if(p.kind==='run'){
  const {ds,mi,file,input}=p;
  if(!a||a.ds!==ds||a.mi!==mi||source!==p.source){
   a=null;run=null;privatePack=null;
   notify('正在读取评测索引与实例观测',8);
   if(file){
    privatePack=await openPack(file);
    a=await privatePack.archive(mi);
    if(a.ds!==ds)throw Error('文件数据集不匹配');
   }else a=await load(ds,mi,v=>notify(v,26));
   source=p.source;
  }
  run=null;
  run=scan(a,input,notify);miner=mining(a,run,privatePack);
  notify('核对采样间隔与分层统计',93);
  const s=run.summary;
  s.local=!!file;s.hasPoints=!file||privatePack.geometry;
  s.acquisition=Object.fromEntries(Object.keys(equivalents).map(c=>[c,acquisition(a,run.ids,c,input.filters)]));
  const selected=s.scope.categories.filter(name=>a.m.traffic.includes(a.m.names.indexOf(name)));
  const subject=selected.length===a.m.traffic.length?canonical(ds,'pedestrian'):selected[0];
  s.sampling=subject?(Object.values(s.acquisition).find(r=>r.category===subject)??acquisition(a,run.ids,subject,input.filters)):null;
  s.examples={};
  for(const [kind,rows] of Object.entries(run.lists)){
   s.examples[kind]=rows.slice(0,3).map(e=>oneCase(a,e));
  }
  return s;
 }
 if(!run)throw Error('请先运行筛查。');
 if(['mine','validate','candidate','mineFrame'].includes(p.kind))return miner(p,notify);
 if(p.kind==='anchor'){
  const e=anchored(a,run,p);
  run.lists.anchor=[e];
  return oneCase(a,e);
 }
 if(p.kind==='locate'){
  const rows=queue(p);
  const hit=rows.findIndex(e=>e.id>=0&&String(a.obj.uids[e.id]).toLowerCase().startsWith(p.uid.toLowerCase())&&(!p.scene||a.frames[e.f][0]===p.scene));
  if(hit<0)throw Error('所选清单没有该实例。');
  return hit;
 }
 if(p.kind==='reverse'){
  if(!run.summary.reverse){
   const {segments,out}=await reverse(a,run,privatePack,notify);
   run.lists.ghost=segments;
   run.summary.reverse=out;
   run.summary.counts.ghost=segments.length;
   run.summary.examples.ghost=segments.slice(0,3).map(e=>oneCase(a,e));
  }
  return {reverse:run.summary.reverse,examples:run.summary.examples.ghost};
 }
 if(p.kind==='timeline')return run.ids.map(f=>[f,...a.frames[f].slice(0,4)]);
 if(p.kind==='play'){
  const {f,c}=p;
  if(!run.chosen.has(f)||!a.m.names[c])throw Error('帧越界或类别不可用。');
  const current=a.one(f,c),frames=[];
  for(let i=f-2;i<=f+2;i++)if(run.chosen.has(i)&&a.frames[i][0]===current.scene){
   const r=a.one(i,c);frames.push([r.frame,r.gt,r.tp,r.recall]);
  }
  return {playback:true,current,case:{scene:current.scene,category:current.category,first:frames[0][0],last:frames.at(-1)[0],kind:'整帧分类统计'},frames};
 }
 const rows=queue(p);
 if(p.kind==='export')return exportList(rows,p.format);
 if(p.kind==='page')return {total:rows.length,items:rows.slice(p.offset,p.offset+p.count).map(e=>oneCase(a,e))};
 const e=rows[p.index];if(!e)throw Error('当前清单中没有这条记录');
 const first=Math.max(0,e.a-2),last=Math.min(a.frames.length-1,(e.reviewEnd??e.b)+2);
 const lower=run.ids.find(f=>f>=first&&a.frames[f][0]===a.frames[e.f][0]);
 const upper=run.ids.findLast(f=>f<=last&&a.frames[f][0]===a.frames[e.f][0]);
 const f=p.frame==null?e.f:lower+p.frame-a.frames[lower][1];
 if(f<lower||f>upper||!Number.isInteger(f))throw Error('指定帧不在当前案例与前后两帧内。');
 const data=evidence(a,e,f,lower,upper);
 if(e.gate){
  data.testFrames=[];
  for(let i=e.a;i<=e.b;i++){
   const r=a.at(i,e.c,e.id);
   if(!r)continue;
   const env=r[7][a.mi].reduce((n,k)=>n+(a.actors.has(k%a.k)?0:Math.floor(k/a.k)),0);
   data.testFrames.push([a.frames[i][1],r[6],a.hits(r),env,r[6]>=10&&2*env>r[6],r[6]>=run.summary.road.opts.cut&&2*env>r[6]]);
  }
 }
 // Keep the trajectory inside the selected scene and frame interval, even for a single-frame query.
 const track=a.track(f,e.c,e.id).filter(r=>Math.abs(r[0]-f)<=25&&
  a.frames[r[0]][0]===a.frames[f][0]&&run.ids.includes(r[0])).map(r=>[...r.slice(0,7),null,null,null,null,null,null,r[13]]);
 const road=e.path||e.ghost?overlay(a,e.ghost?{...e,a:f}:e,f,run.chosen,run.summary.road.opts):null;
 const poses=road?Object.fromEntries(track.map(r=>[r[0],a.frames[r[0]]])):null;
 return {...data,road,poses,ghost:e.ghost?{...e.ghost,pose:a.frames[f][4]}:null,first:a.frames[lower][1],last:a.frames[upper][1],track,f,c:e.c,id:e.id,
  rawCount:a.frames[f][3],mi:a.mi,meta:{names:a.m.names,models:a.m.models},ds:a.ds};
}
let last=Promise.resolve();
self.onmessage=({data:{id,p}})=>{
 last=last.then(async()=>{
  try{
   const data=await dispatch(p,(label,value)=>self.postMessage({id,label,value}));
   self.postMessage({id,data});
  }catch(e){self.postMessage({id,error:e.message||'分析未完成，请重试'});}
 });
};
