import {replay} from './trace-core.js';
import {cached} from './archive.js?v=122306';
import {review,identify,details,decodeObject} from './joint-core.js?v=122454';

const root='../archive/joint/';
let db,run,revision=0;
const selected=i=>identify(db,run.summary,run.cases[i]);
const page=i=>({index:i,rows:run.cases.slice(Math.floor(i/8)*8,Math.floor(i/8)*8+8).map(e=>identify(db,run.summary,e))});
async function route(p){
 if(p.kind==='init'){
  const data=await cached(root+'review.dap');
  if(data.version!==1||!data.frames?.length)throw Error('联合归档版本无法读取。');
  db=data;
  return {scenes:[...new Set(db.frames.map(r=>r[0]))],classes:db.names.slice(0,10),reports:db.reports,count:db.frames.length};
 }
 if(p.kind==='run'){
  const next=review(db,p.q);
  run=next;revision++;
  return {...run.summary,revision};
 }
 if(p.revision!==revision)throw Error('条件已变，请重新选择。');
 if(p.kind==='trace'){
  const frames=await cached('../archive/nuscenes/frames.dap');
  const t=run.summary.trace;
  t.counter=replay(db,frames,run.summary.focus,run.eligible,p.gate);
  return t.counter;
 }
 if(p.kind==='export'){
  const csv=p.format==='csv',cols=['scene','n','category','uid','gt','distance','speed','closing','neighbor','past','from','to','lastSeen','missing','seconds','start','score','duplicate'];
  const histogram=xs=>Object.fromEntries(xs.map(t=>[db.names[t%16],Math.floor(t/16)]));
  const quote=v=>'"'+String(Array.isArray(v)||v&&typeof v==='object'?JSON.stringify(v):v??'').replaceAll('"','""')+'"';
  const chunks=csv?['\ufeff'+['type','source','frameScope',...cols,'single_hits','multi_hits','single_score','multi_score','single_ID','multi_ID','frozen_switches','single_hist','multi_hist'].join(',')+'\r\n']:['{"summary":',JSON.stringify(run.summary),',"validation":',JSON.stringify(db.reports),',"cases":['];
  for(let i=0;i<run.cases.length;i+=512){
   const items=run.cases.slice(i,i+512).map(e=>{
    const row=identify(db,run.summary,e),v=db.frames[e.f][4][e.j];
    const facts=v?{hist:[histogram(v[4]),histogram(v[5])],ids:[v[6]?.[8],v[7]?.[8]],scores:[v[6]?.[0],v[7]?.[0]],pair:v[14],hits:[0,1].map(k=>Math.floor((v[4+k].find(t=>t%16===v[0])||0)/16))}:null;
    return csv?[run.summary.key,run.summary.focus?'multi':'single',run.summary.nframes,...cols.map(k=>row[k]),facts?.hits[0],facts?.hits[1],facts?.scores[0],facts?.scores[1],facts?.ids[0]?.[2],facts?.ids[1]?.[0],facts?.pair,...(facts?.hist||[null,null])].map(quote).join(','):JSON.stringify({...row,facts});
   });
   chunks.push(csv?items.join('\r\n')+'\r\n':(i?',':'')+items.join(','));
  }
  if(!csv)chunks.push(']}');
  return new Blob(chunks,{type:csv?'text/csv;charset=utf-8':'application/json'});
 }
 if(!run.cases.length)throw Error('当前清单没有命中。');
 let i=p.index??0;
 if(p.uid){
  const matches=run.cases.map((e,i)=>[e,i]).filter(([e])=>e.j>=0&&db.uids[db.frames[e.f][4][e.j][1]].startsWith(p.uid));
  if(!matches.length)throw Error('当前清单不含该实例，请尝试全部真值目标。');
  if(new Set(matches.map(([e])=>db.frames[e.f][4][e.j][1])).size>1)throw Error('前缀不唯一，请输入更长的编号。');
  i=(matches.find(([e])=>db.frames[e.f][1]===p.frame)||matches[0])[1];
 }
 const e=run.cases[i];if(!e)throw Error('案例序号超出范围。');
 if(e.j<0&&p.frame!=null&&p.frame!==selected(i).n)throw Error('未匹配预测框没有可追踪的真值身份。');
 const d=details(db,run.summary,e,p.frame);
 let cloud=null;
 if(e.j>=0){
  const pack=await cached(root+(d.f>>5)+'.dap');
  const bytes=Uint8Array.from(atob(pack[d.f%32]),ch=>ch.charCodeAt(0));
  cloud=decodeObject(db.frames[d.f][4],bytes,d.series.find(x=>x.f===d.f).j);
 }
 return {...page(i),d,cloud};
}
let last=Promise.resolve();
self.onmessage=({data:{id,p}})=>{
 last=last.then(async()=>{
  try{self.postMessage({id,result:await route(p)})}
  catch(e){self.postMessage({id,error:e.message||'读取失败，请重试。'})}
 });
};
