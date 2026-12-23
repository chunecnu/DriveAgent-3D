import {extract} from './mine-features.js';
const check=(ok,i)=>{if(!ok)throw Error('预测文件第 '+i+' 行格式不符，请核对点序、模型、类别、位姿和时间。')};
const safe=v=>typeof v==='string'&&/^[\w.\u4e00-\u9fa5][\w. \-\u4e00-\u9fa5]{0,89}$/.test(v);
const vector=(v,n,check)=>Array.isArray(v)&&v.length===n&&v.every(check);
function parse(text,m,i){
 let v;try{v=JSON.parse(text)}catch{throw Error('预测文件第 '+i+' 行 JSON 无效。')}
 const {scene,n,t,xyz,preds,pose,confidence}=v||{},size=xyz?.[0]?.length;
 check(safe(scene)&&Number.isSafeInteger(n)&&n>=0&&Number.isFinite(t)&&Array.isArray(preds)&&preds.length&&preds.length<=8&&
  size>0&&size<=500000&&vector(xyz,3,a=>vector(a,size,x=>Number.isFinite(x)&&Math.abs(x)<327))&&
  preds.every(a=>vector(a,size,x=>Number.isInteger(x)&&x>=0&&x<m.names.length))&&
  (pose==null||vector(pose,12,x=>Number.isFinite(x)&&Math.abs(x)<1e7))&&
  (confidence==null||vector(confidence,preds.length,a=>vector(a,size,x=>Number.isFinite(x)&&x>=0&&x<=1))),i);
 return {scene,n,t,pose,xyz:xyz.map(a=>Int16Array.from(a,x=>Math.round(x*100))),preds:preds.map(a=>Int8Array.from(a)),uncertainty:confidence};
}
export async function importPredictions(file,m,progress){
 if(!file?.size||file.size>512*1024**2)throw Error('请选择不超过 512 MiB 的逐帧 JSONL 文件。');
 const frames=[],rows=[],index=[],scenes=new Set();
 let meta,get,confidence,offset=0,start=0,parts=[];
 const reader=file.stream().getReader();
 async function consume(end){
  if(end-start>32*1024**2||frames.length>=50000)throw Error('每行最多 32 MiB，每个文件最多 50,000 帧。');
  const text=await new Blob(parts).text();parts=[];
  if(!text.trim())return;
  const i=rows.length+1,r=parse(text,m,i);
  if(!meta){
   meta={dataset:m.dataset,models:r.preds.map((_,j)=>'自带预测 '+(j+1)),version:'local',names:m.names,actors:m.actors,gap:m.gap};
   get=extract(meta);confidence=!!r.uncertainty;
  }
  const prev=frames.at(-1);
  check(!!r.uncertainty===confidence&&r.preds.length===meta.models.length&&
   (prev?.[0]===r.scene?r.n>prev[1]&&r.t>prev[2]:!scenes.has(r.scene)),i);
  scenes.add(r.scene);index.push([start,end]);frames.push([r.scene,r.n,r.t,r.xyz[0].length,r.pose]);rows.push(get(r));
  if(i%8===1)progress('读取自带预测 · '+i+' 帧',1+Math.floor(97*end/file.size));
 }
 try{
  while(true){
   const {done,value}=await reader.read();if(done)break;
   let j=0;
   for(let at=value.indexOf(10);at>=0;at=value.indexOf(10,j)){
    parts.push(value.subarray(j,at));await consume(offset+at);j=at+1;start=offset+j;
   }
   parts.push(value.subarray(j));offset+=value.length;
   if(offset-start>32*1024**2)throw Error('每行最多 32 MiB。');
  }
  if(offset>start)await consume(offset);
 }finally{await reader.cancel()}
 if(!meta)throw Error('没有可读取的预测。');
 return {meta,frames,signals:{schema:2,...meta,rows,confidence},
  async cloud(f){const [lo,hi]=index[f],r=parse(await file.slice(lo,hi).text(),m,f+1);return {xyz:r.xyz,preds:r.preds}}};
}
export async function cacheFile(file){
 if(!file.size||file.size>32*1024**2)throw Error('请选择有效的 .damine 特征文件。');
 const stream=file.stream().pipeThrough(new DecompressionStream('gzip')),reader=stream.getReader(),parts=[];let n=0;
 while(true){
  const {done,value}=await reader.read();if(done)break;
  if((n+=value.length)>64*1024**2){await reader.cancel();throw Error('解压内容超出上限。')}
  parts.push(value);
 }
 const {schema,dataset,models,names,rows,version,masked}=JSON.parse(await new Blob(parts).text());
 return {schema,dataset,models,names,rows,version,masked:masked===3?3:0};
}
