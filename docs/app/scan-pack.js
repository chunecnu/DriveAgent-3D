// A local file handle, never a URL. Each entry is bounded and independently verified.
import {Archive} from './archive.js?v=122306';
const check=(test)=>{if(!test)throw Error('本机归档不完整或版本不兼容，请重新导出。')};
const safe=v=>typeof v==='string' && /^[\p{L}\d _.·+-]{1,160}$/u.test(v);
export async function openPack(file){
 const end=await file.slice(-12).arrayBuffer();
 check(end.byteLength===12&&new TextDecoder().decode(end.slice(4))==='DASCAN01');
 const size=new DataView(end).getUint32(0,true),start=file.size-size-12;
 check(start>0&&size<=8e6);
 const entries=JSON.parse(await file.slice(start,-12).text());
 async function part(key,raw=false){
  check(Object.hasOwn(entries,key));
  const [offset,n,digest]=entries[key];
  check([offset,n].every(Number.isSafeInteger)&&offset>=0&&n>0&&n<=128e6&&offset+n<=start);
  const chunk=file.slice(offset,offset+n);
  const hash=await crypto.subtle.digest('SHA-256',await chunk.arrayBuffer());
  check([...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('')===digest);
  if(key==='index.json'){check(n<=4e6);return JSON.parse(await chunk.text())}
  const reader=chunk.stream().pipeThrough(new DecompressionStream('gzip')).getReader(),data=[];
  let bytes=0;
  while(true){
   const {done,value}=await reader.read();if(done)break;
   bytes+=value.length;if(bytes>180e6){await reader.cancel();check(false)} data.push(value);
  }
  const blob=new Blob(data);
  return raw?blob.arrayBuffer():JSON.parse(await blob.text());
 }
 const m=await part('index.json');
 check(['waymo','nuscenes','semantickitti'].includes(m.dataset)&&Number.isInteger(m.count)&&m.count>0&&m.count<=1000000);
 check(m.names.length<=22&&m.names.length>0&&m.names.every(safe)&&m.models.length&&m.models.every(safe)&&m.scenes.every(safe));
 check(m.rules.length===17&&m.rules.every(safe)&&m.groups.length===16&&m.models[m.default]&&/^[0-9a-f]{64}$/.test(m.version));
 check(m.groups.join('|')==='0-10|10-20|20-30|30-40|40-50|50-70|70+|front|left|rear|right|z<-1|-1<=z<0|0<=z<2|z>=2|edge FN');
 check(new Set(m.names).size===m.names.length&&new Set(m.models).size===m.models.length&&Number.isInteger(m.default));
 check([...m.traffic,...m.actors].every(c=>Number.isInteger(c)&&!!m.names[c])&&m.gap>0&&Number.isFinite(m.gap));
 const geometry=Object.hasOwn(entries,'0');
 return {m,geometry,part,async archive(mi){
  check(Number.isInteger(mi)&&!!m.models[mi]);
  const frames=await part('frames.dap'),obj=await part('objects.dap'),cases=await part('cases'+mi+'.dap'),buf=await part('stats'+mi+'.dap',true);
  check(frames.length===m.count&&frames.every(([s,n,t,p])=>safe(s)&&Number.isInteger(n)&&n>=0&&Number.isFinite(t)&&Number.isSafeInteger(p)&&p>=0));
  const scenes=new Set(m.scenes);
  check(frames.every(([s,n],i)=>scenes.has(s)&&(!i||frames[i-1][0]!==s||frames[i-1][1]<n)));
  check(obj.uids.every(safe)&&obj.tags.every(safe));
  check(obj.rows.every(r=>r.slice(0,4).every(Number.isInteger)&&r.slice(4,7).every(Number.isFinite)&&
   Number.isSafeInteger(r[6])&&[r[8],r[9],r[14],r[15]].every(v=>v==null||Number.isFinite(v))&&
   safe(r[11])&&safe(r[12])&&r[7].every(h=>h.every(n=>Number.isInteger(n)&&n>=m.names.length))));
  check(cases.every(r=>r.slice(0,8).every(Number.isSafeInteger)&&safe(r[9])));
  check(obj.rows.every(r=>frames[r[0]]&&m.names[r[1]]&&obj.uids[r[2]]&&r[6]>0&&r[7].length===m.models.length&&r[7].every(h=>h.reduce((s,num)=>s+Math.floor(num/m.names.length),0)===r[6])));
  check(cases.every(([a,b,f,c,id])=>frames[a]&&frames[b]&&a<=f&&f<=b&&frames[a][0]===frames[b][0]&&m.names[c]&&(id===-1||obj.uids[id])));
  return new Archive(m,frames,obj,cases,buf,mi);
 }};
}
