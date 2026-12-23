// Usage: node tools/build_mining.mjs /path/to/cloud/full [private.dascan out.damine]
import {readFileSync,writeFileSync,openAsBlob} from 'node:fs';
import {gzipSync,gunzipSync} from 'node:zlib';
import {resolve} from 'node:path';
import {compileMining,columns} from '../docs/app/mine-features.js';
import {openPack} from '../docs/app/scan-pack.js';
const [root,pack,out]=process.argv.slice(2);
if(!root||/(^|\/)lite\/?$/.test(root))throw Error('Supply the full-resolution archive');
const zip=x=>gzipSync(JSON.stringify(x),{level:7});
for(const d of ['nuscenes','semantickitti']){
 const base='docs/archive/'+d+'/';
 const frames=JSON.parse(gunzipSync(readFileSync(base+'frames.dap'))),m=JSON.parse(readFileSync(base+'index.json'));
 let buf;
 const output=await compileMining(m,frames,f=>{
  if(f%8===0){
   const b=gunzipSync(readFileSync(root+'/'+d+'/'+(f>>3)+'.dap'));
   buf=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
  }
  return columns(buf,f%8,m.models.length);
 },(msg,v)=>{if(v%20===1)console.log(d,msg)});
 writeFileSync(base+'signals.dap',zip(output));console.log('done',d,output.rows.length);
}
if(pack){
 if(!out||resolve(out).startsWith(resolve('.')+'/')||!out.endsWith('.damine'))throw Error('Use a private path outside the repository.');
 const p=await openPack(await openAsBlob(pack));
 if(!p.geometry||p.m.dataset!=='waymo')throw Error('Waymo 3D pack required');
 const output=await compileMining(p.m,await p.part('frames.dap'),async f=>columns(await p.part(String(f),true),0,p.m.models.length),
   (msg,v)=>{if(v%10===1)console.log('Waymo',msg)});
 writeFileSync(out,zip(output),{mode:0o600});console.log('private only',output.rows.length);
}
