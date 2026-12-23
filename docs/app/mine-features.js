// Input contract: coordinates (cm), poses and hard predictions ONLY.
// No GT, matched objects, ignored-point masks, labels or validation counts.
export function columns(buffer,index,count){
 const view=new DataView(buffer);
 let off=0;
 for(let j=0;j<=index;j++){
  const n=view.getUint32(off,true);off+=4;
  if(!n||n>2000000||off+n*(9+count)>buffer.byteLength)throw Error('预测块长度异常');
  if(j!==index){off+=n*(9+count);continue}
  const xyz=[];
  for(let axis=0;axis<3;axis++){
   const a=new Int16Array(buffer.slice(off,off+2*n));off+=2*n;
   for(let i=1;i<n;i++)a[i]+=a[i-1];
   xyz.push(a);
  }
  off+=3*n; // bypass instance and semantic label columns
  return {xyz,preds:Array.from({length:count},(_,i)=>new Int8Array(buffer,off+i*n,n))};
 }
}
const key=(x,y,z,p)=>Math.floor((x*p[0]+y*p[1]+z*p[2])/100+p[3])*4294967296+
 Math.floor((x*p[4]+y*p[5]+z*p[6])/100+p[7])*65536+Math.floor((x*p[8]+y*p[9]+z*p[10])/100+p[11]);
export function extract(m){
 const M=m.models.length,C=m.names.length,actors=new Uint8Array(C);
 for(const k of m.actors)actors[k]=1;
 let last;
 const votes=new Uint8Array(C);
 return function features({xyz:[x,y,z],preds,pose,scene,n,t,uncertainty}){
  const pair=pose&&last&&last.scene===scene&&last.n+1===n&&t>last.t&&t-last.t<=m.gap;
  const same=pair?last.maps:null;
  const maps=Array.from({length:M},()=>new Map());
  // predicted count, other-model disagreement, actor/environment split,
  // co-observed voxel support, no previous vote for current class, low confidence
  const counts=Array.from({length:M},()=>Array.from({length:C},()=>[0,0,0,0,0,0,0,0]));
  if(preds.length!==M||preds.some(a=>a.length!==x.length)||y.length!==x.length||z.length!==x.length)throw Error('点序长度不一致');
  for(let i=0;i<x.length;i++){
   if(m.masked&&x[i]*x[i]+y[i]*y[i]<10000*m.masked*m.masked)continue;
   let different=false,env=false;
   const first=preds[0][i];let top=first;votes.fill(0);votes[first]=1;
   for(let j=1;j<M;j++){
    const k=preds[j][i];
    if(++votes[k]>votes[top])top=k;
    if(k!==first)different=true;
    if(actors[k]!==actors[first])env=true;
   }
   const id=pose?key(x[i],y[i],z[i],pose):0;
   for(let j=0;j<M;j++){
    const c=preds[j][i];
    if(c<0||c>=C)throw Error('预测类别越界');
    const v=counts[j][c];
    v[0]++;if(different)v[1]++;if(env)v[2]++;
    // Predictions of this class unsupported by all peers; omissions relative to a peer majority.
    if(M>1&&votes[c]===1)v[6]++;
    if(top!==c&&votes[top]*2>M-1)counts[j][top][7]++;
    if(different&&c===top&&2*votes[top]===M){
     for(let u=0;u<M;u++){
      const k=preds[u][i];
      if(k!==c&&2*votes[k]===M){counts[j][k][7]++;break}
     }
    }
    if(uncertainty&&uncertainty[j][i]<.6)v[5]++;
    if(pose){
     const b=1<<c,h=maps[j],u=h.get(id)||0;
     if(!(u&b))h.set(id,u|b);
     if(same){
      const old=same[j].get(id);
      if(old){v[3]++;if(!(old&b))v[4]++}
     }
    }
   }
  }
  last=pose?{maps,n,t,scene}:null;
  return counts;
 };
}
export async function compileMining(m,frames,read,progress=()=>{}){
 const masked=m.dataset==='nuscenes'?3:0;
 const get=extract({...m,masked}),rows=[];
 for(let f=0;f<frames.length;f++){
  const [scene,n,t,size,pose]=frames[f],data=await read(f);
  if(data.xyz[0].length!==size)throw Error('完整扫描点数不一致');
  rows.push(get({...data,scene,n,t,pose}));
  if(f%32===0)progress('扫描完整预测 '+(f+1)+' / '+frames.length,1+Math.floor(f/frames.length*98));
 }
 return {schema:2,masked,dataset:m.dataset,version:m.version,models:m.models,names:m.names,rows};
}
