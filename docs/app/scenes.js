import {cached,pct,summary} from './archive.js?v=122306';
import {unpack,boxes,points} from './cloud.js?v=122407';

export const tasks={seg:'语义分割',fusion:'联合感知',joint:'LitePT-S DetSeg',boxes:'检测对照',track:'单目标跟踪',occ:'3D 占用',future:'4D 占用',qa:'场景问答'};
const dir='./tasks/',base='./archive/nuscenes/';
const local=new Set(['scene-0001','scene-0003','scene-0004']);
let dataset;
export async function catalog(){
 if(dataset)return dataset;
 const [cat,fr,meta]=await Promise.all([cached(dir+'catalog.dap'),cached(base+'frames.dap'),cached(base+'index.json')]);
 const all=Object.keys(cat.scenes).sort(),indices=new Map(fr.map(([s,n],i)=>[s+'/'+(n-1),i]));
 if(all.length!==850||indices.size!==meta.count||all.reduce((s,k)=>s+cat.scenes[k],0)!==34149)throw Error('归档清单不一致');
 const {released}=await cached(dir+'release.json?v=122306');
 dataset={...cat,meta,all,released:new Set(all.slice(0,released)),names:meta.names,indices,validation:[...new Set(fr.map(f=>f[0]))]};
 return dataset;
}
export function fileFor(cat,s,i){
 const j=cat.all.indexOf(s);
 if(j<0||i<0||i>=cat.scenes[s]||!Number.isInteger(i))throw Error('该场景中没有此帧');
 const origin=local.has(s)?dir:'https://driveagent-scenes-'+Math.floor(j/215)+'.driveagent-3d.workers.dev/';
 return origin+s+'/'+(i>>3)+'.dap';
}
export function decodeScene(buf,index,headerOnly=false){
 const view=new DataView(buf);
 let o=0;
 for(let n=0;n<=index;n++){
  const h=view.getUint32(o,true),p=view.getUint32(o+4,true),k=view.getUint32(o+8,true);
  o+=12;
  if(o+h+p+k>buf.byteLength)throw Error('点云包长度不完整');
  if(n===index){
   const header=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,o,h)));o+=h;
   if(headerOnly)return {header};
   const pts=unpack(buf.slice(o,o+p),0,header.joint?1:0);
   if(pts[0].length!==header.n)throw Error('点数不一致');
   return {header,pts,occ:new Uint32Array(buf.slice(o+p,o+p+k))};
  }
  o+=h+p+k;
 }
}
export const frameData=async(cat,s,i,head=false)=>decodeScene(await cached(fileFor(cat,s,i),true),i%8,head);
export const tally=list=>list.reduce((m,b)=>{m[b[0]]=(m[b[0]]||0)+1;return m},{});
export function compareBoxes(gt,pred,radius=2){
 const remaining=new Set(gt),extras=[],hits=[],categories={};
 for(const box of [...pred].sort((a,b)=>b[1]-a[1])){
  let best=null,d=radius;
  for(const b of remaining){
   if(b[0]!==box[0])continue;
   const dist=Math.hypot(box[3]-b[3],box[4]-b[4]);
   if(dist<d){best=b;d=dist}
  }
  if(best){remaining.delete(best);hits.push({gt:best,pred:box,distance:d})}
  else extras.push(box);
 }
 for(const [name,list] of Object.entries({truth:gt,predicted:pred,missed:[...remaining],unmatched:extras,hits:hits.map(x=>x.gt)})){
  for(const b of list){
   const v=categories[b[0]]??={truth:0,predicted:0,hits:0,missed:0,unmatched:0};
   v[name]++;
  }
 }
 return {gt:gt.length,predicted:pred.length,hits:hits.length,missed:remaining.size,unmatched:extras.length,categories,
  matched:hits,missedBoxes:[...remaining],unmatchedBoxes:extras};
}
function native(buf,index=0){
 const r=new DataView(buf);let o=0;
 for(let k=0;k<=index;k++){
  const n=r.getUint32(o,true);o+=4;
  if(k===index){
   const code=new Uint32Array(buf.slice(o,o+n*4));
   if(code.length!==n)throw Error('体素包损坏');
   for(let j=1;j<n;j++)code[j]+=code[j-1];
   return code;
  }
  o+=n*4;
 }
}
// Each voxel is represented at its native cell centre. 0 means free, 31 is ignore.
export function voxels(truth,pred,sensor,coarse=false,filter=-1){
 const size=truth.length+(pred?.length||0),x=new Int16Array(size),y=new Int16Array(size),z=new Int16Array(size),
 gt=new Int8Array(size),p=new Int8Array(size),ids=new Uint16Array(size);
 let n=0,i=0,j=0;
 const step=coarse?.8:.2,sy=coarse?10:40,sx=coarse?1280:20480;
 while(i<truth.length||j<(pred?.length||0)){
  const a=i<truth.length?(coarse?Math.floor(truth[i]/17):truth[i]>>>5):Infinity,b=j<(pred?.length||0)?pred[j]>>>5:Infinity;
  const ix=Math.min(a,b),v=a===ix?truth[i++]%(coarse?17:32):0,w=b===ix?pred[j++]%32:0;
  if(v===31||filter>=0&&v-1!==filter&&w-1!==filter)continue;
  const X=(Math.floor(ix/sx)+.5)*step-51.2,Y=(Math.floor(ix%sx/sy)+.5)*step-51.2,Z=(ix%sy+.5)*step-5;
  if(sensor){
   x[n]=Math.round(100*(sensor[0][0]*X+sensor[0][1]*Y+sensor[0][2]*Z+sensor[0][3]));
   y[n]=Math.round(100*(sensor[1][0]*X+sensor[1][1]*Y+sensor[1][2]*Z+sensor[1][3]));
   z[n]=Math.round(100*(sensor[2][0]*X+sensor[2][1]*Y+sensor[2][2]*Z+sensor[2][3]));
  }else{x[n]=Math.round(100*X);y[n]=Math.round(100*Y);z[n]=Math.round(100*Z)}
  gt[n]=v-1;p[n++]=w-1;
 }
 return [x,y,z,ids,gt,p].map(col=>col.subarray(0,n));
}
export function scores(hist){
 const n=hist.length,r=summary(hist.flat(),n);
 const cls=r.rows.slice(1),valid=cls.filter(x=>x.iou!=null);
 return {miou:pct(valid.reduce((s,v)=>s+v.tp/(v.tp+v.fp+v.fn),0),valid.length),nonempty:valid.length,classes:cls};
}
export function pool(hists){
 const n=hists[0].length,H=Array.from({length:n},()=>Array(n).fill(0));
 for(const h of hists)for(let i=0;i<n;i++)for(let j=0;j<n;j++)H[i][j]+=h[i][j];
 return scores(H);
}
const small=(b,i)=>({id:b[2]?.slice(0,10)||'P'+(i+1),category:b[0],x:b[3],y:b[4],distance:+Math.hypot(b[3],b[4]).toFixed(2),score:b[1]});
const nearest=list=>list.map(small).sort((a,b)=>a.distance-b.distance).slice(0,8);
export async function readView(cat,q,info=false){
 const {s,i,task,choice,uid,anchor,classes,threshold,radius}=q;
 if(task==='future'){
  const row=cat.future[anchor],k=i-row.anchor-1;
  if(row.scene!==s||!(k>=0&&k<4))throw Error('超出预测窗口');
  const B=info?null:await cached(dir+row.name+'.dap',true);
  const evidence={scene:s,frame:i+1,model:'OccProphet',anchor:row.anchor+1,offset:k+1,voxel_m:.2,classes:['GMO (includes parked vehicles)','GSO'],scores:scores(row.hist[k]),steps:row.hist.map((h,t)=>{const v=scores(h);return {frame:row.anchor+t+2,offset:t+1,GMO_IoU:v.classes[0].iou,GSO_IoU:v.classes[1].iou}}),fourStepPooled:pool(row.hist)};
  return {cloud:info?null:voxels(native(B,k+4),native(B,k),null,false,q.voxelClass),evidence,voxel:true};
 }
 const {header:h,pts,occ}=await frameData(cat,s,i,info&&task!=='joint');
 const pass=b=>!classes.length||classes.includes(b[0]);
 let gt=h.boxes.filter(pass),pred=[],cloud=pts;
 const e={scene:s,frame:i+1,timestamp_us:h.t,points:h.n,semanticGT:Object.fromEntries(cat.names.map((v,j)=>[v,h.gt[j]]))};
 if(task==='occ'){
  const stored=cat.occ[s]?.[choice]?.[i],paired=Object.keys(cat.occ[s]||{}).length>0;
  Object.assign(e,{type:'OpenOccupancy',model:stored?choice:null,voxel_m:.2,occupiedGT:h.occ,display_m:paired?.2:.8});
  if(stored){
   e.scores=scores(stored.hist);e.confusion=stored.hist;
   e.modelComparison=Object.fromEntries(Object.entries(cat.occ[s]).map(([k,m])=>[k,scores(m[i].hist).miou]));
   e.scenePooled=pool(Object.values(cat.occ[s][choice]).map(v=>v.hist));
  }
  if(!info){
   const [truth,pr]=await Promise.all([paired?cached(dir+'native-'+s+'-'+i+'.dap',true):null,stored?cached(dir+stored.name+'.dap',true):null]);
   cloud=voxels(truth?native(truth):occ,pr?native(pr):null,h.sensor,!paired,q.voxelClass);
  }
  return {cloud,evidence:e,voxel:true};
 }
 if(task==='fusion'&&q.choice&&q.choice!=='原始标注'){
  const mi=cat.meta.models.indexOf(q.choice),idx=cat.indices.get(s+'/'+i);
  if(mi<0||idx==null)throw Error('当前帧没有所选语义预测');
  e.model=q.choice;
  if(!info){
   const data=await points({ds:'nuscenes',m:cat.meta,frames:{[idx]:[s,i+1,0,h.n]}},idx,true);
   const pred=data[5+mi];
   cloud=[...data.slice(0,5),pred];
   const hist=Array(cat.names.length).fill(0);
   for(let j=0;j<pred.length;j++)if(data[4][j]>=0&&pred[j]>=0)hist[pred[j]]++;
   e.semanticPredictionValid=Object.fromEntries(cat.names.map((name,j)=>[name,hist[j]]));
  }
 }
 if(task==='track'){
  const track=cat.tracks[s][uid],truth=h.boxes.find(b=>b[2]===uid);
  gt=truth?[truth]:[];pred=i?[track.poses[i]]:[];
  e.track={model:'TrackAny3D',uid,seed:i===0,worst:track.worst,mean_m:track.mean,max_m:track.max,current_m:track.errors[i],errors_m:track.errors};
 }else if(task==='joint'){
  if(!h.joint)throw Error('该帧缺少联合预测');
  const idx=cat.indices.get(s+'/'+i);
  if(idx==null)throw Error('该帧没有匹配的验证归档');
  pred=(await boxes(null,idx))[1];e.model='LitePT-S DetSeg';
  const mat=new Uint32Array(256);
  for(let n=0;n<h.n;n++)if(pts[4][n]>=0)mat[pts[4][n]*16+pts[5][n]]++;
  const m=summary(mat,16);
  e.segmentation={miou:m.miou,points:m.points,accuracy:m.accuracy,perClass:Object.fromEntries(cat.names.map((name,j)=>[name,m.rows[j]]))};
 }else if(task==='boxes'){
  const models=cat.detections[s];
  e.comparison={};
  for(const [m,data] of Object.entries(models)){
   if(!data[i])continue;
   const p=data[i].filter(b=>pass(b)&&b[1]>=threshold),v=compareBoxes(gt,p,radius);
   const {matched,missedBoxes,unmatchedBoxes,...counts}=v;
   e.comparison[m]={...counts,missedNearest:nearest(missedBoxes),extraNearest:nearest(unmatchedBoxes)};
  }
  if(!models[choice]?.[i])throw Error('未找到匹配检测结果');
  pred=models[choice][i];e.model=choice;
 }
 pred=pred.filter(b=>pass(b)&&b[1]>=threshold);
 Object.assign(e,{selectedClasses:classes,gtBoxes:tally(gt),nearestGT:nearest(gt),predictedBoxes:tally(pred),nearestPred:nearest(pred)});
 if(['boxes','joint'].includes(task)){
  const v=compareBoxes(gt,pred,radius),{matched,missedBoxes,unmatchedBoxes,...totals}=v;
  Object.assign(e,{threshold,radius_m:radius,detection:totals,nearestMissed:nearest(missedBoxes),nearestFalse:nearest(unmatchedBoxes)});
 }
 return {header:h,cloud,rawBoxes:[gt,pred],evidence:e};
}

// Use native confusion counts for the whole playback window, including missing denominators.
export function compareOccupancy(cat,scene,plan,frames){
 const from=cat.names.indexOf(plan.category),to=cat.names.indexOf(plan.to);
 if(from<0||to<0||from===to)return null;
 const rows=[];
 for(const [model,archive] of Object.entries(cat.occ[scene]||{})){
  for(const i of frames){
   const row=archive[i]?.hist?.[from+1];
   if(!row)continue;
   const gt=row.reduce((x,y)=>x+y,0),miss=row[to+1];
   rows.push({model,frame:i+1,gt,miss,pct:pct(miss,gt)});
  }
 }
 const winner=rows.filter(r=>r.gt).sort((a,b)=>b.miss*a.gt-a.miss*b.gt||a.frame-b.frame)[0];
 return {scene,from:plan.category,to:plan.to,denominator:'该帧该真值类的全部原生体素',rows,winner};
}
export async function detectionWindow(cat,q,timeline,plan){
 const counts={},only={},boxes=new Map(),models=Object.keys(cat.detections[q.s]);
 const filter=(b)=>!plan.category||b[0]===plan.category;
 let compared=0;
 for(const [s,i] of timeline){
  if(models.some(k=>!cat.detections[s]?.[k]?.[i]))continue;
  const gt=(await frameData(cat,s,i,true)).header.boxes.filter(filter);
  const matched=models.map(k=>compareBoxes(gt,cat.detections[s][k][i].filter(b=>filter(b)&&b[1]>=q.threshold),q.radius).matched);
  const entry={};
  matched.forEach((v,j)=>{
   const k=models[j];
   counts[k]=(counts[k]||0)+v.length;
   entry[k]=v.filter(x=>!matched.some((w,l)=>l!==j&&w.some(t=>t.gt===x.gt)));
   only[k]=(only[k]||0)+entry[k].length;
  });
  boxes.set(s+'/'+i,entry);compared++;
 }
 return {boxes,metrics:{category:plan.category,pairedFrames:compared,selectedFrames:timeline.length,hits:counts,exclusiveGTMatches:only,
  definition:'同一帧等类别真值，按预测分数降序，在半径内最近中心一对一匹配。独有指仅该模型命中的真值。计数按帧，不能外推未评测帧。',radius:q.radius,threshold:q.threshold}};
}
export function nearestBoxes(list,classes){
 const out=[];
 for(const name of classes){
  const [b]=list.filter(b=>b[0]===name).sort((a,b)=>Math.hypot(a[3],a[4])-Math.hypot(b[3],b[4]));
  if(b)out.push(b);
 }
 return {boxes:out,measurements:out.map((b,i)=>({...small(b,i),direction:(b[4]>0?'左':b[4]<0?'右':'')+(b[3]>=0?'前':'后')+'方'}))};
}
