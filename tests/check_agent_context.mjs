import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Archive} from '../docs/app/archive.js';
import {cohort,extremes,joint,environments,nearestSeries} from '../docs/app/audit-tools.js';
globalThis.fetch=async url=>new Response(readFileSync('docs/'+url.split('?')[0]));
for(const [ds,mi] of [['nuscenes',0],['semantickitti',1]]){
 const dir='docs/archive/'+ds+'/',b=x=>gunzipSync(readFileSync(dir+x+'.dap')),j=k=>JSON.parse(b(k)),fr=j('frames'),o=j('objects'),m=JSON.parse(readFileSync(dir+'index.json'));
 const a=new Archive(m,fr,o,j('cases'+mi),b('stats'+mi).buffer,mi),ids=a.scope({});
 const frame=a.one(0,0);
 assert.equal(frame.framePointCount,fr[0][3]);assert.ok(!Object.hasOwn(frame,'raw'));
 if(ds==='nuscenes'){
  const q={c:6,near:0,far:10,direction:'sides',rule:17,order:'errors'};
  const g=joint(a.grouped(ids,6,{speed:'moving'}));
  const cl=await environments(a,ids);
  const r=a.search(ids,q),h=await cohort(a,ids,6,q);
  assert.deepEqual([g.groups,g.small,g.observations,g.gt,g.tp,g.allMissed],[56,25,17635,223210,209619,3695]);
  assert.deepEqual([h.targets,h.observations,h.fn,h.gt,h.tp,r.length,r.reduce((n,v)=>n+v.err,0)],[480,1715,5219,149281,144062,326,5219]);
  assert.deepEqual(h.recallCI95,[95.2395,97.6911]);
  assert.equal(cl.positives.intersection,52);assert.equal(cl.positives.night,15);
  console.log(g.groups,g.small,g.observations,g.gt,g.tp,g.allMissed,h,r.length,r.reduce((x,t)=>x+t.err,0),cl.positives);
 }else{
  const {rows,matrix}=a.aggregate(ids);
  const e=extremes(a,rows,matrix);
  console.log(e.lowestIoU[0].name,e.mostMissed[0].name);
  const v=await nearestSeries(a,ids.slice(0,100),0,{});
  assert.deepEqual(v.evidence.segments.map(o=>o.start),[0,5,38,53,65]);
  assert.deepEqual([e.lowestIoU[0].name,e.mostMissed[0].name],['motorcyclist','terrain']);
  console.log(v.evidence.segments.map(o=>[o.start,o.uid,o.firstDistance]));
 }
}
import {catalog,frameData,compareOccupancy,detectionWindow,nearestBoxes,scores,readView} from '../docs/app/scenes.js';
const cat=await catalog(),s='scene-0003';
const q={s,i:0,radius:2,threshold:.3,classes:[]};
const pair=compareOccupancy(cat,'scene-0001',{category:'sidewalk',to:'terrain'},[0,1,2,3,4]);
assert.equal(pair.rows.length,10);
assert.deepEqual([pair.winner.model,pair.winner.frame,pair.winner.gt,pair.winner.miss],['LiDAR baseline',2,27455,17609]);
const occ=await readView(cat,{...q,task:'occ',s:pair.scene,i:1,choice:pair.winner.model,voxelClass:-1});
assert.equal(occ.cloud[4].reduce((n,v,i)=>n+Number(v===12&&occ.cloud[5][i]===13),0),pair.winner.miss);
const future=cat.future[1].hist.map(h=>scores(h).classes[0].iou);
assert.deepEqual(future,[11.81,12.12,9.94,10.36]);
const current=(await frameData(cat,s,0,true)).header;
assert.deepEqual(nearestBoxes(current.boxes,['car','pedestrian']).measurements.map(x=>[x.distance,x.direction]),[[5.12,'左后方'],[19.57,'右前方']]);
const compare=await detectionWindow(cat,q,[[s,0]],{category:'pedestrian'});
assert.deepEqual(compare.metrics.hits,{CenterPoint:2,BEVFusion:2});
assert.equal(compare.metrics.exclusiveGTMatches.BEVFusion,0);
console.log('PASS archive and task evidence');
