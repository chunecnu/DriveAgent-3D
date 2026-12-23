import assert from 'node:assert/strict';
import {readFileSync,openAsBlob} from 'node:fs';
import {load,pct,compile} from '../docs/app/archive.js';
import {scan,evidence} from '../docs/app/scan-core.js';
import {openPack} from '../docs/app/scan-pack.js';
import {compare,crossSlice,equivalents,acquisition,canonical,sampleReview} from '../docs/app/scan-compare.js';
import {planInput} from '../docs/app/scan-agent.js';
globalThis.fetch=async url=>new Response(readFileSync('docs/'+url.split('?')[0]));
const sum=(rows,fn)=>rows.reduce((n,r)=>n+fn(r),0);
const sources=[],pack=process.argv[2]?await openPack(await openAsBlob(process.argv[2])):null;
const expected={
 nuscenes:[6019,150248550,9621,2937,12596,179],
 semantickitti:[4071,476757723,1418,138,2642,148],
 waymo:[5976,926724015,8272,2869,10208,610]
};
assert.throws(()=>compile(new Uint32Array([99]).buffer,1,22));
assert.equal(sampleReview([1,2,3])[1].hiddenPct,16.67);
assert.equal(sampleReview([])[2].hiddenPct,null);
await assert.rejects(()=>openPack(new Blob(['truncated'])));
await assert.rejects(()=>load('waymo'));
for(const ds of Object.keys(expected)){
 const file=ds==='waymo'?pack:null;
 if(ds==='waymo'&&!file)continue;
 const m=file?file.m:JSON.parse(readFileSync('docs/archive/'+ds+'/index.json'));
 const c=m.names.indexOf(canonical(ds,'pedestrian'));
 for(const [mi,model] of m.models.entries()){
  const a=file?await file.archive(mi):await load(ds,mi);
  const {summary:s,ids,lists}=scan(a,{});
  assert.equal(s.model,model);
  assert.equal(s.frames,m.count);
  assert.equal(s.points,m.summaries[mi].points);
  assert.equal(s.points,sum(s.classes,v=>v.gt));
  assert.equal(s.fn,sum(s.classes,v=>v.fp));
  assert.equal(s.fn,sum(s.pairs,v=>v.points));
  assert.equal(s.fn,sum(s.grouped.slice(0,7),v=>v.fn));
  assert.equal(s.cohort.fn,sum(s.joint,v=>v.fn));
  assert.equal(s.cohort.fn,sum(lists.any,v=>v.err));
  assert.equal(s.rules.length,17);
  assert.equal(s.risk.low,sum(s.risk.priority,v=>v[1]));
  for(const [list,rows] of Object.entries(lists)){
   assert.ok(rows.every(e=>e.f>=e.a&&e.f<=e.b&&a.frames[e.a][0]===a.frames[e.b][0]),list);
   if(rows.length)assert.equal(evidence(a,rows[0]).current.frame,a.frames[rows[0].f][1]);
  }
  console.log(ds,model,s.frames,s.points,s.miou);
  if(mi!==m.default)continue;
  const ped=scan(a,{categories:[c]});
  assert.deepEqual([s.frames,s.points,ped.summary.incidents.rawCount,ped.summary.incidents.count,s.risk.low,s.risk.sustained],expected[ds]);
  s.acquisition={};
  for(const key of Object.keys(equivalents)){
   const obs=acquisition(a,ids,key);
   const j=m.names.indexOf(obs.category);
   assert.equal(obs.total.gt,sum(s.joint.filter(g=>g.category===obs.category),r=>r.gt));
   assert.equal(obs.review[0].episodes,lists.complete.filter(e=>e.c===j).length);
   assert.equal(obs.total.n,sum(obs.cells,r=>r.n));
   assert.equal(obs.total.miss,sum(obs.cells,r=>r.miss));
   s.acquisition[key]=obs;
  }
  sources.push(s);
  assert.throws(()=>scan(a,{range:{scenes:['missing']}}));
  assert.throws(()=>scan(a,{filters:{near:30,far:20}}));
  const filtered=scan(a,{categories:[c],filters:{near:20,far:30,points:11,maxPoints:20}});
  const item=lists.complete.find(e=>e.b-e.a>=3&&e.c===c);
  const f=item.a+1;
  assert.ok(evidence(a,item,f).frames.length>1);
  assert.deepEqual(evidence(a,item,f,f,f).frames.map(row=>row[0]),[a.frames[f][1]]);
  const bin=s.acquisition.pedestrian.cells[14];
  assert.equal(filtered.summary.cohort.observations,bin.n);
  assert.equal(filtered.summary.cohort.allMissed,bin.miss);
  assert.equal(sum(filtered.lists.complete,e=>e.b-e.a+1),bin.miss);
  const fixed=scan(a,{categories:[c],filters:{minSpeed:0,maxSpeed:2,minFrames:3}});
  for(const e of fixed.lists.complete){
   assert.ok(e.b-e.a>=2);
   for(let f=e.a;f<=e.b;f++){
    const r=a.at(f,c,e.id);assert.ok(r[8]!=null&&r[8]>=0&&r[8]<2&&!a.hits(r));
   }
  }
  if(ds==='semantickitti'){
   const scoped=scan(a,{range:{scenes:['08'],lo:100,hi:500}});
   assert.equal(scoped.summary.frames,401);
   assert.equal(scoped.summary.points,47956796);
   assert.equal(ped.summary.cohort.observations,4425);
   assert.equal(ped.summary.cohort.allMissed,1625);
  }
  if(ds==='nuscenes')assert.equal(ped.summary.common.count,109);
  const state={manifest:()=>m,ds,models:{[ds]:mi},available:[ds],multi:false,config:{range:{lo:4}}};
  assert.deepEqual(planInput(state,{category:'pedestrian',minFrames:3}).config,{range:{lo:4},categories:[c],filters:{minFrames:3}});
  assert.throws(()=>planInput(state,{category:'unavailable'}));
  assert.throws(()=>planInput(state,{dataset:'multi',minSpeed:2}));
 }
}
assert.throws(()=>compare([sources[0],sources[0]],'pedestrian'));
for(const name of Object.keys(equivalents)){
 const r=compare(sources,name,30);
 assert.equal(r.frames,pack?16066:10090);assert.equal(r.points,pack?1553730288:627006273);
 for(const [i,s] of r.scope.entries()){
  const selected=r.match.filter(cell=>cell.cells.every(c=>c.n>=30));
  const w=row=>Math.min(...row.cells.map(c=>c.n));
  assert.equal(s.adjustedMissPct,pct(sum(selected,row=>w(row)*row.cells[i].miss/row.cells[i].n),sum(selected,w)));
  assert.equal(s.covered,sum(selected,row=>row.cells[i].n));
 }
 const cell=crossSlice(r,{near:20,far:30,points:11,maxPoints:20});
 assert.deepEqual(cell.groups.map(g=>g.miss),r.match[14].cells.map(c=>c.miss));
 assert.throws(()=>crossSlice(r,{near:18,far:27}));
 assert.equal(compare(sources,name,1e9).scope[0].adjustedMissPct,null);
 console.log(name,r.bins,r.scope.map(s=>[s.total.n,s.total.missPct,s.adjustedMissPct]));
}
console.log('PASS full selection / models / cohort / heatmap / drill / temporal sampling / agent scope');
