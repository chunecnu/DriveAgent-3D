import assert from 'node:assert/strict';
import {openAsBlob,readFileSync} from 'node:fs';
import {load} from '../docs/app/archive.js';
import {openPack} from '../docs/app/scan-pack.js';
import {scan} from '../docs/app/scan-core.js';
import {project,gateSpan,analyzeRoad,pathAt,settings} from '../docs/app/road-core.js';
globalThis.fetch=async url=>new Response(readFileSync('docs/'+url.split('?')[0]));
const go=[[0,0,0],[1,0,1],[2,0,2]],back=[...go,[0,0,4]];
assert.equal(project(1,1,go).t,1);assert.equal(project(1,1,go).d,1);
assert.equal(project(-1,0,go).interior,false);assert.equal(project(1,1,back).ambiguous,true);
assert.equal(project(0,0,[[0,0,0],[0,0,1],[1,0,2]]).ambiguous,true);
assert.throws(()=>settings({span:-1}));assert.throws(()=>settings({seconds:10}));
const a={frames:[[0,1,0],[0,2,.499858]],actors:new Set([0]),at:()=>[0,0,0,0,0,0,10,[[21]]],mi:0,k:2};
const g=(cut=10,dt=.5)=>gateSpan(a,{a:0,b:1},cut,dt).pass;
assert.equal(g(),false);assert.equal(g(10,0),true);assert.equal(g(11,0),false);
a.frames[1][2]=.5;assert.equal(g(),true);
a.at=()=>[0,0,0,0,0,0,10,[[10,11]]];assert.equal(g(),false);
const expected={nuscenes:[12596,1768,1267,9561,3,5,9,179,495],semantickitti:[2642,55,15,2572,23,28,43,148,194],waymo:null};
for(const ds of Object.keys(expected)){
 if(!process.argv[2]&&ds==='waymo')continue;
 const pack=ds==='waymo'?await openPack(await openAsBlob(process.argv[2])):null;
 const x=pack?await pack.archive(pack.m.default):await load(ds);
 const t=performance.now(),run=scan(x,{}),r=run.summary.road;
 const counts=[r.low,r.counts.window,r.counts.stopped,r.eligible];
 let prev=new Set();
 for(const width of [1.5,2,2.5]){
  const m=width===2?run:analyzeRoad(x,run.ids,[...x.traffic],{},run.lists.severity,{width});
  const ids=new Set(m.lists.path.map(e=>[e.id,e.c,e.a,e.b].join('/')));
  assert.equal(ids.size,m.lists.path.length);
  for(const id of prev)assert.ok(ids.has(id),'Narrower band must be a subset');
  prev=ids;
  counts.push(m.lists.path.length);
 }
 counts.push(r.original,r.trial);
 console.log(ds,counts,'ms',Math.round(performance.now()-t),r.all,r.listCounts);
 if(expected[ds])assert.deepEqual(counts,expected[ds]);
 assert.ok(r.low>0 && r.eligible>0);
 assert.ok(counts[4]<=counts[5]&&counts[5]<=counts[6]);
 assert.equal(r.low,r.counts.window+r.counts.stopped+r.counts.unobserved+r.eligible);
 assert.ok(r.durations[0][1]>=r.durations[1][1]&&r.durations[1][1]>=r.durations[2][1]);
 assert.equal(r.durations[1][1],r.trial);
 for(const e of run.lists.added)assert.ok(!e.gate.baseline.pass&&e.gate.trial.pass);
 for(const e of run.lists.removed)assert.ok(e.gate.baseline.pass&&!e.gate.trial.pass);
 const fixed=analyzeRoad(x,run.ids,[...x.traffic],{},run.lists.severity,{cut:10});
 assert.equal(fixed.lists.removed.length+fixed.lists.added.length,0);
 assert.equal(r.trial,r.listCounts.retained+r.listCounts.added);
 assert.equal(r.original,r.listCounts.retained+r.listCounts.removed);
 assert.equal(r.original,r.listCounts.both+r.listCounts.onlyOld+r.disabledOld);
 assert.equal(r.all.inside,run.lists.control.reduce((s,e)=>s+e.b-e.a+1,0)+r.all.miss);
 assert.equal(pathAt(x,0,3,new Set([0])),null);
 const b=run.summary.boundary;
 if(ds==='nuscenes'){
  assert.equal(b.bands[1].tp,88457);assert.equal(b.bands[1].status,'不确定');
  assert.equal(b.cells[14].miss,4);assert.equal(b.cells[14].gt,1180);
 }
 const by=scan(x,{range:{lo:1,hi:1}});
 assert.equal(by.summary.road.eligible,0);
 assert.ok(by.summary.boundary.bands.every(v=>v.status!=='通过'||v.blocks>=5));
}
