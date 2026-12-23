import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
import {review,details,decodeObject,score,topics} from '../docs/app/joint-core.js';
const read=k=>JSON.parse(gunzipSync(readFileSync('docs/archive/'+k+'.dap')));
const db=read('joint/review'),frames=read('nuscenes/frames');
assert.equal(db.frames.length,6019);
assert.ok(db.frames.every((r,i)=>r[0]===frames[i][0]&&r[1]===frames[i][1]&&r[2]===frames[i][2]));
const {summary:s,eligible}=review(db);
const {replay}=await import('../docs/app/trace-core.js');
const audit=replay(db,frames,s.focus,eligible,5);
assert.deepEqual([audit.common,audit.restored,audit.lost],[35626,145,119]);
for(const r of audit.runs)assert.equal(r.correct+r.other+r.unlinked,audit.common);
assert.equal(audit.runs[1].correct-audit.runs[0].correct,audit.restored-audit.lost);
assert.ok(audit.lossExamples.every(x=>x.values[0]===1&&x.values[1]!==1));
assert.throws(()=>replay(db,frames,s.focus,eligible,1));
assert.equal(s.trace.retained+s.trace.noBox,s.trace.weak);
assert.equal(s.trace.threshold[2].hits,s.overall.s[s.focus].hit);
assert.ok(Object.values(s.overall.s[s.focus]).every(Number.isFinite));
assert.equal(s.scenes,150);assert.deepEqual(s.history,{0:150,8:10,9:5859});
const p=s.pair;
assert.deepEqual([p.pairs,p.ids,p.scenes,p.legacy,p.high,p.dual,p.fixed,p.added,p.persistent],[30445,2640,149,557,159,146,549,138,8]);
assert.equal(s.groups.reduce((a,g)=>a+g.n,0),s.overall.n);
assert.equal(s.tails.reduce((a,g)=>a+g.errors,0),s.counts.failure);
assert.equal(s.overall.s[1].miss-s.overall.s[0].miss,s.overall.lost-s.overall.gain);
assert.equal(s.counts.failure,s.counts.miss+s.counts.confused);
const nearby=review(db,{c:3,far:10,neighbor:'near'}).summary.pair;
assert.deepEqual([nearby.pairs,nearby.legacy,nearby.dual,nearby.addedScenes,nearby.changed[0]],[2091,8,26,2,['scene-0524',21]]);
assert.equal(review(db,{lo:1,hi:1}).summary.pair.pairs,0);
assert.equal(review(db,{lo:1,hi:1}).summary.counts.switch,0);
assert.equal(review(db,{lo:1,hi:1}).summary.counts.late,0);
assert.equal(review(db,{c:7}).summary.counts.yaw,0);
assert.equal(review(db,{c:7}).summary.counts.absent,0);
assert.throws(()=>review(db,{near:12,far:10}));
assert.throws(()=>review(db,{scene:'unknown'}));
for(const [scene,u,lo,hi,topic,expected] of [
 ['scene-0524','f9c646dc',29,34,'added',[[90,90,90,90,90,90],[103,100,110,106,113,107],[96,96,96,96,96,96]]],
 ['scene-0559','509727ab',2,7,'fixed',[[6,1,6,21,6,6],[6,6,6,6,6,6],[4,4,4,4,4,4]]]
]){
 const {summary,cases}=review(db,{scene,lo,hi,uid:u,topic});
 const ev=details(db,summary,cases[0],hi);
 assert.deepEqual(['old','a','b'].map(k=>ev.series.map(v=>v[k])),expected);
 assert.throws(()=>details(db,summary,cases[0],lo-1));
 if(topic==='added'){
  assert.deepEqual(ev.models.map(v=>v.tp),[99,252]);
  assert.equal(ev.gt,254);assert.equal(ev.models[0].predictions[0][1],153);
 }
}
let points=0,pack;
for(let i=0;i<db.frames.length;i++){
 if(i%32===0)pack=read('joint/'+(i>>5));
 const data=Buffer.from(pack[i%32],'base64'),objs=db.frames[i][4];
 let count=0;
 for(const [j,o] of objs.entries()){
  const cloud=decodeObject(objs,data,j);
  count+=o[3];assert.equal(cloud[0].length,o[3]);
  for(const v of [0,1]){
   const r=score(o,v);
   assert.ok(r.tp<=o[3]);if(!o[3])assert.equal(r.low||r.high,false);
  }
 }
 assert.equal(data.length,7*count);points+=count;
}
assert.equal(points,10943332);
for(const topic of Object.keys(topics)){
 const {summary,cases}=review(db,{scenes:['scene-0003','scene-0524'],topic,v:0});
 assert.equal(summary.counts[topic],cases.length);
 if(cases.length)assert.ok(details(db,summary,cases[0]).n>0);
}
console.log('PASS full paired scans, per-point histograms, frozen cohorts, cases, scope and empty inputs',points);
