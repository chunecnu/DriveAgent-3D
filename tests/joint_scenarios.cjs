const assert=require('node:assert/strict');
module.exports=async({p,base,live,snap,errors,download,out})=>{
 const tab=key=>p.click('#jnav [data-jtab="'+key+'"]');
 const until=async(selector,word)=>p.waitForFunction(([s,v])=>document.querySelector(s)?.innerText.includes(v),[selector,word]);
 await p.goto(base+'#scan/joint');
 await until('#jbody','158,253');await snap('overview-joint');
 await tab('track');await until('#jbody','30,445');assert.match(await p.innerText('#jbody'),/557/);await snap('association',true);
 await p.click('[data-jdemo="3"]');await until('#jbody','2,091');assert.match(await p.innerText('#jbody'),/8 次变为 26/);
 await p.click('[data-jdemo="0"]');await until('#jbody','99 / 254');await until('#jbody','252 / 254');
 await p.locator('.jpics').scrollIntoViewIfNeeded();await snap('evidence');await p.click('[data-jstep="-1"]');await until('.jcase h2:nth-of-type(1)+.srow','33 帧');
 await p.click('[data-jstep="1"]');await until('#jbody','99 / 254');
 if(!live){
  const ask=await require('./agent_replay.cjs')(p,'joint');
  const v=await ask('上一帧呢',{action:'frame',relative:-1});assert.equal(v.selected.n,33);
  const w=await ask('再看下一帧',{action:'frame',relative:1});
  assert.equal(w.resolvedFrame.from,33);assert.equal(w.resolvedFrame.to,34);assert.equal(w.selected.n,34);assert.equal(w.selected.uid,v.selected.uid);
  assert.deepEqual(w.selected.models.map(r=>r.tp),[99,252]);
  assert.ok(w.selected.series.some(r=>r.n===34&&r.r1>r.r0));
 }
 await p.selectOption('#jpaint','pred');await p.click('#jwide');await snap('full-joint');
 await p.click('#jwide');await tab('report');await p.waitForSelector('#jpaper img');
 await download('#jhtml','joint.html');await download('[data-jexport="json"]','joint.json');await download('[data-jexport="csv"]','joint.csv');
 const record=JSON.parse(require('node:fs').readFileSync(out+'/joint.json')).cases;
 assert.ok(record.some(o=>o.n===34&&o.facts.hist[0].truck===153));
 assert.ok(await p.locator('#jpaper .jtgraph').count());
 await p.pdf({path:out+'/joint.pdf',format:'A4',printBackground:true,preferCSSPageSize:true});
 await p.click('[data-jdemo="1"]');await until('#jbody','509727ab');await until('#jbody','3 帧');
 await p.click('[data-jdemo="2"]');await until('#jbody','3,912');
 await p.selectOption('#jtopic','fp');await until('#jbody','该预测框');
 await p.click('#jclear');await until('#jbody','158,253');await tab('tail');await p.waitForSelector('[data-jtail]');await snap('tails');
 await p.click('[data-jtail]');await p.waitForSelector('#jpaint');await p.click('#jclear');await until('#jbody','158,253');
 await p.click('#jexpand');await p.click('#jnone');
 for(let i=0;i<2;i++)await p.locator('#jadvanced [type=checkbox]').nth(i).check();
 await p.fill('#jflo','1');await p.fill('#jfhi','3');await p.click('#japply');await until('#jform','6 帧');
 await p.goto(base+'#scan/nuscenes');await p.waitForSelector('#sout .skpis');
 await p.goto(base+'#scan/joint');await until('#jbody','158,253');
 assert.deepEqual(errors,[]);console.log('PASS joint browser: scope, both cases, frame, images, FP, tail, navigation, downloads');
};
