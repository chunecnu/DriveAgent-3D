const assert=require('node:assert/strict'),fs=require('node:fs');
module.exports=async({p,base,wait,live,snap,errors,download,out,pack,report})=>{
 const until=(s,t)=>p.waitForFunction(([s,t])=>document.querySelector(s)?.innerText.includes(t),[s,t]);
 const tab=k=>p.click('#snav [data-sview="'+k+'"]'),jt=()=>p.click('#jnav [data-jtab="trace"]');
 const shot=async(k,sel)=>{
  const loc=p.locator(sel).first();await loc.scrollIntoViewIfNeeded();
  await loc.screenshot({path:out+'/'+k+'.png'});fs.writeFileSync(out+'/'+k+'.txt',await loc.innerText());
 };
 if(!live&&process.env.SCAN_CLOUD_DIR)await p.route('https://driveagent-lidar.driveagent-3d.workers.dev/**',async r=>{
  const url=new URL(r.request().url());
  if(!/^\/(nuscenes|semantickitti)\/\d+\.dap$/.test(url.pathname))return r.abort();
  if(p.url().includes('#scan/nuscenes')&&await p.locator('#mcanvas').count())await new Promise(ok=>setTimeout(ok,350));
  return r.fulfill({path:process.env.SCAN_CLOUD_DIR+url.pathname,headers:{'access-control-allow-origin':'*'}});
 });
 await p.goto(base+'#scan/joint');await until('#jbody','158,253');await jt();await until('#jbody','35,626');
 await shot('branch','#jbody section:nth-child(1)');await shot('sweep','#jbody section:nth-child(2)');
 await shot('center','#jbody section:nth-child(3)');await snap('trace');
 if(!live){
  const ask=await require('./agent_replay.cjs')(p,'joint');
  const result=await ask('只校正中心能修复多少对，损失多少对？',{action:'trace',gate:5});
  const z=result.diagnostic;assert.equal(z.counter.restored,145);assert.equal(z.counter.lost,119);
  assert.equal(z.retained+z.noBox,z.weak);
  assert.equal((await ask('改成3米再试',{action:'trace',gate:3})).diagnostic.counter.gate,3);
 }
 await p.click('[data-jgate="8"]');await until('#jbody','几何回放 · 8');
 await p.click('[data-jgate="5"]');await until('#jbody','几何回放 · 5');
 await p.click('[data-jprobe="0"][data-jset="examples"]');await p.waitForSelector('.jpics');
 await shot('probe','.jcase');await jt();await p.waitForSelector('[data-jtopic="covered"]');
 for(const key of ['covered','unseen','soft','broken','isolated']){
  await p.click('[data-jtopic="'+key+'"]');await p.waitForSelector('.jpics');
  assert.equal(await p.inputValue('#jtopic'),key);if(key==='covered'||key==='isolated')await shot(key,'.jcase');
  await jt();await p.waitForSelector('[data-jtopic="covered"]');
 }
 await p.goto(base+'#scan/nuscenes');await wait();await tab('response');await until('#sout','2,111');
 await shot('drive','#sout .sblock:nth-child(1)');await shot('approach','#sout .sblock:nth-child(2)');
 await snap('response');
 const ask=live?null:await require('./agent_replay.cjs')(p,'scan');
 if(ask){
  const ev=await ask('从低召回到恢复，行驶距离的中位数是多少？',{action:'response'});
  assert.equal(ev.response.counts.response,2111);
 }
 await p.locator('[data-queue="response"]').first().click();
 await until('#sdetail','25.65');await p.waitForSelector('#sdetail canvas');
 await shot('mark','#sdetail .rnote');await snap('review');
 if(ask){
  const ev=await ask('跳到稳定恢复起点',{action:'frame',frame:32});
  assert.equal(ev.current.frame,32);assert.equal(ev.case.response.confirm,34);assert.match(ev.recoveryRule,/严格大于 50%/);
 }
 await p.locator('button[data-seek="34"]').first().click();await until('#sdetail','scene-0795 / 34');await p.waitForFunction(()=>document.querySelector('#squality')?.innerText.includes('点'));await shot('recover','#sdetail');await shot('points','#sdetail .sviewer');
 await tab('response');await p.click('[data-queue="forecast"]');await until('#sdetail','DCA');
 await shot('ttc','#sdetail .rnote');
 await tab('mine');await p.click('#mmine');await until('#sout','1,404');
 await p.waitForSelector('#mcanvas[data-ready]');await shot('blind','#sout .sblock:nth-child(3)');
 await shot('toolbar','#sout .sblock:nth-child(1)');
 assert.doesNotMatch(await p.innerText('#sout'),/峰值真值/);
 if(ask){
  const r=await ask('先只看前100个候选。',{action:'mine',budget:100});
  assert.equal(r.validation,null);assert.equal(r.selected,100);
  const after=await ask('切到候选下一帧。',{action:'frame',relative:1});
  assert.equal(after.view.frame,33);assert.equal(after.current.frame,32);assert.equal(after.validation,null);assert.ok(!('evaluation' in after.view));
  await ask('回峰值帧',{action:'mine',frame:32});
  const v=await ask('现在揭盲验收。',{action:'mine',validate:true});
  assert.equal(v.validation.hits,77);assert.equal(v.validation.exact,43);
 }else await p.click('#mvalidate');
 await until('#sout','77 / 100');await shot('accuracy','#sout .sblock:nth-child(2)');
 await p.click('[data-mmark="送标"]');
 // Do not wait for a canvas: export must include the frame even on a cold cache.
 const fast=p.waitForEvent('download');await p.click('[data-mout="html"]');await (await fast).saveAs(out+'/immediate.html');
 assert.ok(fs.readFileSync(out+'/immediate.html','utf8').includes('data:image/png'));
 await p.waitForSelector('#mcanvas[data-ready]');
 await shot('picked','#sout .sblock:nth-child(3)');await shot('list','#sout .sblock:nth-child(4)');
 for(const t of ['csv','json','send'])await download('[data-mout="'+t+'"]','mining.'+t);
 const selected=JSON.parse(fs.readFileSync(out+'/mining.send'));
 assert.equal(selected.clips.length,1);assert.ok(!('evaluation' in selected.clips[0]));
 const pr=p.waitForEvent('download');await p.click('[data-mout="html"]');await (await pr).saveAs(out+'/queue-review.html');
 assert.ok(fs.readFileSync(out+'/queue-review.html','utf8').includes('data:image/png'));
 // Switch from a recommended peak to its missed neighbour, then to another frame.
 await p.locator('[data-mpick="1"]').first().click();await until('#sout','峰值真值 262');
 await p.click('[data-mstep="-1"]');await until('#sout','当前第 32 帧');
 await until('#sout .mcurrent','真值 227，预测 3，命中 3');
 const shifted=p.waitForEvent('download');await p.click('[data-mout="html"]');await(await shifted).saveAs(out+'/shifted.html');
 const doc=fs.readFileSync(out+'/shifted.html','utf8');
 assert.ok(doc.includes('data:image/png')&&doc.includes('真值 227，预测 3，命中 3')&&doc.includes('峰值帧 33'));
 if(ask){
  const observed=await ask('查看该段第34帧的情况。',{action:'frame',frame:34});
  assert.equal(observed.view.evaluation.frame,34);assert.equal(observed.current.frame,33);
  assert.equal(observed.current.evaluation.firstHit.frame,32);
  assert.equal(observed.resolvedFrame.from,32);assert.equal(observed.resolvedFrame.to,34);
  assert.match(await p.locator('#schatlog .dframefacts').last().innerText(),/第 34 帧.*命中/);
  await until('#sout .mcurrent','真值 '+observed.view.evaluation.gt+'，');
 }
 await p.locator('[data-mpick="0"]').first().click();await until('#sout','峰值真值 0');
 await report('mine-all');await shot('contents','#scontents');assert.match(await p.innerText('#sbuilding'),/4 \/ 4/);await until('#sprint','77 / 100');
 await tab('mine');await p.fill('#mbudget','17');await p.fill('#mcap','1');await p.click('#mmine');
 await until('#sout','预算 17');await p.click('#mvalidate');await until('#sout','随机抽样均值');
 const record={scene:'private_demo',t:0,n:0,xyz:[[5,6,7],[2,1,3],[1,1,1]],preds:[[6,6,3],[3,3,3]],confidence:[[.4,.5,.9],[.7,.7,.7]]};
 await p.setInputFiles('#minput',{name:'demo.jsonl',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(record))});
 await until('#sout','自带文件 · 预测复核');await p.waitForSelector('#mcanvas[data-ready]');
 assert.equal(await p.locator('#mvalidate').count(),0);await shot('custom','#sout');
 if(ask){
  const r=await ask('现在自带文件有哪些分歧？',{action:'mine'});
  assert.equal(r.validation,null);assert.ok(!JSON.stringify(r).includes('private_demo'));
 }
 await p.click('#mreturn');await p.selectOption('#sds','semantickitti');await wait();
 await tab('mine');await p.click('#mmine');await p.waitForSelector('#mvalidate:enabled');await p.click('#mvalidate');await until('#sout','95 / 100');
 await shot('kitti','#sout .sblock:nth-child(2)');
 if(pack&&process.env.SCAN_SIGNALS&&!live){
  await p.setInputFiles('#slocal',pack);await until('#sscope','5,976');await wait();
  await tab('response');await until('#sout','稳定恢复');await tab('mine');
  await p.setInputFiles('#mcache',process.env.SCAN_SIGNALS);await p.waitForSelector('#mcanvas[data-ready]');
  await p.click('#mvalidate');await until('#sout','随机抽样均值');
  await shot('waymo','#sout .sblock:nth-child(2)');
  const r=await ask('解释盲选验收结果。',{action:'mine'});
  assert.ok(r.validation.exact<=r.validation.hits&&r.validation.n===100);assert.equal(r.current.scene,undefined);
  if(process.env.SCAN_DIRECT==='1'){
   const expected=await p.innerText('#sout .sblock:nth-child(4)');
   await p.click('#mdirect');
   await p.waitForSelector('#mvalidate:enabled',{timeout:720000});
   await p.click('#mvalidate');await until('#sout','随机抽样均值');
   assert.equal(await p.innerText('#sout .sblock:nth-child(4)'),expected);
   console.log('PASS full-resolution local computation vs optional sidecar');
  }
  await p.click('#smulti');await until('#sout','16,066');await report('multi');await until('#sprint','稳定恢复与行程');
  await p.click('#sclose');await wait();
 }
 assert.deepEqual(errors,[]);console.log('PASS joint replay, recovery, queue, budget, independent validation, exports, privacy');
};
