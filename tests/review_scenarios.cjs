const assert=require('node:assert/strict');
module.exports=async({p,base,wait,waitForCloud,report,pack,live,snap,errors,download,out})=>{
 const tab=key=>p.click('[data-sview="'+key+'"]');
 const until=async(selector,word)=>p.waitForFunction(([s,v])=>document.querySelector(s)?.innerText.includes(v),[selector,word]);
 await p.goto(base+'#scan/nuscenes');await wait();await tab('road');
 await until('#sout','9,561');await snap('routes');
 await p.selectOption('#rwidth','1.5');await p.click('#rapply');await p.waitForSelector('#rwidth');await until('#sout','1.5 m');
 await p.selectOption('#rwidth','2');await p.click('#rapply');await p.waitForSelector('#rwidth');await until('#sout','各取 2 m');
 await p.click('#rreverse');await p.waitForSelector('[data-queue="ghost"]');await p.click('[data-queue="ghost"]');await waitForCloud();
 await tab('road');
 await p.click('summary:has-text("指定场景")');
 await p.click('[data-anchor*="0914"]');await until('#sdetail','194');await waitForCloud();console.log('0914',(await p.innerText('#sdetail')).slice(0,240));
 await snap('path-proof');
 if(!live){
  const ask=await require('./agent_replay.cjs')(p,'scan');
  const v=await ask('上一帧还在路径里吗？',{action:'frame',relative:-1});
  assert.deepEqual(v.resolvedFrame,{from:33,to:32,relative:-1,executed:true});
  assert.match(await p.locator('#schatlog .dframefacts').last().innerText(),/487 \/ 487/);
  assert.equal(v.current.frame,32);assert.equal(v.projection.anchor,29);
  assert.equal(v.projection.inside,false);assert.equal(v.projection.offset.toFixed(3),'2.047');
  const w=await ask('再回到第33帧',{action:'frame',frame:33});
  assert.equal(w.current.tp,194);assert.equal(w.current.gt,194);assert.equal(w.projection.inside,true);
 }
 await p.click('#sprev');await until('#sdetail','2.047');
 await tab('road');await p.click('summary:has-text("指定场景")');await p.click('[data-anchor*="0931"]');await until('#sdetail','8.29');
 await tab('boundary');await p.waitForSelector('[data-queue="added"]');await p.click('[data-queue="added"]');await p.waitForSelector('#spoints');await waitForCloud();
 await p.fill('#suid','c496b263');await p.click('#sfindid');await until('#sdetail','0.999746');await snap('new-proof');await report('scope');
 await p.click('#sreset');await wait();await tab('boundary');await p.click('[data-brange="14"]');await until('#rcell','1,180');await snap('boundary',true);
 await p.fill('#rcut','20');await p.click('#rapply2');await p.waitForSelector('#rcut');assert.equal(await p.inputValue('#rcut'),'20');
 await p.click('[data-brange="14"]');await p.click('[data-bcase="14"]');await p.waitForSelector('#slist');
 if(pack&&!live){
  await p.goto(base+'#scan/waymo-play');await until('#sout','直接回放点云');await p.setInputFiles('#slocal',pack);
  await until('#rpStatus','完整点云');await snap('waymo-player');await p.selectOption('#rpMode','changed');
  const ask=await require('./agent_replay.cjs')(p,'scan');
  const ev=await ask('全帧这一类的表现如何',{action:'frame'});
  assert.equal(ev.dataset,'waymo');assert.equal(ev.current.uid,undefined);assert.equal(ev.case.scene,undefined);
  assert.ok(!JSON.stringify(ev).includes('segment-'));
  await p.selectOption('#rpScene',{index:1});await until('#rpStatus','完整点云');await p.click('#rpPlay');await p.waitForTimeout(1550);
  await p.click('#rpPlay');await until('#rpStatus','完整点云');assert.ok(+await p.inputValue('#rpSlider')>1);
  await p.click('#sscenes');await p.click('#snone');for(let i=0;i<2;i++)await p.locator('[name=scene]').nth(i).check();
  await p.fill('#sqlo','0');await p.fill('#sqhi','2');await p.click('#sfilters .dprimary');
  await until('#rpStatus','1 / 6');await p.selectOption('#rpRate','4');await p.click('#rpPlay');await until('#rpStatus','6 / 6');
  await p.click('#rpPrev');await until('#rpStatus','5 / 6');await tab('road');await p.click('#rreverse');await p.waitForSelector('[data-queue="ghost"]');
  await p.click('#sclose');await wait();
 }
 assert.deepEqual(errors,[]);console.log('PASS road, anchor, gate, coverage and playback');
};
