// Run with NODE_PATH set to Playwright's directory. No GPT charges.
const {chromium}=require('playwright'),http=require('node:http'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const live=process.argv.includes('--public'),out=process.env.SCAN_OUT||'/tmp/scan-check',pack=process.env.SCAN_PACK;
fs.mkdirSync(out,{recursive:true});
const server=http.createServer((req,res)=>{
 const file=path.resolve('docs',new URL(req.url,'http://localhost').pathname.slice(1)||'index.html');
 if(!file.startsWith(path.resolve('docs')+'/')||!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404).end();return}
 res.setHeader('Content-Type',({'.js':'application/javascript','.html':'text/html','.css':'text/css','.json':'application/json'})[path.extname(file)]||'application/octet-stream');
 fs.createReadStream(file).pipe(res);
});
async function test(){
 if(!live)await new Promise(r=>server.listen(0,'127.0.0.1',r));
 const base=live?'https://chunecnu.github.io/DriveAgent-3D/':'http://127.0.0.1:'+server.address().port+'/';
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--disable-dev-shm-usage','--disable-extensions']});
 const p=await browser.newPage({viewport:{width:1520,height:940},locale:'zh-CN',acceptDownloads:true});
 p.setDefaultTimeout(live?80000:26000);
 const errors=[];
 p.on('pageerror',e=>{errors.push(e.message);console.log('JS Error',e.stack?.slice(0,380))});
 p.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,190))});
 await p.context().route('**/*',r=>r.request().method()==='GET'&&(r.request().url().startsWith(base)||live&&r.request().url().startsWith('https://driveagent-lidar.driveagent-3d.workers.dev/'))?r.continue():r.abort());
 const wait=async()=>{await p.waitForFunction(()=>document.querySelector('#scontrols:enabled')&&(document.querySelector('#sout .skpis')||document.querySelector('#sstatus:not([hidden])')));console.log((await p.innerText('#sscope')),(await p.innerText('#sstatus')),(await p.innerText('#sout')).slice(0,165))};
 const snap=async(n,full=false)=>{await p.waitForTimeout(240);await p.screenshot({path:out+'/'+n+'.png',fullPage:full})};
 const waitForCloud=async(full=false)=>{
  await p.waitForFunction(()=>document.querySelector('#squality')?.innerText!=='读取点云…'&&!!document.querySelector('#squality'));
  const quality=await p.innerText('#squality');
  console.log('rendered',quality);
  const counts=quality.match(/^(完整|预览) · ([\d,]+) \/ ([\d,]+) 点/);
  assert.ok(counts,quality);
  if(full||counts[1]==='完整')assert.equal(counts[2],counts[3]);
  if(full)assert.equal(counts[1],'完整');
 };
 const download=async(sel,n)=>{
  const pr=p.waitForEvent('download');await p.click(sel);const d=await pr;await d.saveAs(out+'/'+n);
  if(n.endsWith('.html'))await require('./check_scan_paper.cjs')(browser,out+'/'+n);
  console.log(n,fs.statSync(out+'/'+n).size);
 };
 async function report(name){
  await p.click('#sreport');await p.waitForSelector('#shtml:enabled');
  console.log('report',await p.innerText('#sbuilding'));
  await download('#shtml',name+'.html');
  await p.pdf({path:out+'/'+name+'.pdf',format:'A4',printBackground:true,preferCSSPageSize:true});
  await snap(name);
 }
 try{
  if(process.argv.includes('--advanced'))return await require('./advanced_scenarios.cjs')({p,base,live,wait,snap,errors,download,out,pack,report});
  if(process.argv.includes('--joint'))return await require('./joint_scenarios.cjs')({p,base,live,snap,errors,download,out});
  if(process.argv.includes('--review'))return await require('./review_scenarios.cjs')({p,base,wait,waitForCloud,report,pack,live,snap,errors,download,out});
  await p.goto(base+'#scan');await wait();await snap('main');assert.match(await p.innerText('#sout'),/12,596/);
  await p.selectOption('#sclass','6');await wait();assert.match(await p.innerText('#sout'),/2,937/);
  await p.click('[data-sview="sampling"]');await p.waitForSelector('.scurve');await snap('single-sampling',true);
  await p.click('[data-cell="14"]');await p.waitForSelector('#slist');
  await p.click('#sreset');await wait();await p.selectOption('#sclass','6');await wait();
  await p.click('[data-queue="common"]');await p.waitForSelector('#spoints');await waitForCloud();
  await snap('common');console.log('queue', (await p.innerText('#sdetail')).slice(0,160));
  await p.click('#snext');await p.waitForSelector('#spoints');await download('[data-save="csv"]','events.csv');
  await report('nu');
  await p.click('#smulti');await wait();await snap('pair',true);
  await p.selectOption('#scommon','truck');await p.waitForSelector('.scurve');assert.match(await p.innerText('#sout'),/卡车/);
  await p.selectOption('#scommon','pedestrian');
  if(pack&&!live){
   await p.setInputFiles('#slocal',pack);
   await p.waitForFunction(()=>document.querySelector('#sout')?.innerText.includes('16,066')||document.querySelector('#sstatus')?.innerText.includes('不完整'));
   await wait();await snap('three',true);await report('three-report');await download('[data-save="compare"]','three.json');
   await p.click('[data-sview="overview"]');
   await p.click('[data-drill="2"][data-bin="14"]');await p.waitForSelector('#slist');
   await snap('detail');console.log('drill',await p.innerText('#sstatus'),(await p.innerText('#sdetail')).slice(0,180));
   await p.click('#sreset');await wait();assert.match(await p.innerText('#sout'),/10,208/);
   await p.click('[data-queue="sustained"]');await p.waitForSelector('#spoints');
   await waitForCloud(true);
   await snap('way');await report('waymo-report');await p.click('#sclose');await wait();
   assert.ok(!(await p.innerText('#sout')).includes('segment-'));
  }
  await p.click('#ssingle');await wait();await p.selectOption('#sds','semantickitti');await wait();
  await p.click('#sscenes');await p.fill('#sqlo','100');await p.fill('#sqhi','500');await p.click('#sfilters .dprimary');await wait();
  assert.match(await p.innerText('#snav'),/401/);await snap('subset');
  await p.click('[data-sview="temporal"]');await snap('temporal',true);
  await p.click('[data-sview="slices"]');await snap('slices',true);
  await p.click('[data-do=theme]');await snap('dark');
  await p.goto(base+'#review/compare');await p.waitForSelector('#trace:visible');
  await p.waitForFunction(()=>document.querySelector('#trace').innerText.includes('13'));
  assert.match(await p.innerText('#results'),/109/);
  await p.goto(base+'#review/rider');await p.waitForFunction(()=>document.querySelector('#trace').innerText.includes('683'));
  assert.deepEqual(errors,[]);console.log('PASS');
 }catch(e){console.log('last',(await p.innerText('body')).slice(0,1100));await snap('error');throw e}
 finally{await browser.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
