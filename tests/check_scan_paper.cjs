const assert=require('node:assert/strict');

// Check self-contained HTML at the A4 content width used by review.css.
// Relative screen layouts can conceal overflows until a report is printed.
module.exports=async function checkPaper(browser,filename){
 const p=await browser.newPage({viewport:{width:695,height:1006}});
 try{
  await p.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort());
  await p.emulateMedia({media:'print'});
  await p.goto(require('node:url').pathToFileURL(filename).href);
  const result=await p.evaluate(async()=>{
   const paper=document.querySelector('#sprint,#jpaper');
   await Promise.all([...paper.querySelectorAll('img')].map(i=>i.decode()));
   const spills=[...paper.querySelectorAll('td,th')].filter(td=>td.scrollWidth>td.clientWidth+2).map(td=>td.innerText.slice(0,24));
   const anchors=[...paper.querySelectorAll('a')].filter(a=>!paper.querySelector(a.getAttribute('href')));
   return {spills,broken:anchors.length,chapters:paper.querySelectorAll('.schapter').length};
  });
  assert.deepEqual(result.spills,[]);assert.equal(result.broken,0);assert.ok(result.chapters>=3);
 }finally{await p.close()}
};
