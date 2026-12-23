const assert=require('node:assert/strict');
// Only intercept the plan/answer transport. Both calculation workers, the archive
// reads, drive-through UI and the context serialized for each question are real.
module.exports=async function replayAgent(p,namespace){
 let tool,answer,context;
 const joint=namespace==='joint',send=joint?'#jsend':'#ssend',log=joint?'#jlog':'#schatlog';
 await p.route('**/agent',async route=>{
  const req=route.request().postDataJSON();
  const res={model:'gpt-6.3-astra'};
  if(req.phase==='plan')res.plan=tool;
  else{answer=req;res.text='OK'}
  await route.fulfill({status:200,json:res,headers:{'access-control-allow-origin':'*'}});
 });
 return async (question,plan)=>{
  answer=null;tool=plan;
  await p.fill(joint?'#jprompt':'#squestion',question);
  await p.click(send);
  await p.waitForSelector(send+':enabled');
  assert.ok(answer,(await p.innerText(log)).slice(-270));
  assert.equal(answer.workspace,namespace);
  assert.ok(answer.evidence.length<=19500);
  assert.ok(answer.context.length<=3800);
  context=JSON.parse(answer.context);
  console.log('Checked tool request',namespace,question,context.current,answer.evidence.length);
  return JSON.parse(answer.evidence);
 };
};
