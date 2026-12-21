(() => {
  'use strict';
  const by = id => document.getElementById('s-'+id);
  const paired = document.body.dataset.paired;
  const base = paired ? '/device/waymo/study/assets/' : 'badcase/examples/quick/';
  const root = by('review');
  const format = n => n.toLocaleString('zh-CN');
  const text = (tag, label, cls) => {
    const e=document.createElement(tag);
    e.textContent=label;
    if (cls) e.className=cls;
    return e;
  };
  const totals = (t, n) => t+' '+format(n);
  const currentCase = () => paired ? [null,paired] : /^#review\/(rider|pedestrian|recovery|approach|crossing|compare|dedup|impact)(?:\/(\d+))?$/.exec(location.hash);
  let serial=0, active, request;
  const mark = (n) => active.data.dataset==='SemanticKITTI'?String(n).padStart(6,'0'):String(n);
  function show(i) {
    const {key,data}=active;
    const frames=data.frames;
    i=Math.max(0,Math.min(frames.length-1,i));
    active.i=i;
    const row=frames[i], num=mark(row.n);
    by('pos').textContent='第 '+num+' 帧';
    by('prev').disabled=i===0;
    by('next').disabled=i===frames.length-1;
    by('target').disabled=row.n===data.focus;
    by('range').max=frames.length-1;
    by('range').value=i;
    const image=by('image'), board=image.parentElement;
    const placeholder=board.querySelector('.s-loading') || text('div','','s-loading');
    if(!placeholder.parentNode)image.after(placeholder);
    placeholder.hidden=false;
    placeholder.textContent='正在加载第 '+num+' 帧的点云…';
    image.hidden=true;
    image.onload=()=>{ image.hidden=false; placeholder.hidden=true; };
    image.onerror=()=>{placeholder.textContent=paired?'图像未加载。请从快捷实例重新打开，检查设备配对。':'图像未加载，切换帧或刷新页面重试。';};
    image.src=base+(key==='compare'?'pedestrian':key)+'-'+row.n+'.png?v='+active.version.slice(0,12);
    by('image').alt=data.scene+' 第 '+num+' 帧原始点云投影';
    by('jump').textContent='提问帧 '+num;
    by('numbers').replaceChildren();
    for(const [name,value] of [['真值点',format(row.gt)],['命中',format(row.hits)],['漏分',format(row.missed)],['召回率',(100*row.hits/row.gt).toFixed(2)+'%']]){
      const box=text('div','');
      box.append(text('small',name),text('strong',value));
      by('numbers').append(box);
    }
    by('to').textContent=Object.entries(row.errors).map(([k,n])=>totals(k,n)+' 点').join('　')||'该帧实例点全部命中';
    by('detail').replaceChildren();
    if(row.comparison){
      const table=document.createElement('table');
      const head=table.insertRow();
      for(const h of ['预测归档','命中','人造物','植被']) head.append(text('th',h));
      row.comparison.forEach((vs,j)=>{
        const r=table.insertRow();
        for(const val of [data.comparison_order[j].split(' · epoch')[0],...vs]) r.insertCell().textContent=val;
      });
      by('detail').append(table);
    } else if(row.distance!=null){
      const parts=['水平距离 '+row.distance.toFixed(2)+' m'];
      if(row.speed!=null) parts.push('目标速度 '+row.speed.toFixed(2)+' m/s');
      if(row.closing!=null) parts.push('接近速度 '+row.closing.toFixed(2)+' m/s');
      by('detail').textContent=parts.join('　');
    } else by('detail').textContent='第 '+data.event.first+'–'+data.event.last+' 帧　·　当前帧前方带错点 '+row.corridor;
  }

  function post(label,body,cls){
    const e=text('div','',cls);
    e.append(text('small',label),text('div',body));
    const feed=by('feed');
    feed.append(e);
    feed.scrollTop=feed.scrollHeight;
    return e;
  }

  function action(key,q){
    const a=active, d=a.data;
    if ((key==='impact'||key==='dedup'||key==='waymo-truck') && q===d.questions[1]) {
      show(d.frames.findIndex(r=>r.n===d.focus));
      return '已定位 '+d.scene+' · '+mark(d.focus);
    }
    if (d.report && q===d.questions[2]) {
      const link=by('report');
      link.classList.add('s-ready');
      link.focus();
      return '归档 PDF 已就绪，点击「下载报告」';
    }
    return '';
  }

  async function ask(e){
    e.preventDefault();
    const a=active, q=by('question').value.trim();
    if(!q||!a||request)return;
    const result=action(a.key,q);
    const frame=a.data.frames[a.i].n, stamp=mark(frame);
    const turns=[...a.turns,{n:frame,q}].slice(-5);
    by('question').value='';
    post('你 · '+stamp,q,'s-self');
    const pending=post('GPT-6.3 · '+stamp,(result?result+'。':'')+'正在核对本帧证据…','s-answer');
    const info=pending.lastChild;
    by('send').disabled=true;
    const abort=new AbortController();
    request=abort;
    const timeout=setTimeout(()=>abort.abort(),85000);
    const wait=setTimeout(()=>{info.textContent='正在分析 '+stamp+' 帧和相邻观测，请稍候…';},5000);
    try{
      const url=paired ? '/device/waymo/study/question' : new URL('study/question',await window.studyEndpoint());
      const res=await fetch(url,{
        method:'POST',mode:'cors',credentials:paired?'same-origin':'omit',redirect:'error',
        referrerPolicy:paired?'strict-origin':'no-referrer',
        headers:{'Content-Type':'application/json'},signal:abort.signal,
        body:JSON.stringify({key:a.key,version:a.version,turns})
      });
      if(res.status===400)throw Error('version');
      if(res.status===429)throw Error('busy');
      if(!res.ok)throw Error('unavailable');
      const data=await res.json();
      if(data.frame!==frame||a.data.scene!==data.scene||data.model!=='gpt-6.3-astra'||!data.answer)throw Error('mismatch');
      if(active!==a)return;
      a.turns=turns;
      info.textContent=(result?result+'。\n':'')+data.answer;
      pending.dataset.verified=data.model;
    } catch(err){
      if(active!==a)return;
      if(!paired && err.name==='TypeError') window.studyEndpoint(true);
      pending.classList.add('s-failed');
      pending.firstChild.textContent='本轮未收到完整回复 · '+stamp;
      info.textContent=(result?result+'。\n':'')+(err.message==='version'?'归档已更新，请刷新页面。':
        err.message==='busy'?'正在处理其他请求，请稍后重试。':
        paired?'连接已中断。请从快捷实例重新打开，检查设备配对。':'实时连接暂不可用。下方保留了问题，仍可切帧核对数据。');
      if(!by('question').value) by('question').value=q;
    }finally{
      clearTimeout(wait);clearTimeout(timeout);
      if(active===a) {
        request=null;
        by('send').disabled=false;
        pending.scrollIntoView({block:'nearest'});
      }
    }
  }
  async function open(){
    if(location.hash==='#examples')return;
    const match=currentCase(), id=++serial;
    request?.abort();
    request=active=null;
    root.hidden=!match;
    document.body.classList.toggle('study-open',!!match);
    if(!match)return;
    if(!paired){stop(); document.getElementById('v').pause();}
    const key=match[1];
    if(!paired) window.studyEndpoint();
    by('body').hidden=true;
    by('title').textContent='正在载入归档…';
    by('full').href=paired?'/?dataset=waymo&task=audit&example='+key:'#workbench/'+(['rider','dedup','recovery'].includes(key)?'audit':'nu')+'/'+(key==='compare'?'pedestrian':key);
    window.scrollTo({top:0,behavior:'instant'});
    try{
      const res=await fetch(base+key+'.json?v=2');
      if(!res.ok)throw Error();
      const bytes=await res.arrayBuffer();
      const version=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(n=>n.toString(16).padStart(2,'0')).join('');
      const data=JSON.parse(new TextDecoder().decode(bytes));
      if(serial!==id)return;
      active={key,data,version,turns:[]};
      by('title').textContent=data.title;
      by('scope').textContent=[data.dataset,data.scene,data.category,data.model?.split(' · epoch')[0]||'五组预测'].join('  /  ');
      by('feed').replaceChildren();
      by('question').value='';
      by('send').disabled=false;
      by('report').hidden=!data.report;
      by('report').classList.remove('s-ready');
      if(data.report)by('report').href=base+data.report;
      by('prompts').replaceChildren();
      data.questions.forEach((q,i)=>{
        const b=text('button',q);
        b.type='button';
        b.onclick=()=>{by('question').value=q;by('question').focus();};
        by('prompts').append(b);
      });
      by('caption').textContent=key==='dedup'?format(data.summary.cases)+' 条诊断 → '+data.summary.events+' 个事件 · 已定位第一例':
        key==='waymo-truck'?'疑似持续失效 · 代表帧与整段分别核对':
        key==='impact'?format(data.summary.total.events)+' 段低召回 → '+data.summary.sustained.events+' 段持续失效 · 专题 1':
        key==='compare'?'图与指标为 LitePT-S RangeProto · 下表对照五组预测':'原始点云投影 · 仅高亮当前实例';
      by('legend').textContent=data.report?'绿色 命中　黄色 参与者间错分　红色 错入环境':'绿色 命中　红色 漏分　橙圈 目标位置';
      const index=data.frames.findIndex(r=>r.n===Number(match[2]));
      show(index<0?data.frames.findIndex(r=>r.n===data.focus):index);
      by('body').hidden=false;
    }catch{
      if(serial===id)by('title').textContent='未加载到归档，请刷新或打开完整工作台。';
    }
  }
  by('range').oninput=e=>show(+e.target.value);
  by('prev').onclick=()=>show(active.i-1);
  by('next').onclick=()=>show(active.i+1);
  by('target').onclick=()=>show(active.data.frames.findIndex(r=>r.n===active.data.focus));
  by('form').onsubmit=ask;
  by('question').onkeydown=e=>{
    if(e.key==='Enter' && !e.isComposing && !e.shiftKey)ask(e);
  };
  window.addEventListener('hashchange',open);
  open();
})();
