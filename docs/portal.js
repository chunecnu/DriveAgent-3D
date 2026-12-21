(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const primary = 'https://emcee-keep-kennel.ngrok-free.dev/';
  // Use only the verified temporary HTTPS relay during the interview window.
  const temporary = 'https://1383368d6dbe9e.app.lhr.life/';
  const until = Date.parse('2026-12-23T00:00:00+08:00');
  const origin = Date.now()<until ? temporary : primary;
  window.studyEndpoint = () => Date.now()<until ? temporary : primary;
  const tasks = {
    audit: ['SemanticKITTI · 分割评测','semantickitti','audit'],
    sk: ['SemanticKITTI · 语义分割','semantickitti','segmentation'],
    nu: ['nuScenes · 分割评测','nuscenes','audit'],
    seg: ['nuScenes · 语义分割','nuscenes','segmentation'],
    fusion: ['nuScenes · 联合感知','nuscenes','fusion'],
    joint: ['nuScenes · LitePT-S DetSeg','nuscenes','fusion','&fusion_model=litept-detseg'],
    boxes: ['nuScenes · 双模型检测','nuscenes','detection','&detectors=CenterPoint,BEVFusion'],
    track: ['nuScenes · 单目标跟踪','nuscenes','tracking'],
    occ: ['nuScenes · OCC','nuscenes','occupancy'],
    future: ['nuScenes · 4D 占用预测','nuscenes','forecast'],
    qa: ['nuScenes · 场景问答','nuscenes','qa','&box_source=annotation'],
    waymo: ['Waymo · 配对回放','waymo','segmentation'],
    waymoEval: ['Waymo · 配对评测','waymo','audit']
  };
  const desk=byId('desk'),frame=byId('workPage'),pick=byId('pickTask');
  for(const [key,[name]] of Object.entries(tasks))pick.add(new Option(name,key));

  const dialog = byId('exampleDialog');
  const directory = 'badcase/examples/quick/';
  const urlFor = (key, example) => {
    const [,ds,task,extra=''] = tasks[key];
    const suffix = example && /^[a-z-]+$/.test(example) ? '&example='+example : '';
    return origin+'?dataset='+ds+'&task='+task+extra+suffix;
  };
  const labels = {motion:'动态目标', events:'事件归并', impact:'错分影响', compare:'跨模型复核'};
  const element = (tag, text) => {
    const el = document.createElement(tag);
    el.textContent = text;
    return el;
  };
  function caseCard(row) {
    const a = document.createElement('a');
    a.href = row.href || '#review/'+row.key;
    if (row.tab==='motion'||row.tab==='compare') {
      const img = new Image();
      img.alt = '';
      img.src = row.image || directory+row.key+'.webp';
      a.append(img);
    } else {
      // Schematic icons for aggregate queries. Numbers come from the archive.
      const lines = row.tab==='events'
        ? '<path d="M15 18h32m-17 11h33M16 40h22m10 0h26m-8-22h19" stroke="#91a9b4"/><path d="M15 56h48m10 0h12" stroke="#5fd5b3"/>'
        : '<path d="M16 18h69M16 31h53M16 44h36M16 57h18" stroke="#8eaab4"/><path d="M16 18h69" stroke="#f5a378"/>';
      a.innerHTML = '<svg aria-hidden="true" viewBox="0 0 100 73" stroke-width="6" stroke-linecap="round">'+lines+'</svg>';
    }
    const body = document.createElement('span');
    body.append(element('small',row.dataset+' · '+labels[row.tab]),element('b',row.title),row.caption);
    a.append(body);
    return a;
  }
  const routes = new Map();
  let loaded = false;
  async function loadExamples() {
    if (loaded) return;
    loaded = true;
    try {
      const res = await fetch(directory+'catalog.json?v=1');
      if (!res.ok) throw Error('catalog unavailable');
      const entries = await res.json();
      const cards = [], paired = [];
      for (const row of entries) {
        if (!Object.hasOwn(tasks,row.route) || !/^[a-z-]+$/.test(row.key)) continue;
        routes.set(row.key,row.route);
        if (row.route==='waymoEval') {
          const a = element('a',row.title+' ↗');
          a.target='_blank';
          a.rel='noopener noreferrer';
          a.href=urlFor(row.route,row.key);
          paired.push(a);
        } else {
          cards.push(caseCard(row));
        }
      }
      cards.push(caseCard({href:'#case',tab:'compare',dataset:'nuScenes',
        image:'badcase/scene/f20.webp',title:'五组预测都漏掉了这名行人吗？',
        caption:'逐帧对照 · 8.35 秒全漏与第 27 帧恢复'}));
      byId('exampleCards').replaceChildren(...cards);
      byId('pairedExamples').append(...paired);
    } catch {
      loaded=false; // Keep the direct links usable if a static asset cannot be fetched.
    }
  }
  function showExamples() {
    if (!dialog.open) dialog.showModal();
    dialog.querySelector('.example-scroll').scrollTop=0;
    loadExamples();
  }
  for (const button of document.querySelectorAll('.examples-link')) {
    button.onclick = e => { e.preventDefault();showExamples(); };
  }
  byId('closeExamples').onclick=()=>dialog.close();
  dialog.onclose=()=>{
    if (location.hash==='#examples') history.replaceState(null,'','#top');
  };
  dialog.onclick=e=>{
    const link=e.target.closest('a');
    if (link) {
      if (!link.target && link.hash===location.hash && !desk.hidden) {
        e.preventDefault();
        frame.src=byId('openAlone').href;
      }
      dialog.close();
    } else if (e.target===dialog) {
      const box=dialog.getBoundingClientRect();
      if (e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom) dialog.close();
    }
  };

  function selectTask(key,example) {
    pick.value=Object.hasOwn(tasks,key)?key:'audit';
    byId('helpText').textContent=tasks[pick.value][1]==='waymo'
      ? '已配对请点「独立打开」。免登录统计见结果分析。'
      : '网络慢时请用「快捷实例」直接查看点云与实时问答';
    return byId('openAlone').href=urlFor(pick.value,example);
  }
  const go=()=> {
    if (location.hash==='#examples') return showExamples();
    if (dialog.open) dialog.close();
    const active=/^#workbench(?:\/|$)/.test(location.hash);
    document.body.classList.toggle('inApp',active);
    desk.hidden=!active;
    if (!active) {
      if(location.hash.startsWith('#review/')) frame.removeAttribute('src');
      return;
    }
    stop();
    byId('v').pause();
    const [,key,example]=location.hash.slice(1).split('/');
    const previous=byId('openAlone').href;
    const target=selectTask(key,example);
    if (!frame.hasAttribute('src') || previous!==target || example) frame.src=target;
  };
  // Keep shared links and retry in sync with shortcuts opened inside the Agent.
  window.addEventListener('message',async e=>{
    if (e.source!==frame.contentWindow || e.origin!==new URL(origin).origin ||
        e.data?.type!=='driveagent:example' || desk.hidden) return;
    const previous=location.hash;
    await loadExamples();
    const key=routes.get(e.data.key);
    if (!key || previous!==location.hash) return;
    selectTask(key,e.data.key);
    history.replaceState(null,'','#workbench/'+key+'/'+e.data.key);
  });
  pick.onchange=()=>location.hash='workbench/'+pick.value;
  byId('again').onclick=()=>{frame.src=byId('openAlone').href};
  window.addEventListener('hashchange',go);
  go();
})();
