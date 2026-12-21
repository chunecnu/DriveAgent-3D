(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const origin = 'https://emcee-keep-kennel.ngrok-free.dev/';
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
  const go=()=> {
    const key=location.hash.slice(1).split('/')[1];
    const active=/^#workbench(?:\/|$)/.test(location.hash);
    document.body.classList.toggle('inApp',active);
    desk.hidden=!active;
    if (!active) return;
    stop();
    byId('v').pause();
    pick.value=Object.hasOwn(tasks,key)?key:'audit';
    const [,ds,task,extra='']=tasks[pick.value];
    const target=origin+'?dataset='+ds+'&task='+task+extra;
    byId('openAlone').href=target;
    byId('helpText').textContent=ds==='waymo'?'已配对请点「独立打开」。免登录统计见结果分析。':'首次访问请点 Visit Site · 连接异常可独立打开';
    if(frame.src!==target)frame.src=target;
  };
  pick.onchange=()=>location.hash='workbench/'+pick.value;
  byId('again').onclick=()=>{frame.src=byId('openAlone').href};
  window.addEventListener('hashchange',go);
  go();
})();
