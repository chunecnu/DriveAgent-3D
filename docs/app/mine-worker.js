import {cached} from './archive.js?v=122306';
import {rank,reveal,checkFrame} from './mine-core.js?v=122453';
import {columns,compileMining} from './mine-features.js';
import {cacheFile,importPredictions} from './mine-input.js';
export function mining(a,run,pack){
 let signal,own,ranking,mi,validated=false;
 return async function handle(p,notify){
  if(p.kind==='validate'){
   if(!ranking||own)throw Error('此清单无可用真值。');
   const result=reveal(ranking,a);
   validated=true;
   return result;
  }
  if(p.kind==='mineFrame'){
   const row=ranking.at(p.index,p.n);
   // The selected frame can be neither the peak nor the first positive.
   if(validated&&!own){
    const w=ranking.selected[p.index];
    row.evaluation=checkFrame(a,w.a+p.n-w.first,w.peak.c);
   }
   return row;
  }
  if(p.kind==='candidate'){
   const w=ranking?.selected[p.index],f=w&&w.a+p.n-w.first;
   if(!w||!Number.isInteger(f)||f<w.a||f>w.b)throw Error('超出候选片段');
   const d=own?await own.cloud(f):pack?.geometry?columns(await pack.part(String(f),true),0,a.m.models.length):null;
   return {f,mi,raw:(own?.frames||a.frames)[f][3],...d};
  }
  const external=p.file?await importPredictions(p.file,a.m,notify):p.reuse?own:null;
  if(p.reuse&&!external)throw Error('请重新选择自带预测。');
  const m=external?.meta||a.m,frames=external?.frames||a.frames;
  const ids=external?frames.map((_,i)=>i):run.ids;
  const classes=run.summary.scope.categories.map(c=>m.names.indexOf(c));
  const cats=classes.length===m.names.length?m.actors:classes;
  let data=external?.signals,aux=null;
  if(!external){
   if(pack){
    if(p.cache)data=await cacheFile(p.cache);
    else if(signal&&!p.direct)data=signal;
    else{
     if(!pack.geometry||!p.direct)throw Error('请导入配套 .damine 特征，或使用 3D 归档点击「本机逐帧计算」。');
     data=await compileMining(m,frames,async f=>columns(await pack.part(String(f),true),0,m.models.length),notify);
    }
   }else{
    notify('校验完整预测特征…',38);
    data=await cached('../archive/'+a.ds+'/signals.dap');
    if(a.ds==='nuscenes')aux=await cached('../archive/nuscenes/track-signals.dap');
   }
  }
  const model=external?p.file?0:p.modelIndex??mi:a.mi;
  if(!Number.isInteger(model)||!m.models[model])throw Error('预测模型序号无效。');
  const result=rank(m,frames,ids,cats,model,data,aux,p);
  if(pack&&!external)signal=data;
  own=external;ranking=result;mi=model;validated=false;
  return {...result.info,external:!!external,mi,local:!!(external||pack),geometry:!!(external||!pack||pack.geometry)};
 };
}
