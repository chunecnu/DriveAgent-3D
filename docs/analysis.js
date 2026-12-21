(() => {
  'use strict';
  const id = x => document.getElementById(x);
  const [dataset, archive, cls, dim] = ['ds','arch','cls','dim'].map(id);
  const fmt = n => n.toLocaleString('en-US');
  const pct = n => n == null ? '—' : (100*n).toFixed(2)+'%';
  const ratio = (n,d) => d ? n/d : null;
  const names = ['0–10 m','10–20 m','20–30 m','30–40 m','40–50 m','50–70 m','≥70 m','前方','左侧','后方','右侧','< −1 m','−1–0 m','0–2 m','≥2 m'];
  const dims = [[0,7],[7,11],[11,15]];
  const description = ['点到雷达的三维距离，左闭右开。','按自车坐标系划分四个 90° 扇区。','点在自车坐标系下的高度，左闭右开。'];
  let db, group=-1, download;
  function options(field,list){
    field.replaceChildren(...list.map(x=>new Option(x.replace(/ · epoch \d+$/,''),x)));
  }
  function measure(mat, k) {
    const gt=mat[k].reduce((a,b)=>a+b,0);
    const tp=mat[k][k], pred=mat.reduce((a,r)=>a+r[k],0);
    const errors=mat[k].map((v,i)=>[v,i]).filter(([v,i])=>i!==k&&v>0).sort((a,b)=>b[0]-a[0]);
    return {gt,tp,fn:gt-tp,fp:pred-tp,iou:ratio(tp,gt+pred-tp),recall:ratio(tp,gt),precision:ratio(tp,pred),errors};
  }
  function selectDataset(){
    const d=db[dataset.value];
    options(archive,Object.keys(d.runs));
    options(cls,d.classes);
    cls.value=d.classes.includes('person')?'person':'pedestrian';
    id('deepLink').href='#workbench/'+({'SemanticKITTI':'audit',nuScenes:'nu',Waymo:'waymoEval'})[dataset.value];
    id('deepLink').textContent=dataset.value==='Waymo'?'配对设备 · 完整评测 →':'完整评测与 Agent →';
    group=-1; draw();
  }
  function draw() {
    const d=db[dataset.value], model=d.runs[archive.value], k=cls.selectedIndex;
    const total=model.h[0].map((row,i)=>row.map((_,j)=>model.h.slice(0,7).reduce((s,m)=>s+m[i][j],0)));
    const [a,b]=dims[dim.selectedIndex];
    const mat=group<0?total:model.h[group];
    const band=group<0?'全部范围':names[group];
    const rows=mat.map((_,i)=>measure(mat,i)), m=rows[k];
    const metrics=rows.map(x=>x.iou).filter(v=>v!=null);
    const mean=metrics.length?metrics.reduce((s,x)=>s+x,0)/metrics.length:null;
    id('numbers').innerHTML=[['范围内 mIoU',pct(mean)],['真值点 · '+cls.value,fmt(m.gt)],['漏分点',fmt(m.fn)],['点级召回率',pct(m.recall)]].map(([x,y])=>'<div><small>'+x+'</small><b>'+y+'</b></div>').join('');
    id('btitle').textContent=cls.value+' · 分组召回率';
    id('bucketRows').replaceChildren();
    for(const i of [-1,...Array.from({length:b-a},(_,j)=>a+j)]){
      const item=measure(i<0?total:model.h[i],k),btn=document.createElement('button');
      btn.setAttribute('aria-pressed',i===group);
      btn.innerHTML=(i<0?'全部范围':names[i])+'<span><i style="width:'+((item.recall||0)*100)+'%"></i></span><strong>'+pct(item.recall)+'</strong>';
      btn.title='正确 '+fmt(item.tp)+' / '+fmt(item.gt)+' 点';
      btn.onclick=()=>{group=i;draw();id('bucketRows').children[i<0?0:i-a+1].focus({preventScroll:true})};
      id('bucketRows').append(btn);
    }
    id('def').textContent=description[dim.selectedIndex]+'“—” 表示分母为零。mIoU 仅纳入并集非空的类别。';
    id('detailName').textContent=band+' · '+cls.value+' 漏分去向';
    const major=m.errors[0];
    const primary=major?fmt(major[0])+' 点被判为 '+d.classes[major[1]]+'，占该类漏分的 '+pct(major[0]/m.fn)+'。':'';
    id('conclusion').textContent=m.gt?('命中 '+fmt(m.tp)+' / '+fmt(m.gt)+' 个真值点，'+(m.fn?'漏分 '+fmt(m.fn)+' 点。其中 '+primary:'无漏分点。')+'另有 '+fmt(m.fp)+' 个其他类别点被预测为 '+cls.value+'。'):'这组没有该类真值点，无法计算召回率。误报 '+fmt(m.fp)+' 点。';
    id('errors').innerHTML=m.errors.slice(0,5).map(([v,j])=>'<div class="line">'+d.classes[j]+'<span><i style="width:'+v/major[0]*100+'%"></i></span><strong>'+fmt(v)+'</strong></div>').join('');
    id('how').textContent=m.fn?'按错误点数降序显示前五类。柱长以本组最大错分类别为基准。':'';
    id('scope').textContent=dataset.value+' · '+archive.value+' · '+fmt(d.frames)+' 帧 · '+band;
    const data=[['类别','真值点','命中','漏分','误报','IoU','精确率','召回率','主要错分','错分点数']];
    rows.forEach((r,j)=>data.push([d.classes[j],r.gt,r.tp,r.fn,r.fp,pct(r.iou),pct(r.precision),pct(r.recall),r.errors.length?d.classes[r.errors[0][1]]:'—',r.errors[0]?.[0]||0]));
    id('classTable').innerHTML='<thead><tr>'+data[0].map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+data.slice(1).map((r,j)=>'<tr class="'+(j===k?'active':'')+'"><td><button>'+r[0]+'</button></td>'+r.slice(1).map(v=>'<td>'+(typeof v==='number'?fmt(v):v)+'</td>').join('')+'</tr>').join('')+'</tbody>';
    id('classTable').querySelectorAll('button').forEach((el,j)=>el.onclick=()=>{cls.selectedIndex=j;draw();id('analysis').scrollIntoView()});
    download=data.map((row,i)=>[...(i?[dataset.value,archive.value,band]:['数据集','模型','分组']),...row].map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
  }
  id('csv').onclick=()=>{
    if(!download)return;
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob(['\ufeff',download],{type:'text/csv;charset=utf-8'}));
    link.download=dataset.value+'-'+archive.value.replace(/[^a-z0-9]+/gi,'-')+'-'+(group+1)+'.csv';
    link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),2000);
  };
  id('printLab').onclick=()=>{document.body.classList.add('printLab');window.print()};
  window.addEventListener('afterprint',()=>document.body.classList.remove('printLab'));
  dataset.onchange=selectDataset;
  dim.onchange=()=>{group=-1;draw()};
  archive.onchange=cls.onchange=draw;
  fetch('badcase/examples/metrics.json').then(res=>{if(!res.ok)throw Error(res.status);return res.json()}).then(data=>{
    db=data;
    options(dataset,Object.keys(db));selectDataset();
  }).catch(()=>{id('numbers').textContent='统计加载失败，请刷新或打开完整工作台。'});
})();
