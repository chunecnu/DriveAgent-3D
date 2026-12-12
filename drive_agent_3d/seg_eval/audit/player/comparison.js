'use strict';
// m is the native scan order, three bytes per point: annotated class, prediction, view status.
// Status is relative to the selected case (or a retest). Equality is always computed from labels.
function compareLabels(m, k, whole) {
  const matrix=new Uint32Array(k*k), status=new Uint32Array(5);
  const from=new Uint32Array(k), to=new Uint32Array(k), hits=new Uint32Array(k);
  let valid=0, correct=0, ignored=0;
  for(let i=0;i<m.length;i+=3){
    const a=m[i], b=m[i+1], flag=m[i+2];
    status[flag]++;
    if(!whole && !flag)continue;
    if(a===255){ignored++;continue;}
    if(a>=k || b>=k)throw Error("Point class is outside the dataset taxonomy");
    valid++;from[a]++;to[b]++;
    if(a===b){correct++;hits[a]++;}
    else matrix[a*k+b]++;
  }
  const pairs=[], classes=[];
  let sum=0;
  for(let a=0;a<k;a++){
    const union=from[a]+to[a]-hits[a];
    if(!union)continue;
    const iou=hits[a]/union;
    classes.push({a,gt:from[a],pred:to[a],tp:hits[a],fn:from[a]-hits[a],fp:to[a]-hits[a],iou});
    sum+=iou;
    for(let b=0;b<k;b++)if(matrix[a*k+b])pairs.push({a,b,n:matrix[a*k+b]});
  }
  pairs.sort((x,y)=>y.n-x.n);
  classes.sort((x,y)=>y.fn+y.fp-x.fn-x.fp||x.a-y.a);
  return {pairs,classes,correct,valid,ignored,wrong:valid-correct,status,
    acc:valid?correct/valid:null,miou:classes.length?sum/classes.length:null};
}

function matches(m,i,filter,whole){
  if(!whole && !m[i+2])return false;
  if(filter.type==='status')return m[i+2]===filter.a;
  if(filter.type==='class')return m[i]!==255 && (m[i]===filter.a||m[i+1]===filter.a);
  return m[i]===filter.a && m[i+1]===filter.b;
}

const evidence=(()=>{
  const number=n=>n.toLocaleString('en-US');
  const percent=n=>n==null?'—':(n*100).toFixed(2)+'%';
  const node=(tag,text,cls)=>{
    const e=document.createElement(tag);
    if(text!=null)e.textContent=text;
    if(cls)e.className=cls;
    return e;
  };
  function name(a,both=true){
    const el=node('span',null,'name');
    const dot=node('i');
    dot.style.background=args.palette[a]?'rgb('+args.palette[a]+')':'#7c8791';
    el.append(dot);
    if(a===255)el.append(tr('忽略','Ignored'));
    else {
      el.title=args.names[a];
      el.append(args.en?args.names[a]:args.chinese[a]);
      if(both && !args.en)el.append(node('small',args.names[a]));
    }
    return el;
  }
  function transition(a,b,both=true){
    return [node('small',tr('原始标注','GT')),name(a,both),node('span','→','arrow'),
      node('small',tr('模型预测','Prediction')),name(b,both)];
  }
  function stat(label,value){
    const cell=node('span',label,'stat');
    cell.append(node('b',value));
    return cell;
  }
  function active(item){
    return filter && filter.type===item.type && item.a===filter.a && item.b===filter.b;
  }
  function select(item){
    filter=!item||active(item)?null:item;
    pin=null;hideTip();focusOnFilter();
  }
  function legend(stats){
    const list=whole()?[
      [3,tr('正确','Correct'),args.colors[3]],
      [1,tr('错误','Wrong'),args.colors[1]],
      [0,tr('忽略','Ignored'),args.colors[0]]
    ]:args.legend.map(([word,color],i)=>[args.retest?[1,3,4][i]:i+1,word,color]);
    // A slice contains only misses. A missing hit mask does not mean zero hits.
    const visible=whole()||args.retest ? list : list.filter(([a])=>{
      if(args.caseType==='object')return a===1||a===3;
      if(args.caseType==='pair')return a===4;
      return a===(['fp','cell'].includes(args.caseType)?2:1);
    });
    $('legend').replaceChildren(...visible.map(([a,label,color])=>{
      const chip=node('button'),dot=node('i');
      dot.style.background=Array.isArray(color)?'rgb('+color+')':color;
      chip.append(dot,label+' '+number(stats.status[a]));
      chip.disabled=!stats.status[a]&&!active({type:'status',a});
      chip.title=tr('点击只突出此类点','Isolate this group');
      chip.setAttribute('aria-pressed',!!active({type:'status',a}));
      chip.onclick=()=>select({type:'status',a});
      return chip;
    }));
    return visible;
  }
  function details(stats){
    const host=$('detail');
    host.hidden=!detail;
    $('pairs').setAttribute('aria-expanded',detail==='pairs');
    $('classes').setAttribute('aria-expanded',detail==='classes');
    if(!detail)return;
    const pair=detail==='pairs';
    const headers=pair?[tr('原始标注','Ground truth'),tr('模型预测','Prediction'),tr('错误点','Errors'),tr('占错误点','Of errors')]:
      [tr('类别','Class'),tr('标注点','GT'),tr('预测点','Predicted'),tr('正确','TP'),tr('漏分','FN'),tr('误报','FP'),'IoU'];
    const table=node('table',null,pair?'transitions':'per-class');
    const head=table.createTHead().insertRow(),body=table.createTBody();
    for(const v of headers)head.append(node('th',v));
    const records=pair?stats.pairs:stats.classes;
    if(!records.length){
      const td=body.insertRow().insertCell();td.colSpan=headers.length;
      td.textContent=tr('当前范围无对应点。','No matching points.');
    }
    for(const row of records){
      const {a,b}=row,item=pair?{type:'pair',a,b}:{type:'class',a};
      const trEl=body.insertRow();
      trEl.tabIndex=0;
      trEl.dataset.filter=pair?a+'-'+b:String(a);
      trEl.setAttribute('aria-selected',!!active(item));
      trEl.title=pair?tr('高亮这一组错误点','Highlight this confusion'):tr('高亮该类的正确、漏分和误报点','Highlight TP, FN and FP for this class');
      trEl.onclick=()=>select(item);
      trEl.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(item);}};
      const cells=pair?[name(a),name(b),number(row.n),percent(row.n/stats.wrong)]:
        [name(a),...['gt','pred','tp','fn','fp'].map(k=>number(row[k])),percent(row.iou)];
      for(const v of cells)trEl.insertCell().append(v);
    }
    const scroll=host.scrollTop;
    host.replaceChildren(table);
    host.scrollTop=scroll;
  }
  function render(f){
    const stats=f.stats;
    const mode=whole(),list=legend(stats);
    $('metrics').replaceChildren(
      stat(tr('点准确率','Accuracy'),percent(stats.acc)),
      stat('mIoU',percent(stats.miou)),
      stat(tr('有效点','Valid'),number(stats.valid))
    );
    const show=$('primary');
    const top=stats.pairs[0];
    show.disabled=!!filter||!top;
    if(filter){
      const {type,a,b}=filter;
      const text=type==='pair'?transition(a,b):type==='class'?[name(a),node('small',tr('含正确、漏分与误报','TP, FN and FP'))]:
        [list.find(r=>r[0]===a)?.[1]||''];
      show.replaceChildren(...text,node('strong',number(f.picked.length)+tr(' 点',' pts')));
    }else if(top){
      show.replaceChildren(...transition(top.a,top.b),node('strong',number(top.n)+' / '+number(stats.wrong)),
        node('small',mode?tr('整帧错误点','frame errors'):tr('案例错误点','case errors')));
    }else {
      show.textContent=mode?tr('整帧有效点均正确','All valid points are correct'):
        !stats.valid?tr('当前帧无案例高亮点','No case points in this frame'):tr('当前高亮点均与标注一致','All highlighted points match GT');
    }
    show.title=show.disabled?'':tr('点击高亮最常见的误分方向','Highlight the most frequent confusion');
    show.onclick=()=>top&&select({type:'pair',a:top.a,b:top.b});
    $('clear-filter').hidden=!filter;
    $('pairs').textContent=tr('误分去向','Confusions')+' '+stats.pairs.length+(detail==='pairs'?' ▴':' ▾');
    $('classes').hidden=!mode;
    $('classes').textContent=tr('逐类统计','Per class')+(detail==='classes'?' ▴':' ▾');
    details(stats);
  }
  return {render,transition,select};
})();
