// Brush using dataset frame IDs, including both ends. Only the final range goes back to Python.
export default function ({parentElement, data, setStateValue, setTriggerValue}) {
  const root = parentElement.querySelector(".curve");
  const $ = selector => root.querySelector(selector);
  const chart = $(".main"), mini = $(".overview"), rail = $(".rail");
  const tip = $(".tip"), selection = $(".selection"), first = $(".from"), last = $(".to");
  const t = (zh, en) => data.en ? en : zh;
  const fmt = n => n.toLocaleString("en-US");
  const pct = n => n == null ? "—" : (100 * n).toFixed(2) + "%";
  const clamp = (n, a, b) => Math.max(a, Math.min(n, b));
  const rows = data.rows, lo = rows[0][0], hi = rows[rows.length - 1][0], total = hi - lo + 1;
  const spans = data.scenes || [];
  const starts = new Set(spans.map(s=>s[0]));
  const shortName = s => s.replace(/^segment-/,"").replace(/_with_camera_labels$/,"");
  const compact = s => shortName(s).length>22 ? shortName(s).slice(0,16)+"…" : shortName(s);
  function nativeLabel(n) {
    if (!spans.length) return t("第 "+n+" 帧","Frame "+n);
    const span = spans.find(s=>s[0]<=n && s[1]>=n);
    return "#"+n+" · "+compact(span[2])+" · "+t("原帧 ","Frame ")+data.native[n-1];
  }
  const byFrame = new Map(rows.map(r => [r[0], r]));
  const labels = {recall:t("召回率","Recall"), iou:"IoU", precision:t("精确率","Precision"), f1:"F1"};
  let [a, b] = data.window, metric = data.metric;
  let hover = null, drag = null, bounds, pending;
  root.classList.toggle("dark", data.dark);
  const style = getComputedStyle(root);
  const color = name => style.getPropertyValue("--" + name).trim();
  const sub = color("sub"), grid = color("grid"), ink = color("chart"), mark = color("zero");
  const font = "12px system-ui, sans-serif";
  function ratio(gt, pred, tp) {
    if (gt == null) return null;
    const denom = metric === "recall" ? gt : metric === "precision" ? pred :
      metric === "iou" ? gt + pred - tp : gt + pred;
    return denom ? (metric === "f1" ? 2 : 1) * tp / denom : null;
  }
  function surface(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight, d = Math.min(3, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w*d) || canvas.height !== Math.round(h*d)) {
      canvas.width = Math.round(w*d);
      canvas.height = Math.round(h*d);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(d,0,0,d,0,0);
    ctx.clearRect(0,0,w,h);
    ctx.font = font;
    return {ctx,w,h};
  }
  function dot(ctx, x, y, r, fill) {
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.arc(x,y,r,0,Math.PI*2);
    ctx.fill();
  }
  function axes(ctx, w, h) {
    const left = 46, right = Math.max(left+1,w-23), top = 12, bottom = h-29;
    const width = right-left;
    const x = n => left + width * (a===b ? 0.5 : (n-a)/(b-a));
    const y = v => bottom - v * (bottom-top);
    ctx.fillStyle = sub;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let n=0; n<=100; n+=25) {
      const yy = y(n/100);
      ctx.fillText(n+"%",left-10,yy);
      ctx.fillStyle = grid;
      ctx.fillRect(left, Math.floor(yy),width,1);
      ctx.fillStyle = sub;
    }
    ctx.textAlign = "center";
    // Use round frame IDs for quick reading, keeping the two exact endpoints.
    const target = Math.max(1, (b-a)*76/width);
    const order = 10**Math.floor(Math.log10(target));
    const stride = [1,2,5,10].find(n=>n*order>=target)*order;
    const tick = n => ctx.fillText(String(n),x(n),h-10);
    tick(a);
    for (let n=Math.ceil(a/stride)*stride;n<b;n+=stride) {
      if (x(n)-x(a)>45 && x(b)-x(n)>45) tick(n);
    }
    if (a!==b) tick(b);
    return {x,y,left,right,width,top,bottom};
  }
  function drawSeries() {
    const {ctx,w,h} = surface(chart);
    const {x,y,width,top,bottom} = bounds = axes(ctx,w,h);
    // In dense windows each bucket pools its points, never averages percentages.
    // Hover, table and drill-down always use the individual scan.
    const size = b-a+1, step = size > width ? Math.ceil(size*2/width) : 1;
    const inside=spans.filter(s=>s[0]<=b && s[1]>=a);
    if (inside.length) {
      const first=inside[0],last=inside.at(-1);
      const rangeName = span=>compact(span[2]);
      $(".scene-tools span").textContent=inside.length+t(" 个场景 · "," scenes · ")+
        rangeName(first)+" / "+data.native[a-1]+" – "+(first===last?"":rangeName(last)+" / ")+data.native[b-1];
      $(".scene-tools select").value=inside.length===1?String(first[0]):"";
      if (width/inside.length>18) {
        ctx.setLineDash([3,4]);
        ctx.strokeStyle=color("faint");
        ctx.lineWidth=1;
        for (const [start] of inside) if (start>a) {
          ctx.beginPath();
          ctx.moveTo(x(start-.5),top);
          ctx.lineTo(x(start-.5),bottom);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
    }
    let gt=0, pred=0, tp=0, valid=0, defined=0;
    const points=[], zeros=[];
    let bucket;
    for (const [n,g,p,k] of rows) {
      if (n<a || n>b || g==null) continue;
      gt+=g; pred+=p; tp+=k; ++valid;
      const value=ratio(g,p,k);
      if (value==null) continue;
      ++defined;
      if (!value) zeros.push(n);
      const id=Math.floor((n-a)/step);
      if (starts.has(n) || !bucket || id!==bucket.id || n!==bucket.end+1) {
        bucket={id,start:n,end:n,g:0,p:0,k:0};
        points.push(bucket);
      }
      bucket.end=n;
      bucket.g+=g; bucket.p+=p; bucket.k+=k;
    }
    const wash = ctx.createLinearGradient(0,top,0,bottom);
    wash.addColorStop(0,ink+"20");
    wash.addColorStop(1,ink+"03");
    ctx.lineWidth=1.6;
    ctx.lineJoin="round";
    ctx.lineCap="round";
    let startX;
    for (let i=0; i<points.length; ++i) {
      const pt=points[i], xx=x((pt.start+pt.end)/2), yy=y(ratio(pt.g,pt.p,pt.k));
      const start=starts.has(pt.start) || i===0 || points[i-1].end+1!==pt.start;
      const stop=starts.has(pt.end+1) || i===points.length-1 || pt.end+1!==points[i+1].start;
      if (start && stop) {
        dot(ctx,xx,yy,2.3,ink);
        continue;
      }
      if (start) { ctx.beginPath(); startX=xx; ctx.moveTo(xx,yy); }
      else ctx.lineTo(xx,yy);
      if (stop) {
        ctx.strokeStyle=ink;
        ctx.stroke();
        ctx.lineTo(xx,bottom);
        ctx.lineTo(startX,bottom);
        ctx.fillStyle=wash;
        ctx.fill();
      }
    }
    if (size<50) for (const pt of points)
      dot(ctx,x(pt.start),y(ratio(pt.g,pt.p,pt.k)),2.8,ink);
    for (const n of zeros) dot(ctx,x(n),bottom,size<50?3.3:2.1,mark);
    if (!defined) {
      const msg = valid ? t("当前帧段无可计算的","No valid denominator for ") + labels[metric] :
        t("此段没有有效预测","No predictions available");
      ctx.font = "13px system-ui, sans-serif";
      const cx=x((a+b)/2), cy=y(0.5);
      ctx.fillStyle=color("bg");
      ctx.fillRect(cx-ctx.measureText(msg).width/2-4,cy-12,ctx.measureText(msg).width+8,24);
      ctx.fillStyle=sub;
      ctx.fillText(msg,cx,cy);
    }
    const missing = metric==="recall" ? t("无真值","no GT") : metric==="precision" ?
      t("无预测点","no predictions") : t("无真值及预测点","no GT or predictions");
    $(".note").textContent=t("原帧 0%","0% in a scan") + t("　空白表示"," · Gaps mean ") + missing + t("或缺帧"," or missing scans");
    $(".hint").textContent=(step>1 ? t("每 "+step+" 帧汇总","Pooled over "+step+" frames")+"  ·  " : "") +
      t("横拖放大 · 单击查看原帧","Drag to zoom · Click to inspect");
    $(".metric-name").textContent=t("区间 ","Window ") + labels[metric];
    $(".value strong").textContent=pct(ratio(gt,pred,tp));
    const stats = [[t("真值点","GT"),gt],[t("漏分","Missed"),gt-tp],[t("误报","False positives"),pred-tp],
                   [t("可计算帧","Defined frames"),defined]];
    $(".countline").replaceChildren(...stats.map(([label,n])=>{
      const el=document.createElement("span");
      el.textContent=label+" "+(valid?fmt(n):"—");
      return el;
    }));
    chart.setAttribute("aria-label", labels[metric]+" "+a+"–"+b+" "+$(".value strong").textContent);
    overlay();
  }

  function overlay() {
    tip.hidden=true;
    if (!bounds) return;
    const {ctx,w,h}=surface($(".cursor"));
    const {x,y,top,bottom}=bounds;
    if (drag && drag.kind==="zoom" && drag.moved) {
      ctx.fillStyle = color("selection");
      ctx.fillRect(x(drag.n),top,x(hover)-x(drag.n),bottom-top);
      ctx.strokeStyle = ink;
      ctx.strokeRect(x(drag.n),top,x(hover)-x(drag.n),bottom-top);
      return;
    }
    if (hover==null || hover<a || hover>b) return;
    const [,g,p,k]=byFrame.get(hover)||[];
    const v=ratio(g,p,k), xx=x(hover), yy=y(v??0.5);
    ctx.fillStyle=color("faint");
    ctx.fillRect(Math.round(xx),top,1,bottom-top);
    if (v!=null) {
      dot(ctx,xx,yy,5.5,color("bg"));
      dot(ctx,xx,yy,3.8,v?ink:mark);
    }
    tip.textContent=nativeLabel(hover)+"   ·   "+labels[metric]+"  "+pct(v)+"\n"+
      (g==null ? t("缺少有效预测","Missing prediction") :
        t("真值 ","GT ")+fmt(g)+"    "+t("命中 ","TP ")+fmt(k)+"\n"+
        t("漏分 ","FN ")+fmt(g-k)+"    "+t("误报 ","FP ")+fmt(p-k));
    tip.hidden=false;
    const l=xx+tip.offsetWidth+14>w ? xx-tip.offsetWidth-12 : xx+12;
    tip.style.left=clamp(l,0,Math.max(0,w-tip.offsetWidth))+"px";
    tip.style.top=clamp(yy-tip.offsetHeight/2,0,h-tip.offsetHeight)+"px";
  }
  function overview() {
    const {ctx,w,h}=surface(mini);
    ctx.fillStyle=color("faint");
    for (const [n,g,p,k] of rows) {
      const v=ratio(g,p,k);
      if (v!=null) ctx.fillRect((n-lo)*w/total,h-4,Math.max(1,w/total-.5),-(2+v*(h-10)));
    }
    if (spans.length && w/spans.length>=4) {
      ctx.fillStyle=color("bg");
      for (const [start] of spans.slice(1)) ctx.fillRect(Math.floor((start-1)*w/total),0,1,h);
    }
    const l=(a-lo)/total, r=(b+1-lo)/total;
    ctx.fillStyle=color("veil");
    ctx.fillRect(0,0,l*w,h);
    ctx.fillRect(r*w,0,w-r*w,h);
    selection.style.left=l*100+"%";
    selection.style.width=(r-l)*100+"%";
    for (const [handle,n,min,max] of [[$(".start"),a,lo,b],[$(".end"),b,a,hi]]) {
      handle.setAttribute("aria-valuenow",n);
      handle.setAttribute("aria-valuemin",min);
      handle.setAttribute("aria-valuemax",max);
    }
  }
  function render() {
    pending=null;
    if (!chart.clientWidth) return;
    for (const el of root.querySelectorAll("[data-m]"))
      el.setAttribute("aria-pressed",String(el.dataset.m===metric));
    $(".length").textContent=fmt(b-a+1)+t(" 帧"," frames");
    $(".prev").disabled=a===lo;
    $(".next").disabled=b===hi;
    $(".all").disabled=a===lo && b===hi;
    drawSeries();
    overview();
  }
  function refresh() {
    if (!pending) pending=requestAnimationFrame(render);
  }
  function range(start,end,commit=true) {
    a=start;
    b=end;
    first.value=a;
    last.value=b;
    $(".error").hidden=true;
    hover=null;
    refresh();
    if (commit && (a!==data.window[0] || b!==data.window[1])) setStateValue("window",[a,b]);
  }
  function shift(start,end,delta,commit) {
    const move=clamp(delta,lo-start,hi-end);
    range(start+move,end+move,commit);
  }
  function applyInputs() {
    const x=first.valueAsNumber, y=last.valueAsNumber;
    if (!Number.isInteger(x) || !Number.isInteger(y) || x>y || x<lo || y>hi) {
      $(".error").textContent=t("请输入 "+lo+"–"+hi+" 内的整数，起始帧不能大于结束帧。",
        "Use whole frames within "+lo+"–"+hi+", start ≤ end.");
      $(".error").hidden=false;
    } else range(x,y);
  }
  for (const [input,handle,name] of [[first,$(".start"),t("起始帧","First frame")],
                                     [last,$(".end"),t("结束帧","Last frame")]]) {
    input.min=lo; input.max=hi;
    input.setAttribute("aria-label",name);
    handle.setAttribute("aria-label",name);
    input.onkeydown=e=>{
      if (e.key==="Enter") { e.preventDefault(); applyInputs(); }
      if (e.key==="Escape") range(a,b,false);
    };
    input.onblur=e=>{ if (e.relatedTarget!==first && e.relatedTarget!==last) applyInputs(); };
    handle.onkeydown=e=>{
      const amount=e.shiftKey?10:1;
      const x=input===first?a:b;
      const value={ArrowRight:x+amount,ArrowLeft:x-amount,Home:lo,End:hi}[e.key];
      if (value==null) return;
      e.preventDefault();
      if (input===first) range(clamp(value,lo,b),b);
      else range(a,clamp(value,a,hi));
    };
  }
  function at(e) {
    const {width,left}=bounds;
    const px=e.clientX-chart.getBoundingClientRect().left-left;
    return a+Math.round(clamp(px/width,0,1)*(b-a));
  }
  function dragRail(e) {
    const d=drag, delta=Math.round((e.clientX-d.x)*total/rail.clientWidth);
    if (d.kind==="start") range(clamp(d.a+delta,lo,d.b),d.b,false);
    if (d.kind==="end") range(d.a,clamp(d.b+delta,d.a,hi),false);
    if (d.kind==="pan") shift(d.a,d.b,delta,false);
    if (d.kind==="new") {
      const n=clamp(d.n+delta,lo,hi);
      range(Math.min(d.n,n),Math.max(d.n,n),false);
    }
  }
  for (const el of [chart,rail]) {
    el.onpointerdown=e=>{
      if (e.button!==0 || drag) return;
      const kind=el===chart?"zoom":e.target.closest(".start")?"start":e.target.closest(".end")?
        "end":e.target.closest(".selection")?"pan":"new";
      const pos=(e.clientX-rail.getBoundingClientRect().left)/rail.clientWidth;
      const n=el===chart ? at(e) : clamp(lo+Math.floor(pos*total),lo,hi);
      drag={kind,a,b,n,x:e.clientX,id:e.pointerId};
      el.setPointerCapture(e.pointerId);
    };
    el.onpointermove=e=>{
      if (drag && drag.id!==e.pointerId) return;
      if (drag && Math.abs(e.clientX-drag.x)>4) drag.moved=true;
      if (el===chart) { hover=at(e); overlay(); }
      else if (drag) dragRail(e);
    };
    el.onpointerup=e=>{
      if (!drag || drag.id!==e.pointerId) return;
      const d=drag;
      if (el===rail) dragRail(e);
      drag=null;
      if (el===rail) range(a,b);
      else if (d.moved) {
        const n=at(e);
        range(Math.min(n,d.n),Math.max(n,d.n));
      } else setTriggerValue("inspect",d.n);
    };
    el.onpointercancel=el.onlostpointercapture=()=>{
      if (drag) { range(drag.a,drag.b,false); drag=null; }
    };
  }
  chart.onpointerleave=()=>{ if (!drag) { hover=null; overlay(); } };
  chart.onkeydown=e=>{
    if (e.key==="Enter" && hover!=null) setTriggerValue("inspect",hover);
    else if (e.key==="ArrowRight" || e.key==="ArrowLeft") {
      e.preventDefault();
      hover=hover==null?a:clamp(hover+(e.key==="ArrowRight"?1:-1),a,b);
    } else if (e.key==="Escape") hover=null;
    overlay();
  };
  for (const button of root.querySelectorAll("[data-m]")) {
    button.textContent=labels[button.dataset.m];
    button.onclick=()=>{
      metric=button.dataset.m;
      refresh();
      setStateValue("metric",metric);
    };
  }
  $(".metrics").setAttribute("aria-label",t("指标","Metric"));
  $(".range-name").textContent=spans.length?t("连播序号","Index"):t("帧范围","Frames");
  $(".scene-tools").hidden=!spans.length;
  if (spans.length) {
    const selector=$(".scene-tools select");
    const label=t("定位场景","Jump to scene");
    selector.setAttribute("aria-label",label);
    selector.replaceChildren(new Option(label+" · "+spans.length,""),
      ...spans.map(([start,end,name],i)=>new Option((i+1)+" · "+shortName(name)+"  (#"+start+"–"+end+")",String(start))));
    selector.onchange=()=>{
      const span=spans.find(s=>s[0]===Number(selector.value));
      if (span) range(span[0],span[1]);
      else range(lo,hi);
    };
    first.setAttribute("aria-label",t("起始序号","First position"));
    last.setAttribute("aria-label",t("结束序号","Last position"));
  }
  $(".prev").title=t("上一段","Previous range");
  $(".next").title=t("下一段","Next range");
  $(".all").textContent=t("全部帧","All frames");
  $(".all").onclick=()=>range(lo,hi);
  $(".prev").onclick=()=>shift(a,b,a-b-1,true);
  $(".next").onclick=()=>shift(a,b,b-a+1,true);
  range(a,b,false);
  const observer=new ResizeObserver(refresh);
  observer.observe(chart);
  return ()=>{observer.disconnect();cancelAnimationFrame(pending);};
}
