// A bounded set of GPU buffers. Further scans arrive only on the active session.
const SceneStream = (() => {
  let inflight, timeout, repaint, lastPage = -1, current=-1;
  function blankScan(url) {
    return {url,groups:[],rawCount:0,count:0};
  }
  function dispose(url,item) {
    item.controller?.abort();
    if (item.buffer) gl.deleteBuffer(item.buffer);
    if (item.color) gl.deleteBuffer(item.color);
    returnBuffers.delete(url);
    const frame=dataFrames[item.index];
    if (frame?.semanticScan.url===url) {
      dataFrames[item.index]={...frame,boxes:[],byId:new Map(),pointCount:0,bevPoints:null,semanticScan:blankScan(url)};
    }
  }
  function resetBuffers() {
    clearTimeout(timeout);
    clearTimeout(repaint);
    inflight=null;
    current=-1;
    for (const [url,item] of returnBuffers) dispose(url,item);
  }
  function setup(data) {
    const {scenes,offsets,delays,first,scope}=data.stream;
    const dt=new Uint32Array(bytesFromBase64(delays).buffer);
    const frames=[],numbers=[],times=[];
    let clock=0;
    for (let i=0; i<scenes.length; i++) {
      for (let j=offsets[i]; j<offsets[i+1]; ++j) {
        clock+=dt[j];
        times.push(clock/1e6);
        numbers.push(j+1);
        frames.push({scene:scenes[i],playlistPosition:j+1,local:j-offsets[i]+first,
          ego:[0,0,0],forward:[1,0,0],up:[0,0,1],boxes:[],clouds:[],cameras:[],
          pointCount:0,semanticSource:data.fusionMeta?.semanticSource,
          detector:data.fusionMeta?.detector,showBoxScores:!!data.fusionMeta,
          semanticScan:blankScan(scope+"-"+j)});
      }
    }
    return {frames,numbers,times};
  }
  function sampleBev(raw,scan) {
    const xyz=new Int16Array(raw.buffer,raw.byteOffset,scan.count*3);
    const rgb=raw.subarray(scan.count*6);
    const result=[];
    const stride=3*Math.max(1,Math.ceil(scan.count/1600));
    for(let k=0;k<xyz.length;k+=stride) {
      result.push([scan.origin[0]+xyz[k]*scan.step,scan.origin[1]+xyz[k+1]*scan.step,
        "rgb("+rgb[k]+","+rgb[k+1]+","+rgb[k+2]+")"]);
    }
    return result;
  }
  function receive(data) {
    if(!program)return;
    const {scope,batch,layerRevision}=data.stream;
    const fresh=scope!==args?.stream?.scope;
    const changedLayers=!fresh && layerRevision!==args.stream.layerRevision;
    const seek=!!data.seekToken && (fresh || data.seekToken.revision!==args.seekToken?.revision);
    if (fresh) {
      resetBuffers();
      lastPage=-1;
      update({...data,...setup(data),key:scope,stream:{scope,layerRevision}});
    } else {
      const previous={...args};
      if (changedLayers) {
        resetBuffers();
        args.stream.layerRevision=layerRevision;
        args.fusionMeta=data.fusionMeta;
        args.legend=data.legend;
        renderLegend(args);
        $("ids").hidden=!data.fusionMeta?.hasBoxes;
      }
      if (args.index!==data.index) {
        args.index=data.index;
        seekFrame(data.index);
      }
      args.seekToken=data.seekToken;
      args.focus=data.focus;
      if (changedLayers || seek || data.focus!==previous.focus) FusionDesk.configure(args,previous);
      if (data.cameraCommand && data.cameraCommand.revision!==args.cameraCommand?.revision)
        setView(data.cameraCommand.mode);
      args.cameraCommand=data.cameraCommand;
      if (pendingQuestion && data.questionAck===pendingQuestion) pendingQuestion=undefined;
    }
    if (seek) seekFrame(data.seekToken.index);
    if (inflight===batch[0]?.i) {inflight=null;clearTimeout(timeout);}
    const pos=visibleIndex();
    for (const {i,bytes,fusionFrame,...values} of batch) {
      if (i<pos-2 || i>pos+9) continue;
      const frame=dataFrames[i], scan={...frame.semanticScan,...values};
      if(returnBuffers.has(scan.url))continue;
      const entry={index:args.fusion?i:undefined};
      if (values.unavailable) {
        entry.unavailable=true;
        dataFrames[i]={...frame,semanticScan:scan};
      } else {
        const raw=bytesFromBase64(bytes);
        if(raw.length!==scan.count*9)throw Error("Inconsistent scan packet");
        entry.buffer=upload(raw.subarray(0,scan.count*6));
        entry.color=upload(raw.subarray(scan.count*6));
        if (fusionFrame) {
          const {boxes,pointCount}=fusionFrame;
          dataFrames[i]={...frame,semanticScan:scan,boxes,pointCount,
            semanticSource:data.fusionMeta.semanticSource,bevPoints:sampleBev(raw,scan),
            byId:new Map(boxes.map(box=>[box.id,box]))};
        } else {
          frame.semanticScan=scan;
        }
      }
      returnBuffers.set(scan.url,entry);
    }
    request();
  }
  function ready(scan) {
    const hit=returnBuffers.get(scan?.url);
    return hit?.buffer || hit?.unavailable;
  }
  function need(index) {
    const url=dataFrames[index].semanticScan.url;
    const item=returnBuffers.get(url);
    const count=dataFrames[index].semanticScan.count;
    const label=item?.unavailable ? tr("该帧数据或预测不可用","Scan or prediction unavailable") :
      !item?.buffer?tr("正在读取点云…","Loading scan…"):
      (args.fusion ? tr("显示 ","Displaying ")+scanCountFormat.format(count)+" / "+
        scanCountFormat.format(dataFrames[index].semanticScan.rawCount) : scanCountFormat.format(count))+
        tr(" 点"," pts");
    const note=scanLabel(index)+" · "+label;
    if($("returns-note").textContent!==note)$("returns-note").textContent=note;
    if(current!==index){
      current=index;
      const keep=new Set(dataFrames.slice(Math.max(0,index-2),index+10).map(f=>f.semanticScan.url));
      for (const [key,entry] of returnBuffers)if(!keep.has(key))dispose(key,entry);
    }
    if (inflight!=null || pendingQuestion)return;
    let start=index;
    while (start<dataFrames.length && ready(dataFrames[start].semanticScan))++start;
    if (start===dataFrames.length || start>index+(playing?5:1))return;
    // Coalesce timeline drags; at most one fragment request in flight.
    clearTimeout(repaint);
    const load=()=>{
      if (current!==index || inflight!=null || pendingQuestion || !args.stream)return;
      inflight=start;
      send("setComponentValue",{value:{scope:args.stream.scope,start,request:performance.now()},dataType:"json"});
      timeout=setTimeout(()=>{inflight=null;request();},12000);
    };
    if(playing)load();else repaint=setTimeout(load,85);
  }
  function rail(index,refresh=false) {
    if(refresh){
      lastPage=-1;
      $("inspection").hidden=dataFrames.length<2;
      $("instance-review").hidden=true;
      $("frame-profile").hidden=true;
      $("layer-controls").replaceChildren();
      $("rail-title").textContent=tr("连播序号 · ","Playlist · ")+dataFrames.length + ($("frame-cards").hidden?" ▸":" ▾");
    }
    const bar=$("frame-cards");
    const page=Math.floor(index/10)*10;
    if(page!==lastPage) {
      lastPage=page;
      bar.classList.add("stream-cards");
      bar.replaceChildren(...dataFrames.slice(page,page+10).map((frame,k)=>{
        const i=page+k;
        const button=document.createElement("button"),badge=document.createElement("b"),info=document.createElement("span");
        button.type="button";
        button.className="frame-card";
        button.title=frame.scene+" · "+scanLabel(i);
        button.dataset.frameIndex=i;
        if(i && frame.scene!==dataFrames[i-1].scene)button.dataset.sceneStart="true";
        badge.textContent="#"+(i+1);
        info.textContent=frameLabel(frame.local);
        button.append(badge,info);
        button.onclick=()=>seekFrame(i);
        return button;
      }));
      activeCard=-1;
    }
    if (index===activeCard) return;
    activeCard=index;
    for (const button of bar.children) {
      if (Number(button.dataset.frameIndex)===index) {
        button.setAttribute("aria-current","true");
        if (!bar.hidden) {
          const x=button.getBoundingClientRect().left-bar.getBoundingClientRect().left;
          if(x<0 || x+button.offsetWidth>bar.clientWidth)bar.scrollLeft+=x<0?x:x+button.offsetWidth-bar.clientWidth;
        }
      } else button.removeAttribute("aria-current");
    }
    $("prev").disabled=index===0;
    $("next").disabled=index===dataFrames.length-1;
  }
  return {receive,need,ready,rail};
})();
