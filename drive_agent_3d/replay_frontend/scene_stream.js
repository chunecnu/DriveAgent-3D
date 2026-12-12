// A bounded set of GPU buffers. Further scans arrive only on the active session.
const SceneStream = (() => {
  let inflight, timeout, repaint, lastPage = -1, current=-1;
  function dispose(url,item) {
    item.controller?.abort();
    if (item.buffer) gl.deleteBuffer(item.buffer);
    if (item.color) gl.deleteBuffer(item.color);
    returnBuffers.delete(url);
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
          ego:[0,0,0],forward:[1,0,0],up:[0,0,1],boxes:[],clouds:[],
          semanticScan:{url:scope+"-"+j,groups:[],rawCount:0,count:0}});
      }
    }
    return {frames,numbers,times};
  }
  function receive(data) {
    if(!program)return;
    const {scope,batch}=data.stream;
    const fresh=scope!==args?.stream?.scope;
    if (fresh) {
      clearTimeout(timeout); clearTimeout(repaint);
      inflight=null;
      lastPage=-1; current=-1;
      for (const [url,item] of returnBuffers) dispose(url,item);
      update({...data,...setup(data),key:scope,stream:{scope}});
    } else {
      if (args.index!==data.index) {
        args.index=data.index;
        seekFrame(data.index);
      }
      if (data.cameraCommand && data.cameraCommand.revision!==args.cameraCommand?.revision)
        setView(data.cameraCommand.mode);
      args.cameraCommand=data.cameraCommand;
      if (pendingQuestion && data.questionAck===pendingQuestion) pendingQuestion=undefined;
    }
    if (inflight===batch[0]?.i) {inflight=null;clearTimeout(timeout);}
    const pos=visibleIndex();
    for (const {i,bytes,...values} of batch) {
      if (i<pos-2 || i>pos+9) continue;
      const scan=dataFrames[i].semanticScan;
      if(returnBuffers.has(scan.url))continue;
      Object.assign(scan,values);
      if (values.unavailable) {
        returnBuffers.set(scan.url,{unavailable:true});
      } else {
        const raw=bytesFromBase64(bytes);
        if(raw.length!==scan.count*9)throw Error("Inconsistent scan packet");
        returnBuffers.set(scan.url,{buffer:upload(raw.subarray(0,scan.count*6)),color:upload(raw.subarray(scan.count*6))});
      }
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
      scanCountFormat.format(count)+tr(" 点"," pts");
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
