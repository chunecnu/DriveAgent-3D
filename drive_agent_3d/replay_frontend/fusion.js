"use strict";

// All panels use the observation chosen by the main player's playback clock.
const FusionDesk = (() => {
  const tr = Appearance.text;
  const el = id => document.getElementById(id);
  const band = el("camera-band"), grid = el("camera-grid"), map = el("map-canvas");
  const dialog = el("camera-dialog"), tiles = new Map(), previewPoints = new WeakMap();
  let activeFrame, activeNumber, picked = null, focus = "", largeChannel, boxesOn = true, mapOn = true;
  let mapTargets = [];

  function makeCamera(host) {
    const image = document.createElement("img");
    const lines = document.createElement("canvas");
    const missing = document.createElement("span");
    missing.className = "camera-missing";
    host.append(image, lines, missing);
    return {image, lines, missing};
  }
  const large = makeCamera(el("large-camera"));

  function cameraTile(camera) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "camera-tile";

    const tile = makeCamera(button);
    const name = document.createElement("span");
    name.className = "cam-label";
    tile.caption = name;
    button.append(name);
    button.onclick = () => {
      largeChannel = camera.channel;
      dialog.showModal();
      renderCameras();
    };
    grid.append(button);
    tiles.set(camera.channel, tile);
    return tile;
  }

  function projectBoxes(canvas, camera) {
    // Draw in sensor pixel coordinates. Clip edges crossing the optical near plane
    // before dividing by depth. The canvas clips the remaining image boundaries.
    const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!boxesOn || !camera.projection) return;
    const P = camera.projection;
    for (const box of activeFrame.boxes) {
      const points = box.corners.map(p => P.map(row => row[3] + dot(row, p)));
      ctx.strokeStyle = box.id === focus ? "#fff086" : box.color;
      ctx.lineWidth = box.id === focus ? 3 : 1.6;
      ctx.beginPath();
      for (const [a, b] of edges) {
        let p = points[a], q = points[b];
        if (p[2] < 0.1 && q[2] < 0.1) continue;
        if (p[2] < 0.1) p = mix(p, q, (0.1 - p[2]) / (q[2] - p[2]));
        else if (q[2] < 0.1) q = mix(q, p, (0.1 - q[2]) / (p[2] - q[2]));
        ctx.moveTo(w * p[0] / (p[2]*camera.width), h * p[1] / (p[2]*camera.height));
        ctx.lineTo(w * q[0] / (q[2]*camera.width), h * q[1] / (q[2]*camera.height));
      }
      ctx.stroke();
    }
  }

  function showCamera(tile, camera) {
    const url = camera.url || "";
    const {image, lines, missing} = tile;
    const name = observationLabel(camera.name);
    const caption = tr(camera.name + "相机 · ", name + " camera · ") + Appearance.frame(activeNumber);
    image.alt = caption;
    if (tile.caption) {
      tile.caption.textContent = name;
      tile.caption.parentElement.setAttribute("aria-label", tr("放大"+camera.name+"相机","Enlarge "+name+" camera"));
    }
    if (image.dataset.url !== url) {
      image.dataset.url = url;
      image.hidden = lines.hidden = true;
      missing.hidden = false;
      tile.status = url ? "loading" : "missing";
      image.onload = () => {
        if (image.dataset.url !== url) return;
        missing.hidden = true;
        image.hidden = lines.hidden = false;
      };
      image.onerror = () => {
        if (image.dataset.url === url) {
          image.hidden = lines.hidden = true;
          missing.hidden = false;
          tile.status = "unavailable";
          missing.textContent = tr("图像不可用","Image unavailable");
        }
      };
      if (url) image.src = url;
      else image.removeAttribute("src");
    }
    if (!missing.hidden) missing.textContent = tile.status === "loading" ? tr("载入中","Loading") :
      tile.status === "unavailable" ? tr("图像不可用","Image unavailable") : tr("缺少图像","No image");
    if (url) {
      const width = tile === large ? 960 : 360;
      const height = Math.round(width * camera.height / camera.width);
      if (lines.width !== width || lines.height !== height) {
        lines.width = width;
        lines.height = height;
      }
      projectBoxes(lines, camera);
    }
  }

  function renderCameras() {
    if (!activeFrame) return;
    for (const camera of activeFrame.cameras) {
      if (!grid.hidden) showCamera(tiles.get(camera.channel) || cameraTile(camera), camera);
      if (dialog.open && camera.channel === largeChannel) {
        showCamera(large, camera);
        el("camera-title").textContent = large.image.alt;
      }
    }
  }

  function sampledPoints(frame) {
    if (frame.bevPoints) return frame.bevPoints;
    if (previewPoints.has(frame)) return previewPoints.get(frame);
    const points = [];
    for (const packet of (frame.miniClouds || frame.clouds)) {
      const xyz = new Int16Array(bytesFromBase64(packet.xyz).buffer);
      const colours = bytesFromBase64(packet.rgb);
      const stride = 3 * Math.max(1, Math.ceil(xyz.length / (3 * 2400)));
      for (let i = 0; i < xyz.length; i += stride) {
        points.push([xyz[i]*packet.step + packet.origin[0], xyz[i+1]*packet.step + packet.origin[1],
                     "rgb(" + colours[i] + "," + colours[i+1] + "," + colours[i+2] + ")"]);
      }
    }
    previewPoints.set(frame, points);
    return points;
  }

  function drawMap() {
    if (!activeFrame || !mapOn) return;
    const f = activeFrame, ctx = map.getContext("2d");
    const w = map.width, h = map.height, cx = w/2, cy = h/2, scale = h/94;
    const angle = Math.atan2(f.forward[1], f.forward[0]), c = Math.cos(angle), s = Math.sin(angle);
    function flat(x, y) {
      const dx = x-f.ego[0], dy = y-f.ego[1];
      return [cx+scale*(s*dx-c*dy), cy-scale*(c*dx+s*dy)];
    }
    ctx.clearRect(0,0,w,h);
    ctx.strokeStyle = "#52595a"; ctx.lineWidth = .7;
    for (const distance of [10,25,40]) {
      ctx.beginPath(); ctx.arc(cx,cy,distance*scale,0,2*Math.PI); ctx.stroke();
    }
    for (const [x,y,colour] of sampledPoints(f)) {
      const [u,v] = flat(x,y);
      ctx.fillStyle = colour; ctx.fillRect(u,v,1.3,1.3);
    }
    mapTargets = [];
    for (const box of f.boxes) {
      const face = [0,1,3,2].map(i=>flat(box.corners[i][0],box.corners[i][1]));
      const [x,y] = mix(face[0],face[2],.5);
      mapTargets.push({id:box.id,x,y});
      ctx.strokeStyle = box.id===focus ? "#fff086" : box.color;
      ctx.lineWidth = box.id===focus ? 2.6 : 1.2;
      if (box.dashed) ctx.setLineDash([3, 2]);
      ctx.beginPath(); face.forEach(([a,b],i)=>i ? ctx.lineTo(a,b) : ctx.moveTo(a,b));
      ctx.closePath(); ctx.stroke();
      if (box.dashed) ctx.setLineDash([]);
    }
    ctx.fillStyle="#f7e6a0"; ctx.beginPath(); ctx.moveTo(cx,cy-5);
    ctx.lineTo(cx-3,cy+3);ctx.lineTo(cx+3,cy+3);ctx.closePath();ctx.fill();
  }

  function select(id) {
    picked = id;
    focus = id;
    displayFrame(activeFrame, activeNumber, true);
    request();
  }
  map.onclick = event => {
    const rect = map.getBoundingClientRect();
    const x = (event.clientX-rect.left)*map.width/rect.width;
    const y = (event.clientY-rect.top)*map.height/rect.height;
    let nearest = "", distance = 10;
    for (const target of mapTargets) {
      const d = Math.hypot(target.x-x,target.y-y);
      if (d<distance) { nearest=target.id; distance=d; }
    }
    select(nearest);
  };
  el("camera-close").onclick = () => dialog.close();
  el("camera-collapse").onclick = event => {
    grid.hidden = !grid.hidden;
    event.target.setAttribute("aria-expanded",String(!grid.hidden));
    event.target.textContent = grid.hidden ? tr("展开","Expand") : tr("收起","Collapse");
    renderCameras();
  };
  el("camera-boxes").onclick = event => {
    boxesOn = !boxesOn; event.target.setAttribute("aria-pressed",String(boxesOn));
    renderCameras();
  };
  el("map-toggle").onclick = event => {
    mapOn = !mapOn; event.target.setAttribute("aria-pressed",String(mapOn));
    el("fusion-map").hidden = !mapOn;
    drawMap();
  };
  el("fusion-selection").onclick = () => select("");

  function configure(data, previous) {
    document.body.classList.toggle("fusion",!!data.fusion);
    el("fusion-heading").hidden = !data.fusion;
    band.hidden = !data.fusion || !data.frames.some(frame => frame.cameras?.length);
    el("fusion-map").hidden = !data.fusion || !mapOn;
    renderBoxLegend(data.fusion ? (data.fusionMeta?.boxLegend ?? data.frames[0]?.boxLegend) : null);
    if (!data.fusion) return;
    if (previous?.focus !== data.focus || previous?.seekToken !== data.seekToken ||
        previous?.frames[0].detector !== data.frames[0].detector ||
        previous?.frames[0].timestamp !== data.frames[0].timestamp ||
        (picked && !data.frames.some(f=>f.boxes.some(b=>b.id===picked)))) picked=null;
  }

  window.driveAgentFusionStatus = scope => {
    if (!args?.fusion || args.queryScope !== scope || !activeFrame) return null;
    return {scope,frame:activeFrame.local??activeNumber,scene:activeFrame.scene,
      playlistPosition:activeFrame.playlistPosition,selection:activeFrame.boxes.some(b=>b.id===focus) ? focus : ""};
  };

  function displayFrame(frame, number, force=false) {
    const target = picked ?? args.focus;
    if (!force && frame===activeFrame && focus===target) return;
    activeFrame=frame; activeNumber=number; focus=target;
    el("prev").disabled=frame===dataFrames[0];el("next").disabled=frame===dataFrames.at(-1);
    const count = source => frame.boxes.filter(b=>b.source===source).length;
    const details = observationLabel(frame.semanticSource) + "  ·  " + frame.pointCount.toLocaleString() + tr(" 点  ·  "," points  ·  ") +
      count("annotation") + tr(" 标注框  /  "," GT boxes  /  ") + (frame.detectionMissing ? tr("预测未就绪","Predictions unavailable") : count("prediction")+tr(" 预测框"," predicted boxes"));
    if (args.stream) {
      const scan=frame.semanticScan, item=returnBuffers.get(scan.url);
      const status=item?.unavailable ? tr("该帧数据不可用","Frame unavailable") :
        !item?.buffer ? tr("正在读取点云…","Loading scan…") : details;
      el("fusion-source").textContent=frame.scene+" · "+status;
    } else el("fusion-source").textContent=details;
    const selected = frame.boxes.find(b=>b.id===target);
    const badge = el("fusion-selection");
    badge.hidden = !selected;
    if (selected) {
      const center = mix(selected.corners[0],selected.corners[7],.5);
      const score = Number.isFinite(selected.score) ? "  ·  "+(selected.score*100).toFixed(1)+"%" : "";
      badge.textContent = selected.id+"  "+boxName(selected)+score+"  ·  "+Math.hypot(center[0]-frame.ego[0],center[1]-frame.ego[1]).toFixed(1)+" m  ×";
    }
    renderCameras(); drawMap();
    parent.postMessage({type:"driveagent:fusion-frame", ...window.driveAgentFusionStatus(args.queryScope)}, location.origin);
  }

  function boxName(box) {
    return box.label ? tr(box.label, box.name.replaceAll("_", " ")) : observationLabel(box.name);
  }

  function renderBoxLegend(items) {
    const legend = el("box-legend");
    legend.hidden = !items?.length;
    if (legend.hidden) {
      legend.open = false;
      return;
    }
    el("box-legend-items").replaceChildren(...items.map(item => {
      const li = document.createElement("li");
      const swatch = document.createElement("i");
      swatch.style.setProperty("--box-tint", item.color);
      swatch.toggleAttribute("data-dashed", !!item.dashed);
      const name = document.createElement("span");
      name.textContent = boxName(item);
      li.append(swatch, name);
      return li;
    }));
  }

  function refreshAppearance(){
    if (activeFrame) renderBoxLegend(args.fusionMeta?.boxLegend ?? args.frames[0]?.boxLegend);
    el("camera-collapse").textContent = grid.hidden ? tr("展开","Expand") : tr("收起","Collapse");
    if(activeFrame)displayFrame(activeFrame, activeNumber, true);
  }
  refreshAppearance();
  return {configure, displayFrame, refreshAppearance, boxName, selected: () => focus};
})();
