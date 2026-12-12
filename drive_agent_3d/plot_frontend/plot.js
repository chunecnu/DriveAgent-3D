"use strict";
const plot = document.getElementById("plot");
const statusLine = document.getElementById("status");
const full = document.getElementById("full");
const root = document.documentElement;
let library, pending, drawing = false, previousSpec = "", previousConfig = "", errorMessage;
let language = "zh", renderedLanguage, sourceText;
const tr = (zh,en) => language === "en" ? en : zh;
const plotTerms = {
    "当前帧点云":"Current scan", "框内回波":"Returns inside boxes", "对齐扫描":"Aligned scans",
    "自车中心":"Ego center", "自车轮廓":"Vehicle footprint", "自车":"Ego vehicle", "选中":"Selected",
    "其他有效点":"Other valid points", "其余有效点":"Other valid points", "其余点":"Other points",
    "原始标注":"Ground truth", "标注框":"Ground-truth boxes", "预测框":"Predicted boxes", "背景点":"Background points",
    "原始点":"Source point", "真值":"Ground truth", "反射强度":"Intensity", "预测正确":"Correct predictions",
    " 的纠正点":" corrections", "纠正点":"Corrected points", "新增误分":"New errors",
    "模型预测":"Model prediction","预测":"Prediction", "纠正":"Corrected", "新增漏分":"New misses","误检":"False positives",
    "漏分":"False negatives", "忽略点":"Ignored points","忽略":"Ignored","前向":"Forward","前方":"Forward","左侧":"Left","左向":"Left","高度":"Height","上方":"Up"
};
const termPattern = new RegExp(Object.keys(plotTerms).sort((a,b)=>b.length-a.length).join("|"),"g");
const translated = text => typeof text === "string" && language === "en" ? text.replace(termPattern,k=>plotTerms[k]) : text;
const modebarTitles = {
    "Download plot as a PNG":"下载 PNG 图像","Zoom":"缩放","Pan":"平移",
    "Orbital rotation":"自由旋转","Turntable rotation":"转台旋转","Reset camera to default":"恢复默认相机",
    "Reset camera to last save":"恢复上次保存的相机","Toggle Spike Lines":"切换辅助线",
    "Show closest data on hover":"悬停显示最近点","Zoom in":"放大","Zoom out":"缩小"
};
function modebarText(){
    for(const button of plot.querySelectorAll(".modebar-btn[data-title]")){
        const value=button.dataset.title;
        const english=modebarTitles[value] ? value : Object.keys(modebarTitles).find(key=>modebarTitles[key]===value);
        if (english) {
            const label=tr(modebarTitles[english],english);
            button.setAttribute("data-title",label);button.setAttribute("aria-label",label);
        }
    }
}
function controls(){
    plot.setAttribute("aria-label",tr("三维点云，可旋转、缩放，点击图例可切换类别","3D point cloud. Rotate, zoom, or select a legend entry to toggle its class."));
    full.textContent = document.fullscreenElement ? tr("退出全屏","Exit fullscreen") : tr("全屏","Fullscreen");
    full.title = full.textContent;
    full.setAttribute("aria-label",full.title);
    statusLine.textContent = errorMessage ? tr("三维视图加载失败：","3D view failed to load: ") + errorMessage :
      tr("正在载入三维视图…","Loading 3D view…");
    modebarText();
}
function appearance(settings){
    language=settings.language==="en"?"en":"zh";
    root.lang=language==="en"?"en":"zh-CN";
    root.dataset.driveLang=language;
    root.dataset.driveTone=["dark","graphite"].includes(settings.tone)?"dark":"light";
    controls();
    render();
}
function loadLibrary(bundle) {
    if (!library) {
        library = new Promise((resolve, reject) => {
            const script = document.createElement("script");
            script.src = new URL("../" + encodeURIComponent(bundle) + "/plotly.min.js", location.href);
            script.onload = () => window.Plotly ? resolve(window.Plotly) : reject(Error("Plotly"));
            script.onerror = () => reject(Error("plotly.min.js"));
            document.head.append(script);
        });
    }
    return library;
}
function neutralScene(layout){
    const backdrop="#12191f", ink="#edf0ed";
    Object.assign(layout,{paper_bgcolor:backdrop,plot_bgcolor:backdrop,font:{...layout.font,color:ink}});
    layout.legend={...layout.legend,bgcolor:"rgba(36,41,44,.90)",font:{...layout.legend?.font,color:ink}};
    layout.modebar={...layout.modebar,bgcolor:"rgba(36,41,44,.9)",color:"#b7bfbd",activecolor:ink};
    for(const [key,scene] of Object.entries(layout)){
        if(!/^scene\d*$/.test(key))continue;
        scene.bgcolor=backdrop;
        for (const axis of ["xaxis","yaxis","zaxis"]){
            const config=scene[axis] ||= {};
            Object.assign(config,{backgroundcolor:backdrop,gridcolor:"#444a4c",zerolinecolor:"#646c6e",tickfont:{...config.tickfont,color:"#b7bfbd"}});
        }
    }
}
function collectText(data,layout){
    const traces=[];
    data.forEach((trace,i)=>{
        const add=(key,value)=>{if(typeof value==="string" && /\p{Script=Han}/u.test(value))traces.push({i,key,value});};
        add("name",trace.name);add("hovertemplate",trace.hovertemplate);add("marker.colorbar.title.text",trace.marker?.colorbar?.title?.text);
    });
    const axes=[];
    for(const [key,scene] of Object.entries(layout)){
        if(!/^scene\d*$/.test(key))continue;
        for(const axis of ["xaxis","yaxis","zaxis"]){
            const value=scene[axis]?.title?.text;
            if(typeof value==="string" && /\p{Script=Han}/u.test(value))axes.push({key,axis,value});
        }
    }
    return {traces,axes};
}
function applyInitialText(data,layout,labels){
    for(const {i,key,value} of labels.traces){
        if(key==="marker.colorbar.title.text")data[i].marker.colorbar.title.text=translated(value);
        else data[i][key]=translated(value);
    }
    for(const {key,axis,value} of labels.axes)layout[key][axis].title.text=translated(value);
}
async function relabel(chart,labels){
    const byField=new Map();
    for(const {i,key,value} of labels.traces){
        if(!byField.has(key))byField.set(key,{indices:[],values:[]});
        const group=byField.get(key);group.indices.push(i);group.values.push(translated(value));
    }
    const axisUpdate={};
    for(const {key,axis,value} of labels.axes)axisUpdate[key+"."+axis+".title.text"]=translated(value);
    for(const [key,{indices,values}] of byField)await chart.restyle(plot,{[key]:values},indices);
    if(Object.keys(axisUpdate).length)await chart.relayout(plot,axisUpdate);
}
async function render() {
    if (drawing) return;
    drawing = true;
    try {
        while (pending || (sourceText && renderedLanguage!==language)) {
            if (!pending){
                renderedLanguage=language;
                await relabel(window.Plotly,sourceText);
                modebarText();
                continue;
            }
            const args=pending;pending=null;
            const chart=await loadLibrary(args.bundle);
            if(pending)continue;
            const config=JSON.stringify(args.config);
            if(args.spec===previousSpec && config===previousConfig)continue;
            const {data,layout}=JSON.parse(args.spec);
            neutralScene(layout);
            const labels=collectText(data,layout);
            renderedLanguage=language;
            applyInitialText(data,layout,labels);
            await chart.react(plot,data,layout,{...args.config,responsive:true});
            sourceText=labels;previousSpec=args.spec;previousConfig=config;errorMessage=null;
            statusLine.hidden=true;full.hidden=!document.fullscreenEnabled;modebarText();
        }
    } catch(error){
        library=null;errorMessage=error.message;statusLine.hidden=false;controls();
    } finally{
        drawing=false;
        if(pending)render();
    }
}
window.addEventListener("message",event=>{
    if(event.source!==parent)return;
    if(event.data?.type==="drive-appearance")appearance(event.data);
    if(event.data?.type==="streamlit:render"){pending=event.data.args;render();}
});
let settings={};
try{const host=parent.document.documentElement.dataset;settings={language:host.driveLang,tone:host.driveTone};}catch{}
appearance(settings);
if(window!==parent)parent.postMessage({type:"drive-appearance-request"},"*");
new ResizeObserver(()=>{
    if(plot._fullLayout && plot.clientWidth && plot.clientHeight)window.Plotly.Plots.resize(plot).catch(()=>{});
}).observe(document.body);
full.onclick=()=> (document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()).catch(()=>{});
document.addEventListener("fullscreenchange",controls);
for(const [type,message] of [["componentReady",{apiVersion:1}],["setFrameHeight",{height:400}]])
    parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...message},"*");
