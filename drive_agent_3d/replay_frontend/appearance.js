"use strict";

// Display preferences belong to the host. The replay clock and camera stay local.
const Appearance = (() => {
  const root = document.documentElement;
  const bindings = [];
  for (const node of document.querySelectorAll("[data-en],[data-en-title],[data-en-aria-label]")) {
    const bind = (attribute, english) => {
      if (!english) return;
      const chinese = attribute ? node.getAttribute(attribute) : node.textContent;
      bindings.push(language => {
        const value = language === "en" ? english : chinese;
        if (attribute) node.setAttribute(attribute, value);
        else node.textContent = value;
      });
    };
    bind(null, node.dataset.en);
    bind("title", node.dataset.enTitle);
    bind("aria-label", node.dataset.enAriaLabel);
  }
  function apply({language, tone}) {
    language = language === "en" ? "en" : "zh";
    tone = tone === "dark" || tone === "graphite" ? "dark" : "light";
    const languageChanged = language !== root.dataset.driveLang;
    if (!languageChanged && root.dataset.driveTone === tone) return;
    root.dataset.driveLang = language;
    root.dataset.driveTone = tone;
    root.lang = language === "en" ? "en" : "zh-CN";
    if (languageChanged) bindings.forEach(render => render(language));
    window.dispatchEvent(new CustomEvent("replay-appearance", {detail:{languageChanged}}));
  }
  let settings = {};
  try {
    const host = parent.document.documentElement.dataset;
    settings = {language:host.driveLang, tone:host.driveTone};
  } catch { /* A cross-origin host supplies its preferences by message. */ }
  apply(settings);
  window.addEventListener("message", event => {
    if (event.source === parent && event.data?.type === "drive-appearance") apply(event.data);
  });
  if (window !== parent) parent.postMessage({type:"drive-appearance-request"}, "*");
  return {
    text:(zh, en) => root.dataset.driveLang === "en" ? en : zh,
    frame:number => root.dataset.driveLang === "en" ? "Frame " + number : "第 " + number + " 帧"
  };
})();

// Only application-owned observation labels are localized. Sensor and model IDs pass through.
const observationLabels = {
  "验证集预测": "Validation predictions",
  "本机 GPU 推理": "Local GPU inference",
  "显示占用体素需要浏览器支持 WebGL 实例化渲染，请开启硬件加速。": "Voxel rendering requires WebGL instancing. Enable hardware acceleration and reload.",
  "当前浏览器未能启用 WebGL。请开启硬件加速并刷新。": "WebGL is unavailable. Enable hardware acceleration and reload.",
  "错分点（全部或指定类别）": "Misclassified points",
  "自车 · 箭头为车头方向": "Ego vehicle · arrow indicates heading",
  "该实例新增漏分点": "New misses on this instance",
  "漏分点（按真值）": "False negatives (ground truth)",
  "误检点（按预测）": "False positives (prediction)",
  "骑摩托车的人": "motorcyclist",
  "指定错分方向": "Selected confusion pair",
  "原始标注轨迹": "Ground-truth tracks",
  "模型预测轨迹": "Predicted tracks",
  "实测雷达回波": "Measured LiDAR returns",
  "缺少原始标注": "Missing ground truth",
  "其余原始点": "Other source points",
  "该帧其余点": "Other points in this frame",
  "未见该实例": "Instance absent",
  "点数不匹配": "Point count mismatch",
  "其他车辆": "other-vehicle",
  "其他地面": "other-ground",
  "交通标志": "traffic-sign",
  "高亮差异": "Highlighted differences",
  "锁定实例": "Tracked instance",
  "预测背景": "Prediction background",
  "反射强度": "Intensity",
  "原始标注": "Ground truth",
  "语义真值": "Ground truth",
  "新增漏分": "New misses",
  "自行车": "bicycle",
  "摩托车": "motorcycle",
  "骑车人": "bicyclist",
  "停车区": "parking",
  "人行道": "sidewalk",
  "最近的": "Nearest ",
  "标注框": "Ground-truth boxes",
  "预测框": "predicted boxes",
  "其余点": "Other points",
  "背景点": "Background points",
  "已修复": "Repaired",
  "目标框": "Boxes",
  "汽车": "car",
  "卡车": "truck",
  "行人": "person",
  "道路": "road",
  "建筑": "building",
  "围栏": "fence",
  "植被": "vegetation",
  "树干": "trunk",
  "地形": "terrain",
  "忽略": "Ignored",
  "纠正": "Corrected",
  "误检": "False positives",
  "漏分": "False negatives",
  "背景": "Background",
  "实例": "Instance",
  "目标": "Target",
  "可见": "Visible",
  "前方": "Front",
  "左前": "Front left",
  "右前": "Front right",
  "后方": "Rear",
  "左后": "Rear left",
  "右后": "Rear right",
  "杆": "pole"
};
const observationTerms = new RegExp(Object.keys(observationLabels).join("|"), "g");
function observationLabel(value) {
  if (!value || document.documentElement.dataset.driveLang !== "en") return value;
  const missing = /^缺少 (.+) 预测$/.exec(value);
  if (missing) return "Missing predictions: " + missing[1];
  return value.replace(observationTerms, term => observationLabels[term]);
}
function returnNote(value) {
  if (!value || document.documentElement.dataset.driveLang !== "en") return value;
  return value.replace(/完整显示 ([\d,]+) 点/, "$1 points displayed")
    .replace(/当前 ([\d,]+) 点/, "$1 current points").replace(/历史 (\d+) 次/, "$1 earlier scans")
    .replace(/后续 (\d+) 次/, "$1 later scans").replace("（后续扫描仅供离线观察）"," (later scans for offline review)")
    .replace("跨度 ", "Span ").replace(/缺少 (\d+) 个扫描文件/, "$1 missing scan files");
}
