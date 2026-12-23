const dict={
 '项目首页':'Home','分析工作台':'Workbench','分割报告':'Segmentation report','诊断报告':'Report','项目资料':'Project','石墨':'Graphite','浅灰':'Light',
 '点云分割 Bad Case 分析 · nuScenes':'LiDAR failure analysis · nuScenes','五个模型都漏掉了':'Five models missed','同一名行人':'one pedestrian',
 '连续 18 帧，行人被分成了人造物或植被。':'For 18 frames, the models saw structures or vegetation.',
 '从原始点云开始，逐帧核对五份预测。':'Inspect the LiDAR and compare all five predictions.',
 '进入分析工作台':'Explore the evidence','查看报告':'Read report','拖动旋转':'Drag to rotate','三套验证归档合计':'Three validation archives','帧':'frames','有效点':'valid points','类诊断规则':'diagnostic filters','个行人失效事件':'pedestrian events',
 '快捷实例':'Quick reviews','全部':'All','复核':'Inspect','自定义分析':'Custom analysis','从完整公开归档开始':'Open the public archive',
 '自选模型、类别、场景与帧段':'Choose models, classes, scenes and frames','打开工作台':'Open workbench',
 '五组预测都漏掉了这名行人吗？':'Did all five models miss this pedestrian?','骑行者为何被错分为摩托车骑手？':'Cyclist classified as a motorcyclist','疑似遮挡后，识别何时恢复？':'When did recognition recover?',
 '只看到两个点，能确认行人横穿吗？':'Are two points enough to identify a crossing?','接近自车时，轿车被分成了什么？':'What did the approaching car become?','哪些动静态错分应优先复核？':'Which semantic errors matter most?',
 '把重复片段归并为行人事件':'Consolidate pedestrian incidents','同一行人连续 18 帧漏分':'18 consecutive missed observations',
 '共同失效 8.35 秒 · 5 组预测':'8.35 s · 5 models','683 个点被判为摩托车骑手':'683 points labeled motorcyclist','稳定恢复比点数恢复晚 3 帧':'Stable recovery lagged by 3 frames','横向轨迹与稀疏目标':'Lateral movement and sparse returns',
 '车辆的相对接近速度':'Relative closing speed','区分交通参与者与环境':'Road users vs. surroundings','原始片段与归并事件':'Raw clips and merged events','从整段回到最差帧':'Find the worst frame',
 '保存案例':'Save case','并排':'Side by side','上下':'Stack','专注视图':'Focus','场景与帧段':'Scenes and frames','生成报告':'Create report','事件分析':'Events','动态目标':'Motion','动静态错分':'Semantic impact',
 '跨模型共性':'Shared failures','错误案例':'Cases','分组统计':'Groups','总览':'Overview','案例库':'Saved','全部诊断规则':'All rules','全部行为':'All behaviors','全部速度':'All speeds',
 '按错误点数':'By errors','按持续帧数':'By duration','按原始帧号':'By frame','按最近距离':'By distance','按复核优先级':'By priority','更多条件':'More filters','整段回放':'Play selection','最差帧':'Worst frame','复制定位链接':'Copy link','图层':'Layers','三维':'3D','俯视':'BEV','聚焦目标':'Focus','真值':'GT','预测':'Prediction','正误对照':'Compare','整帧错误':'All errors','多模型差异':'Disagreement','漏分':'Missed','命中':'Correct','背景':'Context','诊断 Agent':'Analysis Agent','逐帧召回率':'Recall by frame','核对当前帧和前后两帧':'Check this frame and its neighbors','哪个速度区间漏分最多？':'Which speed band has the most misses?','全库检索最严重的 5 个行人事件':'Find the 5 worst pedestrian events','返回工作台':'Back to workbench',
 '案例判断':'Findings','关键帧证据':'Key frames','复核清单':'Review queue','复现条件':'Reproduction','分组与混淆':'Slices and confusion','上一页':'Previous','下一页':'Next','目标':'Object','类别':'Class','场景':'Scene','时长':'Duration','错误点':'Errors','定位':'Locate','查看':'Open','精确率':'Precision','召回率':'Recall','误报':'False positives','真值点':'GT points','点云密度':'Density','目标速度':'Speed','距离':'Distance','方位':'Direction','高度':'Height','逐帧':'Frames','混淆矩阵':'Confusion','距离 × 密度':'Distance × density','原始帧':'Frame','帧段':'Frames','类型 / 证据':'Type / evidence','全选':'All','清空':'Clear','应用':'Apply','完整点云':'Full point cloud','相对轨迹':'Relative track','任意错分去向':'Any prediction','模型':'Model','15.54 亿':'1.554 B','项目资料与原版实例':'Documentation & examples'
};
Object.assign(dict,{'感知回放':'Perception replay','语义分割':'Segmentation','联合感知':'Fusion','检测对照':'Detections','单目标跟踪':'Tracking','3D 占用':'3D occupancy','4D 占用':'4D forecast','场景问答':'Scene Q&A','场景 Agent':'Scene Agent','框选':'Select','多场景与帧段':'Scenes and frames','检测类别':'Detection classes','置信度':'Confidence','匹配半径 m':'Radius (m)','全部类别':'All classes','当前 IoU':'Frame IoU','合并 IoU':'Pooled IoU','目标轨迹与恢复':'Track and recovery','水平距离':'Distance','目标速度':'Speed','接近速度':'Closing speed','最长低召回':'Longest low recall','命中状态切换':'State changes','轨迹召回率':'Track recall','查看当前实例的空间漏分分布':'Spatial distribution of missed points','疑似遮挡':'Possible occlusion','真值点数':'GT points','点数恢复':'Points returned','稳定起点':'Stable onset','确认帧':'Confirmation','延迟':'Delay','离开':'Back','上一页':'Previous','下一页':'Next','区域':'Region','上部':'Upper','中部':'Middle','下部':'Lower','左侧':'Left','右侧':'Right','近侧':'Near','远侧':'Far','三维':'3D','俯视':'BEV','追问':'Follow up','仅真值框':'GT only','仅预测框':'Predictions only','真值与预测':'GT + predictions','真值框':'GT boxes','隐藏框':'Hide boxes','诊断 Agent':'Diagnostic Agent','聚焦':'Focus','原始帧':'Frame','占用体素':'Occupied cells','点云标注与空间位置':'LiDAR labels and positions'});
const reverse=Object.fromEntries(Object.entries(dict).map(([k,v])=>[v,k]));
export function translate(root,en){
 document.documentElement.lang=root.lang=en?'en':'zh-CN';
 document.getElementById('lang').textContent=en?'中文':'EN';
 document.getElementById('dvtext').placeholder=en?'Ask about the current frame or search all scenes…':'查询归档，或追问当前帧…';
 const tree=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);let n;
 while((n=tree.nextNode())){
  const value=n.nodeValue.trim();if(!value||n.parentElement.closest('#dvturn,#tturn,pre'))continue;
  const d=en?dict:reverse;
  if(Object.hasOwn(d,value))n.nodeValue=n.nodeValue.replace(value,d[value]);
 }
}
