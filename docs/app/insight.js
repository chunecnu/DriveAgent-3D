// Frame timing and occupancy come from the archived observations, never the canvas.
import {pct,pc,fmt,tagName} from './archive.js?v=122304';
import {esc,table} from './report.js?v=122304';
export function lifecycle(a,f,c,id){
 const tr=a.track(f,c,id),at=tr.findIndex(x=>x[0]===f);
 if(at<0)return null;
 let start=at,end=at;
 while(start>0&&a.continuous(tr[start-1][0],tr[start][0]))start--;
 while(end+1<tr.length&&a.continuous(tr[end][0],tr[end+1][0]))end++;
 const part=tr.slice(start,end+1),n=i=>a.frames[part[i][0]][1],time=i=>a.frames[part[i][0]][2];
 let hits=0,gt=0,flips=0,count=0,onset=-1,drop=-1,restored=-1,loss=-1,below=0,first=-1,longest=0,prev=null;
 const recovery=[],failures=[];
 for(const [i,r] of part.entries()){
  const tp=a.hits(r),ok=tp*2>=r[6],tags=a.tags(r);
  hits+=tp;gt+=r[6];
  if(tags.includes('occlusion')){
   drop=i;recovery.push({drop:n(i),before:part[i-1]?.[6],after:r[6]});
  }
  const last=recovery.at(-1);
  if(drop>=0&&i>drop&&last.restored==null&&tags.includes('reappear')){restored=i;last.restored=n(i);last.samples=[]}
  if(last?.samples&&last.samples.length<6)last.samples.push([n(i),r[6],tp,pct(tp,r[6])]);
  if(prev!=null&&prev!==ok)flips++;
  prev=ok;
  if(!ok){
   if(loss<0)loss=i;
   longest=Math.max(longest,++below);count=0;
  }else{
   if(first<0)first=i;
   below=0;count++;
   if(count===3){
    if(onset<0)onset=i-2;
    if(loss>=0)failures.push({low:n(loss),onset:n(i-2),confirmed:n(i),duration_s:+(time(i-2)-time(loss)).toFixed(4)});
   }
   if(count>=3)loss=-1;
   if(count>=3&&last?.samples&&last.stable==null&&n(i-2)>=last.restored){
    last.stable=n(i-2);last.confirmed=n(i);last.delay_s=+(time(i-2)-time(restored)).toFixed(4);
   }
  }
 }
 // A previous recovery is not proof of recovery after another drop.
 let low=at-start;
 while(low>=0&&a.hits(part[low])*2>=part[low][6])low--;
 let recoveryForFrame=null;
 if(low>=0){
  recoveryForFrame={lastLowThroughFrame:n(low),observedThrough:n(part.length-1),firstGood:null,onset:null,confirmed:null};
  let streak=0;
  for(let i=low+1;i<part.length;i++){
   if(a.hits(part[i])*2<part[i][6]){streak=0;continue}
   recoveryForFrame.firstGood??=n(i);
   if(++streak===3){recoveryForFrame.onset=n(i-2);recoveryForFrame.confirmed=n(i);break}
  }
 }
 return {recoveryForFrame,first:n(0),last:n(part.length-1),observations:part.length,firstGood:first<0?null:n(first),stableOnset:onset<0?null:n(onset),thresholdPct:50,minimumGoodFrames:3,
  hits,gt,flips,longestBelow50:longest,recall:pct(hits,gt),possibleOcclusion:recovery,confirmedRecoveries:failures};
}
function median(v){v.sort((a,b)=>a-b);return (v[(v.length-1)>>1]+v[v.length>>1])/2}
export function spatial(cloud,row,mi){
 if(!row||!cloud)return null;
 const [x,y,z,ids]=cloud,X=[],Y=[],Z=[],R=[],O=[];
 for(let j=0;j<ids.length;j++)if(ids[j]===row[3]&&cloud[4][j]===row[1]){
  X.push(x[j]);Y.push(y[j]);Z.push(z[j]);R.push(Math.hypot(x[j],y[j]));O.push(cloud[5+mi][j]===row[1]);
 }
 if(X.length!==row[6]||!X.length)return null;
 const near=median([...R]),left=median([...Y]),low=Math.min(...Z),height=Math.max(...Z)-low;
 const delta=cloud.slices?.get(row[3]);
 const keys=['下部','中部','上部','近侧','远侧','左侧','右侧'],a=keys.map(()=>[0,0]);
 for(let i=0;i<X.length;i++){
  const b=height?Math.min(2,Math.floor((Z[i]-low)*3/height)):1;
  const mask=(b+(R[i]<=near?4:0)+(Y[i]>=left?8:0))^(delta?.[i]??0);
  for(const j of [mask&3,mask&4?3:4,mask&8?5:6]){a[j][0]++;a[j][1]+=+O[i]}
 }
 return Object.fromEntries(keys.map((k,i)=>[k,{gt:a[i][0],fn:a[i][0]-a[i][1],recall:pct(a[i][1],a[i][0])}]));
}
export function showInstance(S){
 const {a,frame:f,c,id}=S,root=document.getElementById('insight'),r=a.one(f,c,id);
 root.hidden=id<0||r.absent;
 if(root.hidden)return;
 const run=lifecycle(a,f,c,id),parts=spatial(S.cloud,a.at(f,c,id),a.mi);
 const num=v=>v==null?'—':v.toFixed(2)+' m/s';
 const section=(label,value)=>'<div><span class="dsub">'+label+'</span><b>'+value+'</b></div>';
 root.innerHTML='<div class="dline dwide"><h2>目标轨迹与恢复</h2><span class="dsub">'+run.first+' – '+run.last+'　·　'+run.observations+' 次连续观测</span></div>'+
 '<div class="drunstats">'+section('水平距离',r.distance_m.toFixed(2)+' m')+section('目标速度',num(r.speed_mps))+section('接近速度',num(r.closing_mps))+section('最长低召回',run.longestBelow50+' 帧')+section('命中状态切换',run.flips+' 次')+section('轨迹召回率',pc(run.recall))+'</div>'+
 '<p class="dsub">'+(r.behavior.map(t=>tagName[t]||t).join(' · ')||'无行为标签')+'　连续 3 帧召回率 ≥ 50% 才确认稳定。位置、速度与遮挡均为观测估计。</p>'+
 (run.possibleOcclusion.length?table(['疑似遮挡','真值点数','点数恢复','稳定起点','确认帧','延迟'],run.possibleOcclusion.map(v=>[v.drop,(v.before??'—')+' → '+v.after,v.restored??'未观察到',v.stable??'未确认',v.confirmed??'—',v.delay_s==null?'—':v.delay_s+' s'])):'')+
 (parts?'<details><summary>查看当前实例的空间漏分分布</summary>'+table(['区域','真值点','漏分点','召回率'],Object.entries(parts).map(([label,v])=>[esc(label),fmt(v.gt),fmt(v.fn),pc(v.recall)]))+'<p class="dsub">高度三等分，左右与远近分别按横向坐标、水平距离的中位数切分。各方向不可相加。</p></details>':'');
}
