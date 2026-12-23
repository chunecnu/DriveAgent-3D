/** Read-only, point-count based analytics. No score comes from the viewport. */
const roots=['nuscenes','semantickitti'];
export const names={nuscenes:'nuScenes',semantickitti:'SemanticKITTI',waymo:'Waymo'};
export const fmt=x=>x==null?'—':Number(x).toLocaleString('en-US');
export const pct=(a,b)=>b?Math.round(a/b*10000)/100:null;
export const pc=x=>x==null?'—':Number(x).toFixed(2)+'%';
export const short=m=>m.split(' · epoch')[0].replaceAll(' · ',' ');
export const bands=['still','slow','normal','fast','rapid','unknown'];
export const bandName=['静止','低速','中速','高速','极高速','未知'];
export const tagName={approach:'相对接近',away:'远离',cross:'前方横穿候选',occlusion:'疑似车辆遮挡',reappear:'点数恢复',follow:'前方同向',opposite:'对向接近',enter:'进入前方',exit:'离开前方',start:'由静到动',stop:'由动到静',emerge:'近处出现',lateral:'横向移动',overtake:'超越候选',turn:'自车转向',crowd:'邻近同类',near_vehicle:'邻近车辆'};
export async function get(url,raw=false){
 const r=await fetch(url,{credentials:'omit',signal:AbortSignal.timeout(45000)});
 if(!r.ok)throw Error('数据载入失败 ('+r.status+')');
 if(url.split('?')[0].endsWith('.json'))return r.json();
 const file=new Response(r.body.pipeThrough(new DecompressionStream('gzip')));
 return raw?file.arrayBuffer():file.json();
}
const cache=new Map();
export function cached(url,raw=false){
 if(!cache.has(url)){
  cache.set(url,get(url,raw).catch(e=>{cache.delete(url);throw e}));
  if(cache.size>7)cache.delete(cache.keys().next().value);
 }
 return cache.get(url);
}
function metric(gt,predicted,tp){
 return {gt,predicted,tp,fn:gt-tp,fp:predicted-tp,precision:pct(tp,predicted),recall:pct(tp,gt),iou:pct(tp,gt+predicted-tp)};
}
export function summary(h,k){
 const result=[];let gt=0,hits=0,n=0,iou=0;
 for(let c=0;c<k;c++){
  let g=0,p=0;
  for(let i=0;i<k;i++){g+=h[c*k+i];p+=h[i*k+c]}
  const s=metric(g,p,h[c*k+c]);result.push(s);
  gt+=g;hits+=s.tp;
  if(s.iou!=null){n++;iou+=s.tp/(g+p-s.tp)}
 }
 return {rows:result,points:gt,accuracy:pct(hits,gt),miou:pct(iou,n)};
}
export function compile(buf,count,k){
 const src=new Uint32Array(buf),s=k*k,frames=new Uint32Array(count*s),offsets=new Uint32Array(count+1);
 let i=0;
 for(let f=0;f<count;f++){
  offsets[f]=i;
  const end=i+1+src[i];
  if(!Number.isSafeInteger(end)||end>src.length)throw Error("归档帧索引无效");
  while(++i<end){const code=src[i],index=code%8192;if(index<7*s)frames[f*s+index%s]+=code>>>13}
 }
 if(i!==src.length)throw Error('归档矩阵长度不匹配');
 offsets[count]=i;
 return {src,offsets,frames};
}
export async function load(ds,mi,notify=()=>{}){
 if(!roots.includes(ds))throw Error('仅限公开数据集');
 const base=(typeof WorkerGlobalScope==='undefined'?'./':'../')+'archive/'+ds+'/';
 const meta=await cached(base+'index.json');
 if(!meta.models[mi])mi=meta.default;
 const [frames,obj,cases,buf]=await Promise.all([cached(base+'frames.dap'),cached(base+'objects.dap'),cached(base+'cases'+mi+'.dap'),cached(base+'stats'+mi+'.dap',true)]);
 notify('正在校验逐帧证据…');
 return new Archive(meta,frames,obj,cases,buf,+mi);
}
export class Archive{
 constructor(meta,frames,obj,cases,buf,mi){
  this.m=meta;this.ds=meta.dataset;this.k=meta.names.length;this.mi=mi;this.frames=frames;this.obj=obj;this.cases=cases;
  this.model=meta.models[mi];this.actors=new Set(meta.actors);this.traffic=new Set(meta.traffic);
  this.table=compile(buf,meta.count,this.k);
  this.byFrame=frames.map(()=>[]);this.tracks=new Map();
  for(const row of obj.rows){
   this.byFrame[row[0]].push(row);
   const key=this.key(row[0],row[1],row[2]);
   if(!this.tracks.has(key))this.tracks.set(key,[]);
   this.tracks.get(key).push(row);
  }
  const chk=this.aggregate(frames.map((_,i)=>i));
  if(chk.points!==meta.summaries[mi].points||Math.abs(chk.miou-meta.summaries[mi].miou)>.0051)throw Error('完整性检查失败');
 }
 key(f,c,id){return [this.frames[f][0],c,id].join('/')}
 track(f,c,id){return this.tracks.get(this.key(f,c,id))||[]}
 at(f,c,id){return this.byFrame[f]?.find(r=>r[1]===c&&r[2]===id)}
 hist(row,mi=this.mi){
  const out=Array(this.k).fill(0);
  for(const num of row[7][mi])out[num%this.k]=Math.floor(num/this.k);
  return out;
 }
 hits(row,mi=this.mi){
  const num=row[7][mi].find(v=>v%this.k===row[1]);
  return num?Math.floor(num/this.k):0;
 }
 tags(row){return this.obj.tags.filter((_,j)=>row[10]&(1<<j))}
 distribution(h){return h.map((a,i)=>[this.m.names[i],a]).filter(a=>a[1]).sort((a,b)=>b[1]-a[1])}
 one(f,c,id=-1,mi=this.mi){
  const [scene,n,t,framePointCount]=this.frames[f];
  const basic={scene,frame:n,category:this.m.names[c],model:this.m.models[mi],framePointCount};
  if(id<0){
   if(mi!==this.mi)return null;
   const m=this.frameMat(f);
   return {...basic,...summary(m,this.k).rows[c],predictions:this.distribution(Array.from(m.slice(c*this.k,(c+1)*this.k)))};
  }
  const r=this.at(f,c,id);
  if(!r)return {...basic,uid:this.obj.uids[id],absent:true};
  const h=this.hist(r,mi),tp=h[c],gt=r[6];
  return {...basic,uid:this.obj.uids[id],gt,tp,fn:gt-tp,recall:pct(tp,gt),predictions:this.distribution(h),x:r[4],y:r[5],
   distance_m:+Math.hypot(r[4],r[5]).toFixed(6),speed_mps:r[8],closing_mps:r[9],longitudinal_mps:r[14],lateral_mps:r[15],quality:r[16],state:r[11],behavior:this.tags(r),ego:r[12],time:t};
 }
 frameMat(f){const s=this.k*this.k;return this.table.frames.subarray(f*s,(f+1)*s)}
 aggregate(ids){
  const s=this.k*this.k,H=new Float64Array(s*16),m=new Float64Array(s);
  const {src,offsets}=this.table;
  for(const f of ids)for(let i=offsets[f]+1;i<offsets[f+1];i++){const num=src[i];H[num%8192]+=num>>>13}
  for(let j=0;j<s*7;j++)m[j%s]+=H[j];
  const grouped=this.m.groups.map((_,g)=>summary(H.subarray(g*s,(g+1)*s),this.k).rows);
  return {...summary(m,this.k),grouped,matrix:m};
 }
 scope(q){
  const scenes=new Set(q.scenes||[]);
  const ids=[];
  this.frames.forEach(([s,n],i)=>{if((!scenes.size||scenes.has(s))&&n>=(q.lo??0)&&n<=(q.hi??Infinity))ids.push(i)});
  return ids;
 }
 continuous(a,b){const x=this.frames[a],y=this.frames[b];return x[0]===y[0]&&y[1]===x[1]+1&&y[2]>x[2]&&y[2]-x[2]<=this.m.gap}
 match(r,q){
  if(!r)return false;
  const d=Math.hypot(r[4],r[5]);
  if(q.minSpeed!=null&&(r[8]==null||r[8]<q.minSpeed)||q.maxSpeed!=null&&(r[8]==null||r[8]>=q.maxSpeed))return false;
  if(q.direction){
   const side=Math.abs(r[5])>Math.abs(r[4]);
   const face=side?(r[5]>0?'left':'right'):(r[4]>=0?'front':'rear');
   if(q.direction==='sides'?!side:face!==q.direction)return false;
  }
  return d>=(q.near??0)&&d<(q.far??Infinity)&&r[6]>=(q.points??1)&&r[6]<=(q.maxPoints??Infinity)
   &&(!q.behavior||!!(r[10]&(1<<this.obj.tags.indexOf(q.behavior))))&&(q.speed==='moving'?bands.slice(1,5).includes(r[11]):!q.speed||q.speed===r[11])
   &&(!q.front||r[4]>0)&&(!q.uid||this.obj.uids[r[2]].startsWith(String(q.uid)))
 }
 grouped(ids,c,q={}){
  const bins=new Map(),cuts=[5,10,20,50,100,Infinity];
  for(const f of ids)for(const r of this.byFrame[f]){
   if((c>=0&&r[1]!==c)||!this.match(r,q))continue;
   const dist=Math.hypot(r[4],r[5]),d=[10,20,30,40,50,70,Infinity].findIndex(b=>dist<b),density=cuts.findIndex(b=>r[6]<=b);
   for(const key of ['density'+density,'speed'+r[11],d+'/'+density,'joint/'+d+'/'+density+'/'+r[11]]){
    let b=bins.get(key);if(!b)bins.set(key,b={gt:0,tp:0,allMissed:0,observations:0});
    const hits=this.hits(r);b.gt+=r[6];b.tp+=hits;b.observations++;b.allMissed+=Number(!hits);
   }
  }
  for(const b of bins.values()){b.recall=pct(b.tp,b.gt);b.fn=b.gt-b.tp;b.pointMissPct=pct(b.fn,b.gt);b.missRate=pct(b.allMissed,b.observations)}
  return Object.fromEntries(bins);
 }
 search(ids,q={}){
  const chosen=new Set(ids),out=[],tab=q.tab||'events',cls=q.c??-1;
  const anyCondition=q.minSpeed!=null||q.maxSpeed!=null||q.direction||q.near||q.far!=null||q.points||q.maxPoints||q.front||q.behavior||q.speed||q.uid;
  const min=q.minFrames||1;
  const add=e=>{
   if(e.b-e.a+1<min)return;
   if(q.to>=0){
    let count=0;
    for(let f=e.a;f<=e.b;f++){
     const r=this.at(f,e.c,e.id);
     if(e.id>=0)count+=r?this.hist(r)[q.to]:0;
     else count+=this.frameMat(f)[e.c*this.k+q.to];
    }
    if(!count)return;e.confused=count;
   }
   e.duration=this.frames[e.b][2]-this.frames[e.a][2];
   out.push(e);
  };
  if(['motion','severity','common'].includes(tab)||q.rule===17){
   for(const tr of this.tracks.values()){
    const c=tr[0][1],id=tr[0][2];if((cls>=0&&c!==cls)||q.classes&&!q.classes.includes(c)||(q.rule!==17&&!this.traffic.has(c)))continue;
    let part=[];
    const flush=()=>{
     if(!part.length)return;
     const see=part.filter(x=>this.match(x.r,q));
     if(see.length&&part.length>=min){
      let worst=part.reduce((a,x)=>x.loss>a.loss||x.loss===a.loss&&x.err>a.err?x:a);
      let sustained=-1,exposure=-1,start=null,startX=null,p=3,gt=0,err=0,lost=0;
      for(const x of part){
       const r=x.r,t=this.frames[r[0]][2],major=x.lost*2>r[6],enough=major&&r[6]>=10;
       gt+=r[6];err+=x.err;lost+=x.lost;
       if(enough){start=start??t;sustained=Math.max(sustained,t-start)}else start=null;
       if(enough&&r[4]>0&&r[4]<=30&&Math.abs(r[5])<=2&&r[12]==='driving'&&r[9]!=null&&r[9]>=.5){
        startX=startX??t;exposure=Math.max(exposure,t-startX);
       }else startX=null;
       p=Math.min(p,major?1:x.lost||x.cross?2:3);
      }
      if(exposure>=.5)p=0;
      const hist=Array(this.k).fill(0);
      for(const x of part)for(const code of x.r[7][this.mi])hist[code%this.k]+=Math.floor(code/this.k);
      hist[c]=0;
      const main=Math.max(...hist),major=this.m.names.filter((_,j)=>hist[j]===main).join('/');
      let rank;
      if(tab==='severity'){
       const focus=p===0?part.filter(({r,lost})=>r[6]>=10&&lost*2>r[6]&&r[4]>0&&r[4]<=30&&Math.abs(r[5])<=2&&r[12]==='driving'&&r[9]>=.5):part;
       worst=focus.reduce((u,v)=>v.lost/v.r[6]>u.lost/u.r[6]||v.lost/v.r[6]===u.lost/u.r[6]&&(v.loss>u.loss||v.loss===u.loss&&v.r[6]>u.r[6])?v:u);
      }else if(tab==='motion'){
       const r=worst.r,d=Math.hypot(r[4],r[5]),tags=this.tags(r);
       rank=(d<10?3:d<20?2:d<30?1:0)+2*Number(r[4]>0&&Math.abs(r[5])<=2)+Number(r[9]>=1)+
        2*Number(tags.includes('enter')||tags.includes('cross'))+Number(/person|pedestrian|bicycl|motorcycl/.test(this.m.names[c]))+
        2*Number(this.frames[part.at(-1).r[0]][2]-this.frames[part[0].r[0]][2]>=.5)+Number(worst.loss===1);
      }
      if((!q.sustained||sustained>=.5)&&(q.priority==null||p===q.priority)){
       add({a:part[0].r[0],b:part.at(-1).r[0],f:worst.r[0],c,id,gt,err,lost,major,main,rank,priority:p,sustained,exposure,bits:q.rule===17?65536:0,raw:1});
      }
     }
     part=[];
    };
    for(const r of tr){
     if(!chosen.has(r[0])||(q.strict||tab==='motion'||q.rule===17)&&!this.match(r,q)||(tab==='common'&&(!this.match(r,q)||Math.hypot(r[4],r[5])>=(q.far??30)))){flush();continue}
     if(part.length&&!this.continuous(part.at(-1).r[0],r[0]))flush();
     const hits=this.hits(r);
     if(q.complete?hits>0:q.rule===17?hits>=r[6]:tab==='common'?r[7].some(v=>v.some(code=>this.actors.has(code%this.k))):tab==='motion'?hits*2>=r[6]:hits*2>r[6]){flush();continue}
     let lost=0,cross=0;
     const family=i=>/^(person|pedestrian)$/.test(this.m.names[i])?0:/^(bicyclist|motorcyclist)$/.test(this.m.names[i])?1:/^(bicycle|motorcycle)$/.test(this.m.names[i])?2:3;
     for(const code of r[7][this.mi])if(!this.actors.has(code%this.k))lost+=Math.floor(code/this.k);else if(family(code%this.k)!==family(c))cross+=Math.floor(code/this.k);
     part.push({r,lost,cross,loss:1-hits/r[6],err:r[6]-hits});
    }
    flush();
   }
  }else{
   let episode;
   const flush=()=>{
    if(!episode)return;
    const e=episode;episode=null;
    let worst=-1,match=!anyCondition;
    for(let f=e.a;f<=e.b;f++){
     const r=this.at(f,e.c,e.id);if(!r)continue;
     const gt=r[6],err=gt-this.hits(r);
     match=match||this.match(r,q);
     e.gt+=gt;e.err+=err;
     if(err/gt>worst||err/gt===worst&&err>e.peak){worst=err/gt;e.peak=err;e.f=f}
    }
    if(match)add(e);
   };
   for(const [a,b,f,c,id,bits,err,gt,major,kind,priority,score] of this.cases){
    if((cls>=0&&c!==cls)||q.classes&&!q.classes.includes(c)||!chosen.has(a)||!chosen.has(b)||(q.rule&&!(bits&(1<<(q.rule-1)))))continue;
    if(q.strict&&anyCondition){
     if(id<0)continue;
     let ok=true;for(let i=a;i<=b;i++)if(!this.match(this.at(i,c,id),q)){ok=false;break}
     if(!ok)continue;
    }
    if(tab==='raw'){
     if(anyCondition&&(id<0||!this.match(this.at(f,c,id),q)))continue;
     add({a,b,f,c,id,bits,err,gt,major,kind,priority,score,raw:1});continue;
    }
    if(id<0)continue;
    if(!episode||this.frames[episode.a][0]!==this.frames[a][0]||episode.id!==id||episode.c!==c||a>episode.b){
     flush();episode={a,b,f,c,id,bits,err:0,gt:0,priority,raw:0};
    }
    episode.raw++;episode.b=Math.max(b,episode.b);episode.bits|=bits;
   }
   flush();
  }
  const by={frames:(x,y)=>(y.b-y.a)-(x.b-x.a),time:(x,y)=>x.a-y.a,priority:(x,y)=>tab==='motion'?y.rank-x.rank:x.priority-y.priority||y.sustained-x.sustained,near:(x,y)=>this.distance(x)-this.distance(y),errors:(x,y)=>(y.confused??y.err)-(x.confused??x.err)};
  return out.sort((a,b)=>(by[q.order]||by.errors)(a,b)||b.err-a.err||a.f-b.f);
 }
 distance(e){const r=this.at(e.f,e.c,e.id);return r?Math.hypot(r[4],r[5]):Infinity}
 describe(e){
  const frames=this.frames;
  return {scene:frames[e.f][0],first:frames[e.a][1],last:frames[e.b][1],worst:frames[e.f][1],category:this.m.names[e.c],uid:this.obj.uids[e.id]??null,frames:e.b-e.a+1,
    duration_s:+e.duration.toFixed(4),points:e.gt,errors:e.err,static:e.lost,main:e.main?e.major:undefined,mainPoints:e.main,rank:e.rank,confused:e.confused,review:e.priority,raw:e.raw,kind:e.kind,
    sustained_s:e.sustained>=0?e.sustained:null,rules:this.m.rules.filter((_,i)=>e.bits&(1<<i))};
 }
}
