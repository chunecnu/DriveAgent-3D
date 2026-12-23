// Frame navigation has already executed when the answer request is prepared.
// Never resolve a relative seek again in the answer, or compare with a stale chat turn.
export function resolvedFrame(initial,after,p){
 if(!after||p.action!=='frame')return null;
 const to=after.frame??after.n,from=initial?.frame??initial?.n;
 const relative=p.frame==null?p.relative:null;
 if(to==null||relative!=null&&to!==from+relative||p.frame!=null&&to!==p.frame)
  throw Error('画面与本轮请求帧不一致，请在目标帧停稳后再问。');
 if(initial&&relative!=null&&(initial.scene!==after.scene||initial.uid!==after.uid||initial.category!==after.category))
  throw Error('切帧过程中目标已变化，请重新选择同一目标。');
 return {from,to,relative,executed:true};
}
export function evidenceLine(e){
 const t=e.resolvedFrame;
 if(!t)return '';
 const fields=['第 '+t.to+' 帧'];
 const c=e.current||e.selected;
 if(c?.absent)fields.push('缺少目标观测');
 else if(c?.models)fields.push('单帧 '+c.models[0].tp+' / '+c.gt,'多帧 '+c.models[1].tp+' / '+c.gt);
 else if(c?.gt!=null&&c.tp!=null)fields.push('命中 '+c.tp+' / '+c.gt);
 const v=e.projection;
 if(v?.offset!=null)fields.push('锚点 '+v.anchor,'偏移 '+v.offset.toFixed(3)+' m',v.inside?'带内':'带外');
 return fields.join('　·　');
}
export function attachEvidence(reply,e,answer){
 const line=evidenceLine(e);
 if(!line)return answer;
 const heading=document.createElement('div');heading.className='dframefacts';heading.textContent=line;
 reply.before(heading);
 const t=e.resolvedFrame;
 const claim=answer.match(/(?:当前(?:仍|已)?(?:切换|切|定位)?(?:至|到|是|为|在)?|切换?[到至]|已[到至])\s*第?\s*(\d+)\s*帧|(?:^|\n)\s*第\s*(\d+)\s*帧[，。·：:]|(?:current(?:ly)?(?:\s+at)?|moved to)\s+frame\s*#?(\d+)/i);
 // A wrong primary frame invalidates its quantitative explanation.
 if(claim&&Number(claim[1]??claim[2]??claim[3])!==t.to)
  return '文字解释与当前帧编号不一致，已隐藏。上方为本次工具实测值，展开可核对当前帧与相邻帧。';
 return answer;
}
