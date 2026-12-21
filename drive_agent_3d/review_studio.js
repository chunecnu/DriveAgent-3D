(() => {
  if (window.driveReviewStudio) { window.driveReviewStudio(); return; }
  const root = document.documentElement;
  const one = (selector, parent=document) => parent?.querySelector(selector);
  const all = (selector, parent=document) => Array.from(parent.querySelectorAll(selector));
  const tr = (zh,en) => root.dataset.driveLang === 'en' ? en : zh;
  const set = (el,text) => { if (el && el.textContent !== text) el.textContent = text; };
  const panel = '.st-key-drive_assistant,.st-key-qa_console';
  const frame = () => one('.st-key-drive_replay_surface iframe');
  let currentFrame, openScene = false, next = 0, previousPage = '';
  function fields() {
    return all('.st-key-scene_fields [data-testid=stSelectbox],.st-key-scene_fields [data-testid=stNumberInput],.st-key-scene_fields [data-testid=stMultiSelect]').map(box => {
      const label = one('label',box)?.textContent.trim();
      const value = one('input',box)?.value || all('[data-baseweb=tag]',box).map(el=>el.textContent).join(', ');
      return [label,value];
    }).filter(row=>row.every(Boolean));
  }
  const metadata = () => all('.studio-metadata div').map(el=>[one('dt',el).textContent,one('dd',el).textContent]);
  function sceneInfo(){
    const selected = fields(), meta = metadata();
    const value = (pattern,rows=selected) => rows.find(([key])=>pattern.test(key))?.[1];
    const sequence = value(/序列|Sequence/i);
    const scan = value(/^扫描$|^Scans?$/i,meta);
    const active = currentFrame?.sender===frame()?.contentWindow ? currentFrame : null;
    const scene = active?.scene || value(/场景|scene|segment/i) || one('.fusion-heading h2')?.textContent;
    const first = value(/起始帧|关键帧|帧号|Start|Keyframe|Frame|scan/i);
    const count = value(/帧数|Count|Frames|length/i);
    const title = sequence ? tr('序列 ','Seq. ') + sequence.split(' · ')[0] : scene || selected[0]?.[1] || tr('场景与帧段','Scene and frames');
    const badge = sequence?.split(' · ')[1] || value(/划分|split/i) || '';
    const car = value(/首帧车辆|initial vehicle|first.frame (car|vehicle)/i)?.split(' · ')[1];
    const frameText = /^\d+$/.test(first) ? tr('第 '+first+' 帧','Frame '+first) : first;
    const range = active?.sceneCount ? (active.sceneCount+tr(" 个场景"," scenes")+" · "+active.position) : scan || (car ? '#'+car : '') || (first ? frameText + (count ? '  ×  '+count : '') : selected.slice(1,3).map(r=>r[1]).join(' · '));
    const source = value(/^来源$|^分割依据$|^Source$|Segmentation source/i,meta) || value(/着色|来源|图层|Source|Layer/i);
    const bar = one('.studio-scene');
    if(bar){
      set(one('strong',bar),title); set(one('[data-scene-edit] span',bar),badge);
      set(one('code',bar),range.replace(/^(\d+)–\1$/,'$1'));
      one('[data-scene-edit]',bar).title = [tr('场景与帧段','Scene and frames'), title,range].join(' · ');
      one('[data-scene-edit]',bar).setAttribute('aria-expanded',String(openScene));
      const layer = one('[data-scene-layers]',bar);
      layer.hidden = !!one('[data-drive-section=layers]')?.hidden;
      set(one('span',layer),source||tr('图层','Layers'));
    }
    return {meta,selected,title,range};
  }
  function details(){
    const {meta,selected,title,range} = sceneInfo();
    const cloud = frame();
    const info = cloud && currentFrame?.sender === cloud.contentWindow ? currentFrame : null;
    const label = (info ? info.label : range) || one('.fusion-heading span')?.textContent || '';
    for(const nav of all('.studio-chat')){
      const context = one('.chat-context',nav);
      const subject = title===tr('场景与帧段','Scene and frames') ? '' : title;
      set(context,[subject,label].filter(Boolean).join('  ·  '));
      context.title = context.textContent;
      const list = one('.chat-details',nav);
      if(list.hidden) continue;
      const rows = [...selected,...meta.filter(([key])=>!selected.some(([name])=>key===name))];
      if(info) {
        rows.unshift([tr('当前画面','Current frame'),info.label],[tr('回放位置','Position'),info.position]);
        if(info.points) rows.push([tr('当前帧点数','Frame points'),info.points]);
        if(info.boxes) rows.push([tr('目标框','Boxes'),info.boxes]);
        if(info.summary) rows.push([tr('当前结果','Result'),info.summary]);
      }
      const heading = one('.fusion-heading span')?.textContent;
      if (heading) rows.unshift([tr('回放窗口','Replay'),heading]);
      const signature=JSON.stringify(rows);
      if(list.dataset.signature!==signature) {
        list.dataset.signature=signature;
        list.replaceChildren();
        for(const [key,value] of rows){
          const dt=document.createElement('dt'),dd=document.createElement('dd');
          dt.textContent=key;dd.textContent=value;list.append(dt,dd);
        }
      }
    }
  }
  function closeMenu(nav) {
    one('.chat-index',nav).hidden=true;
    one('[data-chat-examples]',nav)?.setAttribute('aria-expanded','false');
  }
  function tab(nav,mode) {
    const box = nav.closest(panel);
    box.dataset.chatTab=mode;
    for(const b of all('[data-chat-tab]',nav)) b.setAttribute('aria-pressed',String(b.dataset.chatTab===mode));
    one('.chat-details',nav).hidden=mode!=='details';
    closeMenu(nav);
    details();
  }
  function focusComposer(box) {
    const nav=one('.studio-chat',box);
    if(nav) tab(nav,'chat');
    const textarea=one('[data-testid=stChatInput] textarea',box);
    if(textarea)textarea.focus();
    else document.dispatchEvent(new Event('drive-focus-composer'));
  }
  function actions(host,nav) {
    // Native chat and the replay component share the same server-backed model selector.
    let group = one('.compose-actions',host);
    if(!group) {
      group=document.createElement('div');group.className='compose-actions';
      for (const name of ['examples','model']){
        const b=document.createElement('button');b.type='button';b.dataset.compose=name;group.append(b);
      }
      host.append(group);
    }
    const plus=group.firstElementChild,model=group.lastElementChild;
    set(plus,'+');plus.title=tr('插入示例指令','Example prompts');
    plus.setAttribute('aria-label',plus.title);
    set(model,nav.dataset.model.replace(/^gpt-/,'GPT-'));
    model.hidden=!nav.dataset.model;model.title=tr('选择对话模型','Choose chat model');
  }
  function showExamples(box, casesOnly=false) {
    if(!box)return;
    const nav=one('.studio-chat',box);
    if(!nav)return;
    const list=one('.chat-index',nav);
    const kind=casesOnly?'cases':'examples';
    if(!list.hidden && list.dataset.kind===kind){closeMenu(nav);return;}
    tab(nav,'chat');list.dataset.kind=kind;
    list.replaceChildren();
    if(!casesOnly){
      const label=document.createElement('small');
      label.textContent=tr('示例提问 · 点击填入','Prompts · Click to insert');
      list.append(label,...all('[data-drive-prompt]',box).map(b=>b.cloneNode(true)));
    }
    const source=one('.example-source',nav);
    if(source)list.append(...Array.from(source.children,b=>b.cloneNode(true)));
    list.hidden=!list.childElementCount;
    list.scrollTop=0;
    one('[data-chat-examples]',nav)?.setAttribute('aria-expanded',String(!list.hidden));
    list.querySelector('button')?.focus({preventScroll:true});
  }
  function pickModel() {
    if(root.dataset.driveDrawer) one('[data-drive-close]')?.click();
    const settings=one('.st-key-studio_settings button');
    if(!settings)return;
    if(!one('.st-key-agent_model_selection'))settings.click();
    // The popover can mount after the model catalogue has finished loading.
    const timeout=performance.now()+10000;
    function wait() {
      const node=one('.st-key-agent_model_selection input');
      if(node){
        node.scrollIntoView({block:'nearest'});
        if(node.getAttribute('aria-expanded')!=='true'){
          const toggle=one('.st-key-agent_model_selection button[aria-haspopup=listbox]');
          (toggle || node).click();
        }
        return;
      }
      if(timeout > performance.now())setTimeout(wait,100);
    }
    setTimeout(wait,80);
  }
  // Only compact text and button rows can share the top area with the chat column.
  // A full-width table, expanded fields, warning or progress bar starts a separate row.
  function headerSpace(split) {
    const container=one('[data-testid=stMainBlockContainer]>[data-testid=stVerticalBlock]');
    if(!container || openScene)return false;
    let found=false;
    for(const row of container.children) {
      if(row.contains(split))return found;
      if(!row.offsetHeight)continue;
      if(one('.studio-scene,.fusion-heading',row)){found=true;continue;}
      if(!found || !one(':scope > [data-testid=stMarkdown],:scope > [data-testid=stHorizontalBlock]:has([data-testid=stButton])',row))return false;
      if(!row.dataset.studioSummary)row.dataset.studioSummary="true";
    }
    return false;
  }
  function refresh(){
    next=0;
    const page=['header_dataset','header_tasks'].map(k=>one('.st-key-'+k+' input')?.value||'').join('/');
    if(page!==previousPage) {openScene=false;currentFrame=null;previousPage=page;}
    details();
    for(const nav of all('.studio-chat')){
      const box=nav.closest(panel); if(!box)continue;
      if(one('.chat-details',nav)?.hidden && box.dataset.chatTab==='details')delete box.dataset.chatTab;
      const host=one('[data-testid=stChatInput]',box);
      if(host)actions(host,nav);
      one('[data-chat-history]',nav).disabled=!one('[data-chat-user]',box);
    }
    const assistant=one('.st-key-drive_assistant'),split=one('.st-key-drive_split');
    if(assistant&&split) {
      const clear=headerSpace(split);
      const top=split.getBoundingClientRect().top+one('[data-testid=stMain]').scrollTop;
      const offset=top-parseFloat(getComputedStyle(root).getPropertyValue('--wb-head'));
      const lift = clear && 280 >= offset && offset>0 ? Math.round(offset) : 0;
      split.style.setProperty('--studio-lift',lift+'px');
      const surface=one('.st-key-drive_scene_resize',split);
      const inset=surface ? surface.getBoundingClientRect().top-split.getBoundingClientRect().top : 0;
      split.style.setProperty('--studio-headroom',Math.max(0,Math.round(offset + inset))+'px');
      split.style.setProperty('--studio-chat-inset',Math.max(0,Math.round(offset-lift))+'px');
    }
  }
  function schedule(){ if(!next) next=requestAnimationFrame(refresh); }
  window.driveReviewStudio=schedule;
  document.addEventListener('drive-compose-action',e=>{
    if(e.detail==='model')pickModel();
    else if(e.detail==='examples')showExamples(one(panel));
  });
  document.addEventListener('click',e=>{
    const btn=e.target.closest?.('button');
    const nav=btn?.closest('.studio-chat');
    const box=btn?.closest(panel);
    if(btn?.hasAttribute('data-scene-edit')) {
      openScene=!openScene;
      btn.setAttribute("aria-expanded",String(openScene));schedule();
    }
    if(btn?.hasAttribute('data-scene-layers')) one('[data-drive-section=layers]')?.click();
    if(nav && btn.dataset.chatTab)tab(nav,btn.dataset.chatTab);
    if(nav && btn.hasAttribute('data-chat-compose')) focusComposer(box);
    if(nav && btn.hasAttribute('data-chat-examples')){
      showExamples(box,true);
    }
    if(nav && btn.hasAttribute('data-chat-history')){
      const list=one('.chat-index',nav);
      if (!list.hidden && list.dataset.kind==='history'){closeMenu(nav);return;}
      tab(nav,'chat');list.replaceChildren();list.dataset.kind='history';
      for(const item of all('[data-testid=stChatMessage]:has([data-chat-user])',box).reverse()){
        const row=document.createElement('button');row.type='button';
        const prompt=all('[data-testid=stMarkdownContainer]',item).find(node=>!node.closest('[data-testid=stCaptionContainer]'));
        row.textContent=prompt?.textContent || item.innerText;
        row.onclick=()=>{closeMenu(nav);item.scrollIntoView({block:'nearest'});};
        list.append(row);
      }
      list.hidden=false;
    }
    if(btn?.dataset.vehicle){
      const on=btn.getAttribute("aria-pressed")!=="true";
      if(btn.dataset.vehicle==="isolate")btn.setAttribute("aria-pressed",String(on));
      frame()?.contentWindow?.postMessage({type:"driveagent:vehicle",action:btn.dataset.vehicle,on},location.origin);
    }
    if(btn?.dataset.compose==='model')pickModel();
    if(btn?.dataset.compose==='examples')showExamples(box);
    if(nav && btn.matches('[data-drive-prompt],[data-drive-example]')) closeMenu(nav);
    if(!nav && !btn?.dataset.compose && !e.composedPath().some(x=>x.dataset?.compose)) {
      for(const menu of all('.studio-chat'))closeMenu(menu);
    }
    schedule();
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape')one('[data-maximized]')?.removeAttribute('data-maximized');
    if(e.key!=='Escape' ||one('[role=listbox],[role=dialog]'))return;
    for(const menu of all('.studio-chat')){
      if (one('.chat-index',menu)?.contains(document.activeElement)) one('[data-chat-examples]',menu)?.focus();
      closeMenu(menu);
    }
    if(openScene){openScene=false;schedule();}
  });
  window.addEventListener('message',e=>{
    if(e.data?.type!=='driveagent:review' || frame()?.contentWindow!==e.source)return;
    currentFrame={...e.data,sender:e.source};
    one('[data-vehicle=isolate]')?.setAttribute('aria-pressed',String(!!currentFrame.isolated));
    schedule();
  });
  window.addEventListener('resize',schedule);
  new MutationObserver(records=>{
    if(records.some(r=>!r.target.closest?.('.studio-chat,.studio-scene,.compose-actions')))schedule();
  }).observe(document.body,{childList:true,subtree:true});
  schedule();
})();
