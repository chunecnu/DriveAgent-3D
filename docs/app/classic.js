/* Preserve old bookmarks without consulting a workstation or tunnel. */
(()=>{
 function go(){
  const h=location.hash;
  if(!/^#(?:workbench|review|reports?|home|inspect|examples)(?:\/|$)/.test(h))return;
  history.replaceState(null,'',location.pathname);
  location.replace('./'+h);
 }
 window.addEventListener('hashchange',go);
 go();
})();
