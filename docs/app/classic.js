/* Preserve bookmarked routes without contacting the former tunnel. */
(()=>{function go(){if(/^#workbench(\/|$)/.test(location.hash))location.replace('./'+location.hash)}window.addEventListener('hashchange',go);go()})();
