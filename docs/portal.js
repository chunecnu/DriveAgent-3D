/* Compatibility with the previous Pages shell. Never connect to a changing relay. */
(() => {
  if (document.body?.dataset.paired || document.getElementById('da-study-23')) return;
  const url = new URL(location.href);
  if (url.searchParams.has('native')) return;
  url.search = '?native=1';
  if (!url.hash) url.hash = '#home';
  location.replace(url.href);
})();
