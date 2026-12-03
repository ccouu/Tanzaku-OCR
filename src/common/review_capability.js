const launchParams = new URLSearchParams(location.hash.slice(1));
const reviewToken = launchParams.get('write') || globalThis.sessionStorage?.getItem('reviewWrite') || '';
if (launchParams.has('write')) {
  globalThis.sessionStorage?.setItem('reviewWrite', reviewToken);
  launchParams.delete('write');
  history.replaceState(null, '', location.pathname + location.search + '#' + launchParams);
}
