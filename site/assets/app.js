import {rankSearchResults, matchesQuery, highlightTerms} from './search.mjs';
function safeFragment(hash) { try { return decodeURIComponent(hash.slice(1)); } catch { return hash.slice(1); } }
const base = new URL('../', import.meta.url);
const $ = (selector, root = document) => root.querySelector(selector);
const theme = $('.theme-toggle');
const dark = () => document.documentElement.dataset.theme === 'dark';
const toast = message => { const node = $('.toast'); node.textContent = message; node.classList.add('show'); clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove('show'), 2400); };
function themeLabel() { const label = dark() ? '切换浅色模式' : '切换深色模式'; theme.setAttribute('aria-label', label); theme.title = label; }
themeLabel();
theme.addEventListener('click', () => { const next = dark() ? 'light' : 'dark'; document.documentElement.dataset.theme = next; try { localStorage.setItem('aki-theme', next); } catch {} themeLabel(); });
const media = matchMedia('(prefers-color-scheme: dark)');
media.addEventListener('change', event => { try { if (localStorage.getItem('aki-theme')) return; } catch {} document.documentElement.dataset.theme = event.matches ? 'dark' : 'light'; themeLabel(); });

const search = $('#search-dialog'), input = $('#search-input'), results = $('#search-results');
let indexPromise, indexLoaded = false, searchRevision = 0, searchTimer, searchLimit = 15, searchOpener, resultQuery;
function highlight(node, value, query) {
  const terms = highlightTerms(query);
  if (!terms.length) { node.textContent = value; return; }
  const lower = value.toLowerCase();
  let cursor = 0;
  while (cursor < value.length) {
    const hits = terms.map(term => ({term, at: lower.indexOf(term, cursor)})).filter(hit => hit.at >= 0).sort((a,b) => a.at - b.at || b.term.length - a.term.length);
    if (!hits.length) { node.append(document.createTextNode(value.slice(cursor))); break; }
    const {term, at} = hits[0];
    node.append(document.createTextNode(value.slice(cursor, at)));
    const mark = document.createElement('mark'); mark.textContent = value.slice(at, at + term.length); node.append(mark);
    cursor = at + term.length;
  }
}
function loadSearchIndex() {
  if (!indexPromise) indexPromise = fetch(new URL('search.json', base)).then(r => { if (!r.ok) throw Error(); return r.json(); }).then(data => { indexLoaded = true; return data; }).catch(error => { indexPromise = null; indexLoaded = false; throw error; });
  return indexPromise;
}
async function searchArticles() {
  const revision = ++searchRevision, query = input.value.trim();
  try {
    if (!indexLoaded) {
      const loading = document.createElement('p'); loading.className = 'search-count'; loading.textContent = '正在加载搜索索引…';
      results.replaceChildren(loading);
    }
    const articles = await loadSearchIndex();
    if (revision !== searchRevision) return;
    const found = rankSearchResults(articles, query);
    results.replaceChildren();
    resultQuery = query;
    if (!found.length) {
      const empty = document.createElement('div'); empty.className = 'search-empty';
      const mascot = document.createElement('span'); mascot.className = 'mascot mascot-lost'; mascot.setAttribute('aria-hidden', 'true');
      const message = document.createElement('p'); message.textContent = '还没有找到相关内容，换一个关键词试试。'; empty.append(mascot, message); results.append(empty); return;
    }
    const count = document.createElement('p'); count.className = 'search-count'; count.textContent = `找到 ${found.length} 篇内容${found.length > searchLimit ? `，已显示 ${searchLimit} 篇` : ''}`; results.append(count);
    for (const result of found.slice(0, searchLimit)) {
      const link = document.createElement('a'); link.href = result.article.url + (result.anchor ? '#' + encodeURIComponent(result.anchor) : ''); link.className = 'search-result';
      const title = document.createElement('strong'); highlight(title, result.article.title, query); link.append(title); const type = document.createElement('span'); type.className = 'result-heading'; type.textContent = result.article.kind === 'skill' ? 'Skill · 介绍与使用' : '文章 · ' + result.article.topic; link.append(type);
      if (result.heading) { const heading = document.createElement('span'); heading.className = 'result-heading'; highlight(heading, result.heading + ' ↗', query); link.append(heading); }
      const excerpt = document.createElement('span'); excerpt.className = 'result-excerpt'; const positions = highlightTerms(query).map(term => result.text.toLowerCase().indexOf(term)).filter(at => at >= 0); const pos = positions.length ? Math.min(...positions) : 0; const start = Math.max(0, pos - 28); const snippet = (start ? '…' : '') + result.text.slice(start, start + 130) + (result.text.length > start + 130 ? '…' : ''); highlight(excerpt, snippet, query); link.append(excerpt);
      link.addEventListener('click', () => search.close()); results.append(link);
    }
    if (found.length > searchLimit) {
      const more = document.createElement('button'); more.className = 'search-more'; more.textContent = '再显示 15 篇';
      more.addEventListener('click', async () => { const offset = results.scrollTop, previous = searchLimit; searchLimit += 15; await searchArticles(); results.scrollTop = offset; results.querySelectorAll('.search-result')[previous]?.focus({preventScroll:true}); });
      results.append(more);
    }
  } catch { if (revision === searchRevision) { results.textContent = '搜索暂时无法加载。'; const link = document.createElement('a'); link.href = new URL('articles/', base); link.textContent = '从文章目录浏览 →'; results.append(link); } }
}
function openSearch(query) { if (search.open) return; searchOpener = document.activeElement; if (typeof query === 'string') input.value = query; searchLimit = 15; search.showModal(); input.focus(); searchArticles(); }
$('.search-trigger').addEventListener('pointerenter', () => loadSearchIndex().catch(() => {}), {once:true});
$('.search-trigger').addEventListener('focus', () => loadSearchIndex().catch(() => {}), {once:true});
$('.search-trigger').addEventListener('click', () => openSearch());
$('.archive-search')?.addEventListener('click', () => openSearch($('#catalog-query')?.value));
search.addEventListener('close', () => searchOpener?.focus({preventScroll:true}));
$('.close-search').addEventListener('click', () => search.close());
input.addEventListener('input', () => {
  searchLimit = 15;
  clearTimeout(searchTimer);
  searchRevision++;
  resultQuery = undefined;
  results.replaceChildren();
  searchTimer = setTimeout(searchArticles, 120);
});
search.addEventListener('keydown', async event => {
  if (event.isComposing) return;
  if (event.key === 'Escape') { event.preventDefault(); search.close(); return; }
  const query = input.value.trim();
  const links = query === resultQuery ? [...results.querySelectorAll('.search-result')] : [];
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); if (!links.length) return; const i = links.indexOf(document.activeElement); const next = event.key === 'ArrowDown' ? (i + 1) % links.length : (i <= 0 ? links.length - 1 : i - 1); links[next].focus(); }
  if (event.key === 'Enter' && document.activeElement === input) {
    event.preventDefault();
    if (query !== resultQuery) {
      clearTimeout(searchTimer);
      await searchArticles();
    }
    if (search.open && document.activeElement === input && query === input.value.trim() && query === resultQuery) {
      results.querySelector('.search-result')?.click();
    }
  }
});
document.addEventListener('keydown', event => { if (event.key === '/' && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) && !document.activeElement.isContentEditable && !document.querySelector('dialog[open]')) { event.preventDefault(); openSearch(); } });
for (const dialog of document.querySelectorAll('dialog')) dialog.addEventListener('click', event => { if (event.target === dialog) { const r = dialog.getBoundingClientRect(); if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close(); } });
const copyFeedback = new WeakMap();
async function copyText(text, button, success) {
  try {
    await navigator.clipboard.writeText(text);
    toast(success);
    if (!button) return;
    const previous = copyFeedback.get(button);
    const label = previous?.label ?? button.textContent;
    clearTimeout(previous?.timer);
    button.textContent = '已复制';
    const timer = setTimeout(() => {
      button.textContent = label;
      copyFeedback.delete(button);
    }, 2000);
    copyFeedback.set(button, {label, timer});
  } catch { toast('复制未完成，请手动选择内容复制。'); }
}
$('.copy-link')?.addEventListener('click', event => copyText(location.href, event.currentTarget, '页面链接已复制'));
for (const code of document.querySelectorAll('.prose pre > code')) { const button = document.createElement('button'); button.className = 'copy-code'; button.textContent = code.closest('.skill-page') && code.textContent.startsWith('$') ? '复制示例' : '复制代码'; button.setAttribute('aria-label', button.textContent); button.addEventListener('click', () => copyText(code.textContent, button, '代码已复制')); code.parentElement.append(button); }
for (const link of document.querySelectorAll('.mobile-toc a')) link.addEventListener('click', () => { const panel = link.closest('details'); panel.open = false; });
// Keep the active section visible without moving the document itself.
function followSection(panel) {
  const link = panel?.querySelector('a.current');
  if (!link || !panel.clientHeight) return;
  const bounds = panel.getBoundingClientRect();
  const row = link.getBoundingClientRect();
  if (row.top < bounds.top || row.bottom > bounds.bottom) {
    panel.scrollTop += row.top - bounds.top - (panel.clientHeight - row.height) / 2;
  }
}
const tocDialog = $('#toc-dialog'), tocButton = $('.toc-fab');
if (tocDialog && tocButton) {
  $('.menu-toggle').before(tocButton);
  tocButton.hidden = false;
  tocButton.addEventListener('click', () => {
    tocDialog.showModal();
    followSection(tocDialog.querySelector('.toc'));
  });
  $('.close-toc').addEventListener('click', () => tocDialog.close());
  tocDialog.addEventListener('close', () => tocButton.focus({preventScroll:true}));
  for (const link of tocDialog.querySelectorAll('a')) link.addEventListener('click', () => tocDialog.close());
}
const tableRegions = [...document.querySelectorAll('.table-scroll')];
function updateTableHints() {
  for (const region of tableRegions) {
    const hint = region.parentElement.querySelector('.table-hint');
    if (hint) hint.hidden = region.scrollWidth <= region.clientWidth + 1;
  }
}
updateTableHints();
window.addEventListener('resize', updateTableHints);
// A directory or search link may point into an optional implementation section.
function openAncestors(target) {
  for (let node = target.parentElement; node; node = node.parentElement) {
    if (node.tagName === 'DETAILS') node.open = true;
  }
}
function revealFragment(hash = location.hash) {
  const target = document.getElementById(safeFragment(hash));
  if (!target) return;
  openAncestors(target);
  requestAnimationFrame(() => target.scrollIntoView({block:'start', behavior:'instant'}));
}
window.addEventListener('hashchange', () => revealFragment());
document.addEventListener('click', event => {
  const link = event.target.closest('a[href]');
  if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const url = new URL(link.href, location.href);
  if (url.origin === location.origin && url.pathname === location.pathname && url.hash) revealFragment(url.hash);
});
if (location.hash) revealFragment();
if ($('.prose')) {
  const progress = $('.reading-progress'), headings = [...document.querySelectorAll('.prose h2, .prose h3')], links = [...document.querySelectorAll('.toc a')];
  let scheduled = false, lastSection;
  const update = () => {
    const doc = document.documentElement;
    progress.style.width = (doc.scrollTop / Math.max(1, doc.scrollHeight - doc.clientHeight) * 100) + '%';
    const boundary = $('.header').getBoundingClientRect().height + 110;
    let current;
    for (const heading of headings) {
      if (!heading.getClientRects().length) continue;
      current ??= heading;
      if (heading.getBoundingClientRect().top >= boundary) break;
      current = heading;
    }
    for (const link of links) {
      const selected = current?.id === safeFragment(link.hash);
      link.classList.toggle('current', selected);
      if (selected) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
    if (current !== lastSection) {
      followSection($('.toc-panel'));
      lastSection = current;
    }
    scheduled = false;
  };
  window.addEventListener('scroll', () => { if (!scheduled) { scheduled = true; requestAnimationFrame(update); } }, {passive:true});
  window.addEventListener('resize', () => { update(); followSection($('.toc-panel')); });
  $('.prose').addEventListener('toggle', update, true);
  update();
}
let zoom = 1;
let diagramOpener;
function openDiagram(source, opener) {
  const view = $('#diagram-view'), clone = source.cloneNode(true);
  clone.width = source.naturalWidth;
  clone.height = source.naturalHeight;
  clone.loading = 'eager';
  clone.addEventListener('load', applyZoom, {once:true});
  view.replaceChildren(clone);
  diagramOpener = opener;
  $('#diagram-dialog').showModal();
  zoom = 1;
  applyZoom();
  zoom = Math.min(2, Math.max(1, source.naturalWidth / parseFloat(clone.style.width)));
  applyZoom();
  view.scrollTo(0, 0);
}
function applyZoom() {
  const view = $('#diagram-view'), figure = view.querySelector('img');
  if (figure) {
    const width = figure.naturalWidth || figure.width, height = figure.naturalHeight || figure.height;
    const room = Math.max(150, innerHeight * .68 - 40);
    const ratio = width && height ? width / height : 1;
    const fitWidth = Math.min(Math.max(100, view.clientWidth - 40), room * ratio);
    figure.style.width = fitWidth * zoom + 'px';
  }
  $('.zoom-out').disabled = zoom <= .5;
  $('.zoom-in').disabled = zoom >= 3;
}
// Linked article images, including Mermaid SVGs, open in the same viewer.
for (const img of document.querySelectorAll('.prose a > img')) {
  const link = img.parentElement;
  if (!/\.(svg|png|jpe?g|webp|gif|avif)$/i.test(new URL(link.href).pathname)) continue;
  link.classList.add('image-zoom');
  link.title = '点击放大';
  link.setAttribute('aria-label', '放大图片：' + (img.alt || '工程图'));
  link.setAttribute('aria-haspopup', 'dialog');
  link.addEventListener('click', event => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || !img.naturalWidth) return;
    event.preventDefault();
    openDiagram(img, link);
  });
}
$('#diagram-dialog').addEventListener('close', () => diagramOpener?.focus({preventScroll:true}));
$('.zoom-in').addEventListener('click', () => { zoom = Math.min(3, zoom + .25); applyZoom(); });
$('.zoom-out').addEventListener('click', () => { zoom = Math.max(.5, zoom - .25); applyZoom(); });
$('.zoom-reset').addEventListener('click', () => { zoom = 1; applyZoom(); });
$('.close-diagram').addEventListener('click', () => $('#diagram-dialog').close());
window.addEventListener('resize', () => { if ($('#diagram-dialog').open) applyZoom(); });

// Device-local reading state; completion is an explicit reader action.
const readingKey = 'aki-reading-v1';
let readingState = readObject(readingKey);
let refreshCatalogUnread = () => {};
let refreshSeriesUnread = () => {};
function refreshReading() {
  document.querySelectorAll('.article-card[data-url]').forEach(card => { const badge = card.querySelector('.read-badge'); if (badge) badge.hidden = readingState[card.dataset.url] !== true; });
  let totalItems = 0;
  let totalRead = 0;
  let firstUnreadUrl = null;
  let firstAnyUrl = null;
  document.querySelectorAll('[data-reading-group]').forEach(group => {
    const items = [...group.querySelectorAll('[data-reading-item]')];
    let count = 0;
    items.forEach(item => {
      const url = item.dataset.readingItem;
      if (!firstAnyUrl) firstAnyUrl = url;
      const done = readingState[url] === true;
      item.classList.toggle('is-read', done);
      item.querySelector('[data-reading-status]').textContent = done ? '已读 ✓' : '未读';
      if (done) count++;
      else if (!firstUnreadUrl) firstUnreadUrl = url;
    });
    totalItems += items.length;
    totalRead += count;
    const ratio = items.length ? count / items.length : 0;
    group.querySelector('[data-reading-summary]').textContent = `已读 ${count} / ${items.length} 篇`;
    const meter = group.querySelector('.map-progress');
    if (meter) { meter.setAttribute('aria-valuenow', String(count)); meter.querySelector('.map-progress-fill').style.transform = `scaleX(${ratio})`; }
    const seriesId = group.dataset.seriesId || group.id;
    const routeSummary = document.querySelector(`[data-route-summary="${seriesId}"]`);
    if (routeSummary) routeSummary.textContent = `${count} / ${items.length}`;
    const routeFill = document.querySelector(`[data-route-progress="${seriesId}"]`);
    if (routeFill) routeFill.style.transform = `scaleX(${ratio})`;
    const next = items.find(item => readingState[item.dataset.readingItem] !== true);
    const link = group.querySelector('[data-continue-reading]');
    link.href = (next || items[0]).dataset.readingItem;
    link.textContent = count === items.length ? '重新阅读 →' : count ? '继续阅读 →' : '开始阅读 →';
  });
  const globalCount = document.querySelector('[data-global-reading-count]');
  if (globalCount && totalItems) {
    const pct = Math.round((totalRead / totalItems) * 100);
    globalCount.textContent = `已读 ${totalRead} / ${totalItems} 篇`;
    const globalPct = document.querySelector('[data-global-reading-pct]');
    if (globalPct) globalPct.textContent = `${pct}% · 进度保存在本机`;
    const globalMeter = document.querySelector('.map-progress-global');
    if (globalMeter) globalMeter.setAttribute('aria-valuenow', String(totalRead));
    const globalFill = document.querySelector('[data-global-progress-fill]');
    if (globalFill) globalFill.style.transform = `scaleX(${totalRead / totalItems})`;
    const globalCta = document.querySelector('[data-global-continue]');
    if (globalCta && (firstUnreadUrl || firstAnyUrl)) {
      globalCta.href = firstUnreadUrl || firstAnyUrl;
      globalCta.textContent = totalRead === totalItems ? '从头复习 →' : totalRead ? '继续下一篇 →' : '开始第一篇 →';
    }
  }
  document.querySelectorAll('.reading-complete').forEach(button => {
    const done = readingState[button.dataset.articleUrl] === true;
    button.setAttribute('aria-pressed', String(done));
    button.textContent = done ? '已读 ✓ · 撤销标记' : '标记为已读';
  });
  refreshCatalogUnread();
  refreshSeriesUnread();
}
document.querySelectorAll('.reading-complete').forEach(button => button.addEventListener('click', () => {
  const path = button.dataset.articleUrl;
  const next = readObject(readingKey);
  const done = next[path] !== true;
  next[path] = done;
  try { localStorage.setItem(readingKey, JSON.stringify(next)); readingState = next; refreshReading(); toast(done ? '已记录阅读进度' : '已取消已读标记'); }
  catch { toast('浏览器无法保存进度，请检查存储设置'); }
}));
function reloadReading() {
  readingState = readObject(readingKey);
  refreshReading();
}
window.addEventListener('storage', event => {
  if (event.key === readingKey || event.key === null) reloadReading();
});
window.addEventListener('pageshow', reloadReading);
refreshReading();

// A line address highlights code without altering its copied text or syntax markup.
function codeLines() {
  document.querySelectorAll('.prose pre > code, .prose [data-code-slot]').forEach((code, index) => {
    const isFormula = code.hasAttribute('data-code-slot');
    const pre = isFormula ? code : code.parentElement;
    const id = `code-${index + 1}`;
    pre.id = id;
    if (isFormula) return;
    pre.classList.add('numbered-code');
    const gutter = document.createElement('div'); gutter.className = 'code-gutter'; gutter.setAttribute('aria-label', '代码行号，点击高亮并定位');
    const count = code.textContent.replace(/\n$/, '').split('\n').length;
    pre.style.setProperty('--code-line-digits', Math.max(2, String(count).length));
    for (let line = 1; line <= count; line++) {
      const a = document.createElement('a'); a.href = `#${id}-L${line}`; a.id = `${id}-L${line}`; a.textContent = String(line); a.setAttribute('aria-label', `代码块 ${index + 1} 第 ${line} 行`);
      a.addEventListener('click', () => toast('已定位此行，可复制页面链接分享'));
      gutter.append(a);
    }
    pre.append(gutter);
  });
  highlightCodeLine();
}
function highlightCodeLine() {
  document.querySelectorAll('.numbered-code').forEach(pre => { pre.style.removeProperty('--selected-line'); pre.querySelectorAll('.code-gutter a').forEach(a => a.removeAttribute('aria-current')); });
  const match = location.hash.match(/^#(code-\d+)-L(\d+)$/);
  if (!match) return;
  const pre = document.getElementById(match[1]);
  const line = document.getElementById(`${match[1]}-L${match[2]}`);
  if (pre?.hasAttribute('data-code-slot')) pre.scrollIntoView({block:'center'});
  if (pre && line) { pre.style.setProperty('--selected-line', Number(match[2]) - 1); line.setAttribute('aria-current', 'location'); line.scrollIntoView({block:'center'}); }
}
codeLines();
window.addEventListener('hashchange', highlightCodeLine);

// Deliberate shortcuts: no navigation while typing, selecting, or using dialogs.
document.addEventListener('keydown', event => {
  if (!event.altKey || event.ctrlKey || event.metaKey || !event.shiftKey || event.repeat || !['ArrowLeft','ArrowRight'].includes(event.key)) return;
  const active = document.activeElement;
  if (/INPUT|TEXTAREA|SELECT/.test(active.tagName) || active.isContentEditable || document.querySelector('dialog[open]') || String(window.getSelection())) return;
  const link = document.querySelector(`.series-pager [rel="${event.key === 'ArrowLeft' ? 'prev' : 'next'}"]`);
  if (link) { event.preventDefault(); location.assign(link.href); }
});
if ($('.series-pager')) { const hint = document.createElement('p'); hint.className = 'reading-shortcuts'; hint.textContent = '系列切换：Alt + Shift + ← 上一篇 · Alt + Shift + → 下一篇'; $('.series-pager').after(hint); }

const lastReadingKey = 'aki-last-reading-v1';
// Remember a stable section anchor and its local offset, not the whole page height.
if (document.body.classList.contains('article-page') && !document.body.classList.contains('skill-page')) {
  const positionKey = 'aki-position-v1:' + location.pathname;
  const resume = $('.resume-position'), forget = $('.forget-position');
  let previous;
  try { previous = JSON.parse(localStorage.getItem(positionKey) || 'null'); } catch {}
  if (previous && typeof previous.anchor === 'string' && document.getElementById(previous.anchor) && Number.isFinite(previous.offset) && !location.hash) {
    resume.hidden = false;
    forget.hidden = false;
    resume.addEventListener('click', () => {
      const heading = document.getElementById(previous.anchor);
      openAncestors(heading);
      resume.hidden = true;
      window.scrollTo({top:Math.max(0, window.scrollY + heading.getBoundingClientRect().top + Math.min(Math.max(previous.offset,-100),Math.max(0,document.documentElement.scrollHeight))),behavior:'instant'});
    });
  }
  let timer, allowSave=true;
  forget.addEventListener('click', () => {
    try {
      localStorage.removeItem(positionKey);
      if (readObject(lastReadingKey).url === location.pathname) localStorage.removeItem(lastReadingKey);
    } catch {}
    resume.hidden = forget.hidden = true;
    allowSave = false;
    clearTimeout(timer);
    forget.closest('details').querySelector('summary').focus();
    toast('已清除上次阅读位置');
  });
  function savePosition() {
    if (!allowSave || window.scrollY < 250) return;
    const headings = [...document.querySelectorAll('.prose h2[id],.prose h3[id]')];
    const heading = headings.findLast(h => !h.closest('details:not([open])') &&
      h.getClientRects().length && h.getBoundingClientRect().top <= 100);
    if (!heading) return;
    try {
      const position = {anchor:heading.id, offset:-heading.getBoundingClientRect().top};
      localStorage.setItem(positionKey, JSON.stringify(position));
      localStorage.setItem(lastReadingKey, JSON.stringify({url:location.pathname,title:$('.article-header h1').textContent}));
    } catch {}
  }
  window.addEventListener('scroll',()=>{clearTimeout(timer);timer=setTimeout(savePosition,450);},{passive:true});
  window.addEventListener('pagehide',savePosition);
}

// Progressive enhancements remain optional: all article links work without storage or JS.
const menu = $('#menu-dialog'), menuButton = $('.menu-toggle');
menuButton.hidden = false;
menuButton.addEventListener('click', () => menu.showModal());
$('.close-menu').addEventListener('click', () => menu.close());
for (const button of document.querySelectorAll('[data-search-query]')) button.addEventListener('click', () => { input.value = button.dataset.searchQuery; searchLimit = 15; input.focus(); searchArticles(); });
document.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k' && !event.altKey) {
    if (document.querySelector('dialog[open]') && !search.open) return;
    event.preventDefault(); if (search.open) search.close(); else openSearch();
  }
});
function readObject(key) { try { const value = JSON.parse(localStorage.getItem(key)); return value && typeof value === 'object' && !Array.isArray(value) ? value : {}; } catch { return {}; } }
const bookmarkKey = 'aki-bookmarks-v1';
let bookmarks = readObject(bookmarkKey), refreshCatalog = () => {};
function refreshBookmarks() {
  document.querySelectorAll('[data-bookmark]').forEach(button => {
    const saved = bookmarks[button.dataset.bookmark] === true;
    button.hidden = false; button.setAttribute('aria-pressed', String(saved));
    button.setAttribute('aria-label', (saved ? '取消收藏：' : '稍后阅读：') + button.dataset.title);
    button.title = saved ? '取消收藏' : '稍后阅读'; button.querySelector('span').textContent = saved ? '已收藏' : '稍后读';
  });
  refreshCatalog();
}
for (const button of document.querySelectorAll('[data-bookmark]')) button.addEventListener('click', () => {
  const next = {...readObject(bookmarkKey)}, url = button.dataset.bookmark;
  if (next[url] === true) delete next[url]; else next[url] = true;
  try { localStorage.setItem(bookmarkKey, JSON.stringify(next)); bookmarks = next; refreshBookmarks(); toast(next[url] ? '已加入稍后读 · 仅保存在当前浏览器' : '已取消收藏'); } catch { toast('浏览器无法保存收藏，请检查存储设置'); }
});
function refreshLastReading() {
  const link = $('[data-last-reading]'); if (!link) return;
  const record = readObject(lastReadingKey); link.hidden = true;
  try { const url = new URL(record.url, location.origin); if (typeof record.title !== 'string' || !record.title || url.origin !== location.origin || !url.pathname.startsWith(base.pathname + 'articles/') || url.pathname === base.pathname + 'articles/') return;
    link.href = url.pathname; link.querySelector('strong').textContent = record.title.slice(0, 200); link.hidden = false;
  } catch {}
}
window.addEventListener('storage', event => { if (event.key === bookmarkKey || event.key === null) { bookmarks = readObject(bookmarkKey); refreshBookmarks(); } refreshLastReading(); });
window.addEventListener('pageshow', () => { bookmarks = readObject(bookmarkKey); refreshBookmarks(); refreshLastReading(); });
refreshBookmarks(); refreshLastReading();

const catalog = $('.archive-list');
if (catalog) {
  const cards = [...catalog.querySelectorAll('.article-card')], query = $('#catalog-query'), sort = $('#catalog-sort'), savedButton = $('.saved-filter'), unreadButton = $('.unread-filter');
  const moreWrap = $('.catalog-more-wrap'), moreButton = $('.catalog-more-btn');
  const defaultSort = sort.options[0].value;
  const modifiedTime = card => card.dataset.modified ? Date.parse(card.dataset.modified) : -Infinity;
  const PAGE_SIZE = 24;
  let visibleLimit = PAGE_SIZE;
  let savedOnly = false;
  let unreadOnly = false;
  $('.catalog-tools').hidden = false; $('.archive-search').hidden = false;
  function restoreFilters() {
    const params = new URL(location.href).searchParams;
    query.value = params.get('q') || '';
    const sortValue = params.get('sort');
    sort.value = Array.from(sort.options).some(option => option.value === sortValue) ? sortValue : defaultSort;
    savedOnly = params.get('saved') === '1';
    unreadOnly = params.get('unread') === '1';
    visibleLimit = PAGE_SIZE;
    refreshCatalog();
  }
  refreshCatalog = () => {
    const focused = document.activeElement;
    const focusedCard = focused.closest('.archive-list .article-card');
    const ordered = [...cards];
    const byUpdate = sort.value === 'updated';
    if (byUpdate) ordered.sort((a,b) => modifiedTime(b) - modifiedTime(a));
    if (sort.value === 'shortest') ordered.sort((a,b) => Number(a.dataset.minutes) - Number(b.dataset.minutes));
    const filtering = Boolean(query.value.trim() || savedOnly || unreadOnly);
    const matched = [];
    for (const card of ordered) {
      const stamp = card.querySelector('.card-date');
      if (stamp) {
        const date = byUpdate ? card.dataset.modified : card.dataset.published;
        stamp.dateTime = date;
        stamp.textContent = date.slice(0, 10);
        stamp.title = byUpdate ? '最近更新' : '发布日期';
      }
      const isMatch = matchesQuery(card.dataset.search, query.value)
        && (!savedOnly || bookmarks[card.dataset.url] === true)
        && (!unreadOnly || readingState[card.dataset.url] !== true);
      if (isMatch) matched.push(card);
    }
    const showCount = filtering ? matched.length : Math.min(matched.length, visibleLimit);
    const visible = new Set(matched.slice(0, showCount));
    let position = catalog.firstElementChild;
    for (const card of ordered) {
      const hidden = !visible.has(card);
      if (card.hidden !== hidden) card.hidden = hidden;
      if (card === position) position = position.nextElementSibling;
      else catalog.insertBefore(card, position);
    }
    const remain = matched.length - showCount;
    if (moreWrap && moreButton) {
      moreWrap.hidden = remain <= 0;
      if (remain > 0) moreButton.textContent = `加载更多（剩余 ${remain} 篇）`;
    }
    const countLabel = matched.length === cards.length ? matched.length : matched.length + ' / ' + cards.length;
    $('[data-catalog-count]').textContent = countLabel + ' 篇文章';
    $('.catalog-empty').hidden = matched.length !== 0;
    savedButton.setAttribute('aria-pressed', String(savedOnly));
    if (unreadButton) unreadButton.setAttribute('aria-pressed', String(unreadOnly));
    if (focusedCard && focusedCard.hidden) {
      const filter = savedOnly ? savedButton : unreadOnly ? unreadButton : query;
      filter?.focus({preventScroll:true});
    } else if (focusedCard && document.activeElement !== focused) {
      focused.focus({preventScroll:true});
    }
  };
  refreshCatalogUnread = () => {
    if (unreadOnly) refreshCatalog();
  };
  function updateFilters() {
    visibleLimit = PAGE_SIZE;
    refreshCatalog();
    const url = new URL(location.href);
    for (const [key,value] of [['q',query.value.trim()],['sort',sort.value === defaultSort ? '' : sort.value],['saved',savedOnly ? '1' : ''],['unread',unreadOnly ? '1' : '']]) {
      if (value) url.searchParams.set(key,value); else url.searchParams.delete(key);
    }
    history.replaceState(null,'',url);
  }
  query.addEventListener('input', updateFilters); sort.addEventListener('change', updateFilters);
  savedButton.addEventListener('click', () => { savedOnly = !savedOnly; updateFilters(); });
  unreadButton?.addEventListener('click', () => { unreadOnly = !unreadOnly; updateFilters(); });
  moreButton?.addEventListener('click', () => { visibleLimit += PAGE_SIZE; refreshCatalog(); });
  const reset = () => { query.value = ''; sort.value = defaultSort; savedOnly = false; unreadOnly = false; updateFilters(); query.focus(); };
  $('.catalog-reset').addEventListener('click', reset); $('.catalog-clear').addEventListener('click', reset);
  window.addEventListener('popstate', restoreFilters); restoreFilters();
  if (matchMedia('(max-width:800px)').matches) $('.catalog-filters').open = false;
}
const articleOptions = $('.article-options');
if (articleOptions) {
  articleOptions.addEventListener('keydown', event => {
    const open = event.target.closest('details[open]');
    if (event.key !== 'Escape' || !open) return;
    event.preventDefault();
    open.open = false;
    open.querySelector('summary').focus();
  });
  document.addEventListener('pointerdown', event => {
    if (!articleOptions.contains(event.target)) {
      const open = articleOptions.querySelector('details[open]');
      if (open) open.open = false;
    }
  });
}
const toolbar = $('.reading-settings');
if (toolbar) {
  toolbar.hidden = false;
  let fontSize = 18;
  try { const value = Number(localStorage.getItem('aki-font-size-v1')); if (Number.isInteger(value) && value >= 16 && value <= 22) fontSize = value; } catch {}
  function updateFont() { document.documentElement.style.setProperty('--prose-size', fontSize + 'px'); $('.font-value').textContent = String(fontSize); $('.font-smaller').disabled = fontSize <= 16; $('.font-larger').disabled = fontSize >= 22; }
  for (const [selector,delta] of [['.font-smaller',-1],['.font-larger',1]]) $(selector).addEventListener('click', () => { fontSize = Math.min(22,Math.max(16,fontSize+delta)); updateFont(); try { localStorage.setItem('aki-font-size-v1',String(fontSize)); } catch {} });
  updateFont();
  $('.focus-toggle').addEventListener('click', event => { const focused = document.body.classList.toggle('focus-reading'); event.currentTarget.setAttribute('aria-pressed',String(focused)); event.currentTarget.textContent = focused ? '退出专注' : '专注阅读'; });
}
for (const heading of document.querySelectorAll('.prose h2[id],.prose h3[id]')) {
  const anchor = document.createElement('a'); anchor.className = 'heading-anchor'; anchor.href = '#' + encodeURIComponent(heading.id); anchor.textContent = '#'; anchor.setAttribute('aria-label','复制本节链接：' + heading.textContent);
  anchor.addEventListener('click', event => { event.preventDefault(); copyText(anchor.href,null,'本节链接已复制'); }); heading.append(anchor);
}


// The archived clip loads after the reader presses Play.
const whaleVideo = document.querySelector('.whale-loop');
if (whaleVideo) {
  const button = document.querySelector('.whale-motion-toggle');
  let wantsPlayback = false;
  let visible = false;
  button.hidden = false;
  const updateButton = () => {
    const playing = !whaleVideo.paused;
    button.textContent = playing ? '暂停动画' : '播放动画';
    button.setAttribute('aria-label', playing ? '暂停鲸鱼娘动画' : '播放鲸鱼娘动画');
    button.setAttribute('aria-pressed', String(playing));
  };
  const syncPlayback = () => {
    if (wantsPlayback && visible && !document.hidden) {
      if (!whaleVideo.getAttribute('src')) whaleVideo.src = whaleVideo.dataset.src;
      whaleVideo.muted = true;
      whaleVideo.play().catch(updateButton);
    } else whaleVideo.pause();
    updateButton();
  };
  button.addEventListener('click', () => { wantsPlayback = whaleVideo.paused; syncPlayback(); });
  whaleVideo.addEventListener('play', updateButton);
  whaleVideo.addEventListener('pause', updateButton);
  whaleVideo.addEventListener('error', () => {
    wantsPlayback = false;
    button.textContent = '动画暂不可用';
    button.setAttribute('aria-pressed', 'false');
    button.disabled = true;
  });
  document.addEventListener('visibilitychange', syncPlayback);
  if ('IntersectionObserver' in window) new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    syncPlayback();
  }, {threshold:0.15}).observe(whaleVideo);
  else { visible = true; syncPlayback(); }
}

// Interactive stage filter, keyword search, unread toggle, and folding on /series/.
const seriesToolbar = document.querySelector('.series-toolbar');
if (seriesToolbar) {
  const stageButtons = [...seriesToolbar.querySelectorAll('[data-stage-filter]')];
  const filterInput = seriesToolbar.querySelector('[data-series-filter]');
  const unreadButton = seriesToolbar.querySelector('[data-unread-only]');
  const expandAllButton = seriesToolbar.querySelector('[data-expand-all]');
  const routeCards = [...document.querySelectorAll('[data-route-card]')];
  const groups = [...document.querySelectorAll('[data-reading-group]')];
  const emptyNotice = document.querySelector('[data-series-empty]');
  let activeStage = 'all';
  let unreadOnly = false;
  const foldable = groups.filter(group => group.dataset.foldLimit);
  const allExpanded = () => foldable.every(group => group.dataset.userExpanded === 'true');
  function syncExpandButton() {
    const expanded = allExpanded();
    expandAllButton.setAttribute('aria-pressed', String(expanded));
    expandAllButton.textContent = expanded ? '收起长专题' : '展开全部';
  }
  seriesToolbar.closest('.series-atlas-page').classList.add('interactive');

  const setGroupFold = (group, expanded) => {
    const limit = Number(group.dataset.foldLimit || 0);
    if (!limit) return;
    group.classList.toggle('is-folded', !expanded);
    const btn = group.querySelector('[data-expand-series]');
    if (btn) {
      const total = group.querySelectorAll('[data-reading-item]').length;
      btn.setAttribute('aria-expanded', String(expanded));
      btn.textContent = expanded ? '收起本专题' : `展开其余 ${total - limit} 篇（共 ${total} 篇）`;
    }
  };

  const applySeriesFilters = () => {
    const q = (filterInput?.value || '').trim().toLowerCase();
    const forceExpand = Boolean(q || unreadOnly);
    expandAllButton.disabled = forceExpand;
    let visibleGroups = 0;

    groups.forEach(group => {
      const stageMatch = activeStage === 'all' || group.dataset.stage === activeStage;
      const groupTextMatch = q ? (group.dataset.groupSearch || '').includes(q) : true;
      const items = [...group.querySelectorAll('[data-reading-item]')];
      let visibleItems = 0;

      items.forEach(item => {
        const isRead = item.classList.contains('is-read');
        const unreadMatch = !unreadOnly || !isRead;
        const itemTextMatch = !q || groupTextMatch || (item.dataset.searchText || '').includes(q);
        const showItem = stageMatch && unreadMatch && itemTextMatch;
        item.hidden = !showItem;
        if (showItem) visibleItems++;
      });

      const showGroup = stageMatch && visibleItems > 0;
      group.hidden = !showGroup;
      if (showGroup) visibleGroups++;

      const limit = Number(group.dataset.foldLimit || 0);
      if (limit) {
        const btnWrap = group.querySelector('.map-expand-wrap');
        if (forceExpand) {
          setGroupFold(group, true);
          if (btnWrap) btnWrap.hidden = true;
        } else {
          if (btnWrap) btnWrap.hidden = false;
          setGroupFold(group, group.dataset.userExpanded === 'true');
        }
      }

      const card = routeCards.find(c => c.dataset.routeCard === group.dataset.seriesId);
      if (card) card.hidden = !showGroup;
    });

    if (emptyNotice) emptyNotice.hidden = visibleGroups > 0;
  };
  refreshSeriesUnread = () => {
    if (unreadOnly) applySeriesFilters();
  };

  stageButtons.forEach(btn => btn.addEventListener('click', () => {
    activeStage = btn.dataset.stageFilter || 'all';
    stageButtons.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
    applySeriesFilters();
  }));

  filterInput?.addEventListener('input', applySeriesFilters);

  unreadButton?.addEventListener('click', () => {
    unreadOnly = !unreadOnly;
    unreadButton.setAttribute('aria-pressed', String(unreadOnly));
    applySeriesFilters();
  });

  expandAllButton?.addEventListener('click', () => {
    const expanded = !allExpanded();
    for (const group of foldable) group.dataset.userExpanded = String(expanded);
    syncExpandButton();
    applySeriesFilters();
  });

  groups.forEach(group => {
    const btn = group.querySelector('[data-expand-series]');
    btn?.addEventListener('click', () => {
      const next = group.classList.contains('is-folded');
      group.dataset.userExpanded = String(next);
      setGroupFold(group, next);
      syncExpandButton();
    });
  });

  const expandTargetByHash = hash => {
    if (!hash || hash.length < 2) return;
    const target = document.getElementById(hash.slice(1));
    if (target && target.matches('[data-reading-group]') && target.dataset.foldLimit) {
      target.dataset.userExpanded = 'true';
      setGroupFold(target, true);
      syncExpandButton();
    }
  };

  routeCards.forEach(card => card.addEventListener('click', () => {
    expandTargetByHash('#' + card.dataset.routeCard);
  }));
  window.addEventListener('hashchange', () => expandTargetByHash(location.hash));
  expandTargetByHash(location.hash);
}


// The skill directory works as a full static list without JavaScript.
const kit = $('.kit');
if (kit) {
  const query = $('.kit-tools input', kit);
  const status = $('.kit-status', kit);
  const entries = [...kit.querySelectorAll('.kit-entry')];
  const groups = [...kit.querySelectorAll('[data-group]')];
  const choices = [...kit.querySelectorAll('[data-task], [data-from]')];
  const params = new URLSearchParams(location.search);
  const state = {task: '', from: ''};
  for (const name of Object.keys(state)) {
    if (choices.some(b => b.dataset[name] === params.get(name))) state[name] = params.get(name);
  }
  query.value = params.get('q') || '';
  function filterSkills() {
    const words = query.value.trim().toLowerCase().split(/\s+/);
    for (const button of choices) {
      const key = button.hasAttribute('data-task') ? 'task' : 'from';
      button.setAttribute('aria-pressed', String(state[key] === button.dataset[key]));
    }
    let visible = 0;
    for (const entry of entries) {
      const group = entry.closest('[data-group]').dataset.group;
      const text = (group + ' ' + entry.textContent + ' ' + $('[data-example]', entry).dataset.example).toLowerCase();
      entry.hidden = !!((state.task && group !== state.task) || (state.from && entry.dataset.origin !== state.from) ||
        !words.every(word => text.includes(word)));
      if (!entry.hidden) visible++;
    }
    for (const group of groups) group.hidden = !$('.kit-entry:not([hidden])', group);
    status.hidden = !state.task && !state.from && !query.value;
    $('output', status).textContent = visible ? `找到 ${visible} 个技能` : '没有匹配的技能，试试其他关键词。';
    const url = new URL(location.href);
    for (const [key, val] of Object.entries({...state, q: query.value.trim()})) {
      if (val) url.searchParams.set(key, val); else url.searchParams.delete(key);
    }
    history.replaceState(history.state, '', url);
  }
  for (const button of choices) button.addEventListener('click', () => {
    const key = button.hasAttribute('data-task') ? 'task' : 'from';
    state[key] = button.dataset[key];
    const top = $('.kit-tools', kit).getBoundingClientRect().top;
    filterSkills();
    if (top < 0) $('.kit-tools', kit).scrollIntoView({block: 'start', behavior: 'instant'});
  });
  query.addEventListener('input', filterSkills);
  $('button', status).addEventListener('click', () => {
    query.value = state.task = state.from = '';
    filterSkills();
    query.focus({preventScroll: true});
  });
  for (const btn of kit.querySelectorAll('[data-example]')) {
    btn.addEventListener('click', () => copyText(btn.dataset.example, $('span', btn), '示例已复制，请替换为自己的输入'));
  }
  $('.kit-tools', kit).hidden = $('.kit-tasks', kit).hidden = false;
  filterSkills();
}
