// Spelling variants and equivalent terms only: AL is not acceptance rate,
// and TPOT is not ITL.
const aliases = [
  ['ttft', ['ttft', '首字延迟', '首 token 延迟', '首token延迟', 'time to first token']],
  ['tpot', ['tpot', '每 token 耗时', '每token耗时', 'time per output token']],
  ['itl', ['itl', 'token 间延迟', 'token间延迟', 'inter token latency']],
  ['kvcache', ['kv cache', 'kvcache', 'kv_cache', 'kv-cache', 'kv 缓存', 'kv缓存']],
  ['pddisaggregation', ['pd 分离', 'pd分离', 'prefill decode disaggregation', 'prefill/decode disaggregation', 'pd disaggregation']],
  ['alltoall', ['all-to-all', 'alltoall', 'all_to_all', 'all to all']],
  ['tensorparallel', ['tensor parallel', '张量并行']],
  ['expertparallel', ['expert parallel', '专家并行']],
  ['speculative', ['speculative decoding', '投机解码']],
  ['prefixcache', ['prefix cache', 'prefixcache', '前缀缓存']],
  ['operatorfusion', ['operator fusion', 'kernel fusion', '算子融合']],
  ['quantization', ['quantization', '量化']],
  ['collective', ['collective communication', '集合通信']],
  ['cudagraph', ['cuda graph', 'acl graph', 'npu graph', '图捕获']],
  ['roofline', ['arithmetic intensity', '算术强度', 'roofline']],
  ['linearattention', ['linear attention', '线性注意力']],
  ['benchmark', ['benchmark', '压测']],
  ['rope', ['旋转位置编码', '位置编码', 'rope']],
  ['flashattention', ['flashattention', 'flash attention']],
  ['continuousbatching', ['continuous batching', '连续批处理']],
  ['chunkedprefill', ['chunked prefill', '分块预填充']],
  ['offloading', ['offloading', 'kv 卸载', 'kv卸载']],
  ['structuredoutput', ['structured output', '结构化输出', '约束解码']],
];
const escape = value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const variants = aliases.flatMap(([canonical, names]) => names.map(name => ({canonical, name})))
  .sort((a,b) => b.name.length - a.name.length);
const variantMap = new Map(variants.map(v => [v.name.replace(/\s/g,'').toLowerCase(), v.canonical]));
const aliasPattern = new RegExp(variants.map(({name}) => {
  const body = escape(name).replace(/ /g, '\\s*');
  return /^[a-z]+$/i.test(name) ? `(?<![a-z])${body}(?![a-z])` : body;
}).join('|'), 'gi');

export function normalizeSearchText(value) {
  return String(value || '').normalize('NFKC').toLowerCase().replace(aliasPattern, match => {
    const key = match.replace(/\s/g,'');
    return variantMap.get(key) || match;
  }).replace(/([a-z0-9])[-_/](?=[a-z0-9])/g, '$1');
}
export function searchTerms(query) {
  return [...new Set(normalizeSearchText(query).trim().split(/\s+/).filter(Boolean))];
}
export function matchesQuery(value, query) {
  const text = normalizeSearchText(value);
  return searchTerms(query).every(term => text.includes(term));
}
export function highlightTerms(query) {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const normalized = normalizeSearchText(query);
  for (const [canonical, names] of aliases) if (normalized.includes(canonical)) terms.push(...names);
  return [...new Set(terms)].sort((a,b) => b.length - a.length);
}

const prepared = new WeakMap();
function prepare(article) {
  if (!prepared.has(article)) prepared.set(article, {
    title:normalizeSearchText(article.title),
    meta:normalizeSearchText([article.title, article.topic, ...(article.tags || []), article.excerpt].join(' ')),
    sections:(article.sections || []).map(section => ({section, heading:normalizeSearchText(section.heading), text:normalizeSearchText(section.text)})),
  });
  return prepared.get(article);
}

function editDistanceAtMostOne(a, b) {
  const la = a.length, lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  let i = 0, j = 0, diffs = 0;
  while (i < la && j < lb) {
    if (a[i] === b[j]) { i++; j++; continue; }
    if (++diffs > 1) return false;
    if (la > lb) i++;
    else if (lb > la) j++;
    else { i++; j++; }
  }
  return diffs + (la - i) + (lb - j) <= 1;
}

// One best destination per document keeps long articles from filling results.
export function rankSearchResults(articles, query) {
  const terms = searchTerms(query), needle = normalizeSearchText(query).trim();
  const matches = value => terms.every(term => value.includes(term));
  const found = [];
  for (const article of articles) {
    const {title, meta, sections} = prepare(article);
    let best = matches(meta)
      ? {article, heading:'', text:article.excerpt, anchor:'', score:!terms.length ? 0 : title === needle ? 100 : title.includes(needle) ? 60 : 25}
      : null;
    if (terms.length) for (const {section, heading, text} of sections) {
      if (!matches(meta + ' ' + heading + ' ' + text)) continue;
      const score = matches(heading) ? 45 : 10;
      if (!best || score > best.score) best = {article, ...section, score};
    }
    if (best) found.push(best);
  }
  if (!found.length && terms.length === 1 && /^[a-z]{5,}$/.test(terms[0])) {
    const q = terms[0];
    for (const article of articles) {
      const {title, meta} = prepare(article);
      const words = meta.match(/[a-z]{5,}/g) || [];
      if (words.some(word => editDistanceAtMostOne(word, q))) {
        const titleWords = title.match(/[a-z]{5,}/g) || [];
        const inTitle = titleWords.some(word => editDistanceAtMostOne(word, q));
        found.push({article, heading:'', text:article.excerpt, anchor:'', score: inTitle ? 20 : 8});
      }
    }
  }
  return found.sort((a,b) => b.score - a.score);
}
