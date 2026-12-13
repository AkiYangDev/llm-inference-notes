import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {load} from 'cheerio';
import {rankSearchResults, matchesQuery} from '../site/assets/search.mjs';

const articles = JSON.parse(readFileSync(new URL('../_site/search.json', import.meta.url), 'utf8'));
for (const query of ['KV Cache', 'SGLang TP', 'DSpark', '不存在的关键词987xyz', '']) {
  const found = rankSearchResults(articles, query);
  assert.equal(new Set(found.map(r => r.article.url)).size, found.length, 'Duplicate document in results');
  for (const result of found) {
    assert.ok(articles.includes(result.article));
    if (result.anchor) assert.ok(result.article.sections.some(s => s.anchor === result.anchor));
  }
}
assert.equal(rankSearchResults(articles, '不存在的关键词987xyz').length, 0);
assert.equal(rankSearchResults(articles, '').length, articles.length);
assert.deepEqual(rankSearchResults(articles, 'DSpark'), rankSearchResults(articles, 'dspark'));
assert.ok(rankSearchResults(articles, 'SGLang TP').length > 0, 'Multi-term search should find content');
const titleHit = {title:'KV Cache', topic:'test', tags:[], excerpt:'Intro', url:'/exact/', sections:[]};
const longArticle = {title:'A long article', topic:'test', tags:[], excerpt:'Intro', url:'/long/', sections:Array.from({length:30}, (_, i) => ({heading:'KV Cache internals', text:'details', anchor:`section-${i}`}))};
const ranked = rankSearchResults([longArticle, titleHit], 'KV Cache');
assert.equal(ranked.length, 2);
assert.equal(ranked[0].article, titleHit, 'Exact title should outrank section matches');
assert.equal(ranked[1].anchor, 'section-0', 'Keep the best section deep link');
for (const [a,b] of [['KVCache','KV Cache'],['KV 缓存','KV Cache'],['PD分离','PD 分离'],['首字延迟','TTFT'],['ALL_TO_ALL','All-to-All'],['投机解码','speculative decoding']]) {
  assert.deepEqual(rankSearchResults(articles,a).map(r=>r.article.url),rankSearchResults(articles,b).map(r=>r.article.url), `Alias results differ: ${a} / ${b}`);
}
assert.equal(matchesQuery('TTFT 和 KV Cache', '首字延迟 KVCache'),true);
assert.equal(matchesQuery('TPOT', 'ITL'),false, 'Distinct timing metrics must not become aliases');
assert.equal(matchesQuery('AL', 'acceptance rate'),false, 'Acceptance length is not a measured acceptance rate');
assert.equal(matchesQuery('updated settings','TTFT'),false);
console.log(`Search checks passed: ${articles.length} documents, unique results, multi-term matching and section ranking.`);

// Cross-check the visible counts against the full archive, before client-side pagination.
const readPage = route => load(readFileSync(new URL(`../_site/${route}index.html`, import.meta.url), 'utf8'));
const home = readPage('');
const base = '/llm-inference-notes/';
const topicLinks = home('.topic-entries a');
const expectedTopics = new Set(articles.flatMap(a => a.topic_ids || []).map(id => `${base}topics/${id}/`));
assert.deepEqual(new Set(topicLinks.map((_, a) => home(a).attr('href')).get()), expectedTopics);
assert.equal(topicLinks.length, expectedTopics.size);
for (const link of home('.topic-entries a, .home-topics .topic-tiles a')) {
  const href = home(link).attr('href');
  assert.ok(href.startsWith(base + 'topics/') || href.startsWith(base + 'tags/'), href);
  const archive = readPage(href.slice(base.length));
  const count = archive('.archive-list .article-card').length;
  assert.equal(home(link).text().trim(), archive('h1').text().trim() + count + ' 篇', href);
}
assert.equal(home(`.home-sidebar a[href="${base}guides/"]`).length, 1);
console.log(`Homepage checks passed: ${topicLinks.length} topics, archive counts and reading guides.`);

const redirects = JSON.parse(readFileSync(new URL('../site/redirects.json', import.meta.url), 'utf8'));
for (const [oldRoute, newRoute] of Object.entries(redirects)) {
  const page = readFileSync(new URL(`../_site/${oldRoute}index.html`, import.meta.url), 'utf8');
  const script = page.match(/<script>([\s\S]*?)<\/script>/)[1];
  let destination;
  runInNewContext(script, {location: {search:'?from=bookmark', hash:'#section-2', replace: value => {destination = value;}}});
  assert.equal(destination, `/llm-inference-notes/${newRoute}?from=bookmark#section-2`);
}
console.log(`Redirect checks passed: ${Object.keys(redirects).length} legacy URLs preserve query and fragment.`);
