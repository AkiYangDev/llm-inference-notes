"""Validate generated search metadata and local navigation before deployment."""
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import json
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / '_site'
BASE = '/llm-inference-notes/'
ORIGIN = 'https://akiyangdev.github.io'
_redirects_path = REPO_ROOT / 'site/redirects.json'
REDIRECTS = json.loads(_redirects_path.read_text(encoding='utf-8')) if _redirects_path.exists() else {}
REDIRECT_INDEXES = {
    old.strip('/') + '/index.html': new.strip('/') + '/'
    for old, new in REDIRECTS.items()
}

class Page(HTMLParser):
    def __init__(self, text):
        super().__init__(); self.meta = {}; self.links = []; self.schema = ''; self.in_schema = False
        self.ids = set(); self.assets = []; self.h1_count = 0; self.diagram_images = []
        self.feed(text)
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids, ('Duplicate HTML id', a['id'])
            self.ids.add(a['id'])
        if tag == 'h1': self.h1_count += 1
        if tag in ('img', 'script') and a.get('src'): self.assets.append(a['src'])
        if tag == 'img' and a.get('data-svg-theme') in ('light', 'dark'):
            self.diagram_images.append(a)
        if tag == 'meta': self.meta[a.get('name', a.get('property'))] = a.get('content', '')
        if tag in ('a', 'link') and 'href' in a: self.links.append(a)
        if tag == 'script' and a.get('type') == 'application/ld+json': self.in_schema = True
    def handle_endtag(self, tag):
        if tag == 'script': self.in_schema = False
    def handle_data(self, text):
        if self.in_schema: self.schema += text

urls = {node.text for node in ET.parse(ROOT / 'sitemap.xml').findall('.//{*}loc')}
pages = list(ROOT.rglob('*.html'))
parsed_pages = {path: Page(path.read_text(encoding='utf-8')) for path in pages}
for path in pages:
    relative = path.relative_to(ROOT).as_posix()
    route = relative.removesuffix('index.html')
    page = parsed_pages[path]
    canonical = [a['href'] for a in page.links if a.get('rel') == 'canonical']
    assert page.meta.get('description'), (relative, 'description')

    if relative in REDIRECT_INDEXES:
        target_route = REDIRECT_INDEXES[relative]
        target_url = ORIGIN + BASE + target_route
        assert canonical == [target_url], (relative, 'redirect canonical')
        assert 'noindex' in page.meta.get('robots', ''), (relative, 'redirect robots')
        if target_route.startswith('tags/'):
            target_page = parsed_pages[ROOT / target_route / 'index.html']
            assert 'noindex' in target_page.meta['robots'] and target_url not in urls
            assert target_url in [a['href'] for a in target_page.links if a.get('rel') == 'canonical']
        else:
            assert target_url in urls, (relative, 'redirect target missing from sitemap')
    else:
        assert page.h1_count == 1, (relative, 'Expected one main heading')
        assert canonical == [ORIGIN + BASE + route], (relative, 'canonical')
        assert page.meta.get('og:url') == canonical[0], (relative, 'Open Graph URL')
        assert page.meta.get('og:title') and page.meta.get('og:description'), (relative, 'Open Graph text')
        assert page.meta.get('og:image') == page.meta.get('twitter:image'), (relative, 'Social cover')
        schema = json.loads(page.schema)
        assert schema['url'] == canonical[0]
        is_tag_archive = relative.startswith('tags/')
        if relative == '404.html' or is_tag_archive:
            assert 'noindex' in page.meta['robots'] and canonical[0] not in urls
        else:
            assert 'noindex' not in page.meta.get('robots', '') and canonical[0] in urls
        if relative.startswith('articles/') and relative != 'articles/index.html':
            assert schema['@type'] == 'BlogPosting'

    for href in [a['href'] for a in page.links] + page.assets + [page.meta.get('og:image', '')]:
        url = urlsplit(href)
        if url.netloc and url.netloc != urlsplit(ORIGIN).netloc: continue
        if url.path.startswith(BASE):
            target = ROOT / unquote(url.path[len(BASE):])
            if url.path.endswith('/'): target /= 'index.html'
        elif not url.path and url.fragment:
            target = path
        else:
            continue
        assert target.exists(), (relative, href)
        if url.fragment and target in parsed_pages:
            assert unquote(url.fragment) in parsed_pages[target].ids, (relative, 'Missing anchor', href)

tag_pages = [
    p for p in pages if p.relative_to(ROOT).as_posix().startswith('tags/')
    and p.relative_to(ROOT).as_posix() not in REDIRECT_INDEXES
]
assert len(urls) == len(pages) - 1 - len(REDIRECT_INDEXES) - len(tag_pages)
items = ET.parse(ROOT / 'feed.xml').findall('./channel/item')
feed_dates = [parsedate_to_datetime(date).timestamp() if (date := item.findtext('pubDate')) else float('-inf') for item in items]
assert feed_dates == sorted(feed_dates, reverse=True), 'RSS items must be newest first by publication time'
article_pages = [
    p for p in (ROOT / 'articles').glob('*/*/index.html')
    if p.relative_to(ROOT).as_posix() not in REDIRECT_INDEXES
]
assert len(items) == len(article_pages)
print(f'Site checks passed: {len(pages)} pages, {len(urls)} sitemap URLs, {len(items)} feed entries, {len(REDIRECT_INDEXES)} redirects.')

# Tag archives must contain exactly their members, and card links cannot nest.
import hashlib
articles = [a for a in json.loads((ROOT / 'search.json').read_text(encoding='utf-8')) if a.get('kind') != 'skill']
ROLES = {'entry', 'advanced', 'deep', 'reference'}
assert {a.get('role') for a in articles} <= ROLES, 'Unknown content role in search index'
assert all(a.get('role') in ROLES for a in articles), 'Every article needs a content role'

# Every published Markdown document must have a generated article route.
source_docs = sorted(
    p for p in (REPO_ROOT / 'docs').rglob('*.md')
    if p.name != 'README.md'
)
expected_article_urls = {
    BASE + 'articles/' + p.parent.name + '/' + p.stem + '/'
    for p in source_docs
}
generated_article_urls = {a['url'] for a in articles}
assert generated_article_urls == expected_article_urls, (
    'article publication mismatch',
    sorted(expected_article_urls - generated_article_urls),
    sorted(generated_article_urls - expected_article_urls),
)

class Cards(HTMLParser):
    def __init__(self, text):
        super().__init__(); self.urls = []; self.active = []; self.depth = 0; self.in_filters = False; self.feed(text)
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'nav' and {'tag-filters', 'topic-filters'}.intersection(a.get('class', '').split()):
            self.in_filters = True
        if tag == 'a':
            assert not self.depth, 'Nested anchors break tag navigation'
            self.depth += 1
            if 'card-main' in a.get('class', '').split(): self.urls.append(a['href'])
            if self.in_filters and a.get('aria-current') == 'page': self.active.append(a['href'])
    def handle_endtag(self, tag):
        if tag == 'a': self.depth -= 1
        if tag == 'nav': self.in_filters = False

for tag in {t for a in articles for t in a['tags']}:
    slug = hashlib.sha256(tag.encode('utf-8')).hexdigest()[:12]
    route = f'tags/{slug}/'
    parsed = Cards((ROOT / route / 'index.html').read_text(encoding='utf-8'))
    assert set(parsed.urls) == {a['url'] for a in articles if tag in a['tags']}, tag
    assert parsed.active == [BASE + route], (tag, parsed.active)

catalog = Cards((ROOT / 'articles/index.html').read_text(encoding='utf-8'))
assert len(catalog.urls) == len(articles) and set(catalog.urls) == generated_article_urls
assert catalog.active == [BASE + 'articles/']

for topic in {t for a in articles for t in a['topic_ids']}:
    route = f'topics/{topic}/'
    parsed = Cards((ROOT / route / 'index.html').read_text(encoding='utf-8'))
    members = {a['url'] for a in articles if topic in a['topic_ids']}
    assert len(parsed.urls) == len(members) and set(parsed.urls) == members, topic
    assert parsed.active == [BASE + route], (topic, parsed.active)

for article in articles:
    assert article['topic_id'] in article['topic_ids'], article['url']
    for tag, topic in [('SGLang', 'sglang'), ('Ascend', 'ascend')]:
        if tag in article['tags']:
            assert topic in article['topic_ids'], (article['url'], tag)

assert all(
    'Ascend' in a['tags'] for a in articles if any(t.startswith('Ascend ') for t in a['tags'])
), 'Ascend platform tag omits articles with model-specific tags'

for role in ROLES:
    route = f'levels/{role}/'
    parsed = Cards((ROOT / route / 'index.html').read_text(encoding='utf-8'))
    assert set(parsed.urls) == {a['url'] for a in articles if a['role'] == role}, role
    assert parsed.active == [BASE + route], (role, parsed.active)

published_at = {
    a['url']: datetime.fromisoformat(a['published']).timestamp() if a.get('published') else float('-inf')
    for a in articles
}
for page in pages:
    parsed = Cards(page.read_text(encoding='utf-8'))
    route = page.relative_to(ROOT).as_posix()
    if route == 'articles/index.html' or route.startswith(('topics/', 'tags/', 'levels/')):
        dates = [published_at[url] for url in parsed.urls]
        assert dates == sorted(dates, reverse=True), (route, 'Expected newest publications first')
print('Topic/tag/role membership, archive order, selected filters and non-nested navigation checks passed.')

# Public article cards, formulas and highlighting must survive without a CDN.
import struct
covers = set()
math_count = code_count = 0
for path in article_pages:
    page = parsed_pages[path]
    cover = page.meta['og:image']
    assert '/assets/cards/' in cover and cover not in covers, ('Missing unique article card', path)
    covers.add(cover)
    png = ROOT / urlsplit(cover).path.removeprefix(BASE)
    assert struct.unpack('>II', png.read_bytes()[16:24]) == (1200, 630), png
    content = path.read_text(encoding='utf-8')
    math_count += content.count('math-rendered')
    code_count += content.count('class="hljs') + content.count(' hljs"')
    assert 'id="toc-dialog"' in content, ('Missing mobile directory', path)
assert math_count > 0 and code_count > 0, 'Static math/code rendering did not run'
vendor = ROOT / 'assets/vendor'
assert not list(vendor.glob('mermaid*.js')) and (vendor / 'katex.min.css').is_file()
app_asset, = (ROOT / 'assets').glob('app.*.js')
assert 'vendor/mermaid' not in app_asset.read_text(encoding='utf-8')
assert (vendor / 'fonts').is_dir()
assert 'cdn.jsdelivr.net' not in (REPO_ROOT / 'site/assets/app.js').read_text(encoding='utf-8')
assert (ROOT / 'guides/index.html').is_file()
diagram_count = 0
for path, page in parsed_pages.items():
    count = path.read_text(encoding='utf-8').count('class="diagram-source"')
    diagram_count += count
    for theme in ('light', 'dark'):
        images = [image for image in page.diagram_images if image['data-svg-theme'] == theme]
        assert len(images) == count, (path, theme, count, len(images))
        for image in images:
            assert image['src'].startswith(BASE + 'assets/diagrams/')
            svg = ET.parse(ROOT / image['src'].removeprefix(BASE)).getroot()
            assert svg.tag == '{http://www.w3.org/2000/svg}svg'
            assert float(svg.attrib['width']) == int(image['width']) > 0
            assert float(svg.attrib['height']) == int(image['height']) > 0
            assert 'Unsupported markdown:' not in ''.join(svg.itertext()), (path, image['src'])
assert diagram_count > 0, 'Static Mermaid rendering did not run'
print(f'Reading checks passed: {len(covers)} unique PNG cards, {math_count} formulas, {diagram_count} Mermaid diagrams in two themes.')
