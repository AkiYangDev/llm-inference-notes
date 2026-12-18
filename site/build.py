"""Build the public reading site from published Markdown; no client framework required."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from html.parser import HTMLParser
from xml.etree import ElementTree
import html
import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import markdown
from math_blocks import MathBlocksExtension
from publishing import SITE_NAME, history, evidence_panel, metadata, feeds, PAGES, verification_meta
from reading import reading_minutes, mobile_directory, source_status
from skill_catalog import load_catalog, package_skills, catalog_html
from social_cards import make_card, make_site_cover, prune_card_cache

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '_site'
BASE = '/llm-inference-notes/'
ORIGIN = 'https://akiyangdev.github.io'
REPO = 'https://github.com/AkiYangDev/llm-inference-notes'
TOPICS = {
    'sglang': 'SGLang',
    'ascend': 'Ascend',
    'fundamentals': '推理基础',
    'distributed': '分布式推理',
    'speculative-decoding': '投机解码',
    'performance': '性能分析',
    'benchmark-tuning': '压测与调优',
    'engineering-practice': '工程实践',
    'pr-reviews': 'PR 精读',
}
TOPIC_GROUPS = {
    '框架与平台': ('sglang', 'ascend'),
    '技术主题': ('fundamentals', 'distributed', 'speculative-decoding'),
    '文章类型': ('performance', 'benchmark-tuning', 'engineering-practice', 'pr-reviews'),
}
TOPIC_DESCRIPTIONS = {
    'sglang': 'SGLang 的源码解析、运行调度、部署调优和工程排查。',
    'ascend': 'Ascend 上的模型部署、算子与通信、性能实测和工程排查。',
    'fundamentals': '从 Prefill、Decode 和推理术语入手，理解一次请求如何执行。',
    'distributed': '沿模型切分、专家路由、跨卡通信与 PD 分离理解多卡推理。',
    'speculative-decoding': '从草稿生成、验证与接受机制，读到 DSpark 实现和性能实测。',
    'performance': '分析推理耗时、资源开销与瓶颈，沿执行链解释性能差异。',
    'benchmark-tuning': '从压测口径、启动配置和参数对照，找到可验证的调优方法。',
    'engineering-practice': '部署和调优过程中遇到的工程问题、排查路径与复盘。',
    'pr-reviews': '沿代码差异精读上游 PR，理解改动、边界条件和影响。',
}
TAG_TOPICS = {
    'SGLang': 'sglang',
    'Ascend': 'ascend',
    '分布式推理': 'distributed',
    '投机解码': 'speculative-decoding',
}
ARTICLE_TYPE_TOPICS = {
    '性能分析': 'performance',
    '压测实践': 'benchmark-tuning',
    '调优实践': 'benchmark-tuning',
    '性能调优': 'benchmark-tuning',
    '工程实践': 'engineering-practice',
    '工程复盘': 'engineering-practice',
    '工程排查': 'engineering-practice',
    '故障排查': 'engineering-practice',
    'PR 精读': 'pr-reviews',
}
HOME_TAGS = ('入门', 'EPLB', 'DeepSeek-V4', 'DSpark', 'MoE', 'PD 分离', 'KV Cache', '前缀缓存')
CONTENT_ROLES = {
    'entry': {'label': '入门', 'description': '从具体问题开始，理解推理系统的基础概念，找到适合自己的第一篇文章。'},
    'advanced': {'label': '进阶', 'description': '从概念走向实现，适合已经掌握基础概念后继续进入 SGLang 与 DeepSeek 工程链路。'},
    'deep': {'label': '深入研究', 'description': '源码、性能、投机解码与 PR 级深挖，面向正在做推理工程的人。'},
    'reference': {'label': '速查', 'description': '可反复查阅的名词表、并行拓扑、通信语义与知识地图。'},
}
DESCRIPTION = 'AkiYang 的大模型推理工程文档：SGLang、Ascend、源码与性能分析。'


def esc(value):
    return html.escape(str(value), quote=True)


def title_html(title, *, keep=(), article_heading=False):
    terms = ('Chat Completion', 'DeepSeek-V4', 'Ascend NPU', 'KV Cache', '热前缀压测', 'Draft / Verify')
    if article_heading:
        terms += ('为什么性能不同', '从计算形状', '执行开销')
    pattern = '|'.join(re.escape(term) for term in sorted((*terms, *keep), key=len, reverse=True))
    chunks = re.split(f'({pattern})', title)
    return ''.join(
        f'<span class="title-phrase">{esc(chunk)}</span>' if index % 2 else esc(chunk)
        for index, chunk in enumerate(chunks)
    )


def asset_version():
    files = ['site/assets/style.css', 'site/assets/app.js', 'site/assets/search.mjs', 'site/assets/favicon.svg', 'scripts/enhance_site.mjs', 'pnpm-lock.yaml']
    return hashlib.sha256(b''.join((ROOT / name).read_bytes() for name in files)).hexdigest()[:12]


def shell(title, body, kind='home', route='', description=DESCRIPTION, dates=None, browser_title=None, meta_description=None, indexable=True, social_image=None):
    version = asset_version()
    browser_title = browser_title or title
    meta_description = meta_description or description
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(browser_title)} · AkiYang</title><meta name="description" content="{esc(meta_description)}">
{metadata(title, meta_description, kind, route, ORIGIN, BASE, dates, indexable=indexable, social_image=social_image)}
{verification_meta(ROOT)}
<link rel="canonical" href="{ORIGIN}{BASE}{route}"><meta name="color-scheme" content="light dark">
<!-- The site already provides a reader-controlled light/dark switch. -->
<meta name="darkreader-lock">
<link rel="icon" href="{BASE}assets/favicon.svg?v={version}" type="image/svg+xml">
<script>try{{const t=localStorage.getItem('aki-theme');document.documentElement.dataset.theme=t||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')}}catch(e){{}}</script>
<link rel="stylesheet" href="{BASE}assets/style.{version}.css">
<script type="module" src="{BASE}assets/app.{version}.js"></script></head><body class="{kind}" id="top">
<a class="skip" href="#main">跳至正文</a><header class="header"><div class="header-inner">
<a class="brand" href="{BASE}" aria-label="AkiYang 首页"><img class="brand-icon" src="{BASE}assets/favicon.svg?v={version}" width="32" height="32" alt=""><span>AkiYang</span></a>
<nav aria-label="主导航"><a class="nav-home" href="{BASE}"{' aria-current="page"' if kind == 'home' else ''}>首页</a><a class="nav-articles" href="{BASE}articles/"{' aria-current="page"' if kind == 'archive-page' else (' aria-current="location"' if kind == 'article-page' else '')}>文章</a><a class="nav-series" href="{BASE}series/"{' aria-current="page"' if kind == 'series-index-page' else ''}>阅读地图</a><a class="nav-guides" href="{BASE}guides/"{' aria-current="page"' if kind == 'guides-page' else ''}>问题选读</a><a class="nav-skills" href="{BASE}skills/"{' aria-current="page"' if 'skill' in kind else ''}>Skills</a><button class="search-trigger" type="button" aria-label="搜索文章与 Skills"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/></svg><span>搜索</span><kbd>/</kbd></button><a class="nav-github" href="{REPO}" target="_blank" rel="noopener noreferrer" aria-label="GitHub"><svg class="nav-github-mark" viewBox="0 0 16 16" aria-hidden="true"><path d="M6.766 11.328c-2.063-.25-3.516-1.734-3.516-3.656 0-.781.281-1.625.75-2.188-.203-.515-.172-1.609.063-2.062.625-.078 1.468.25 1.968.703.594-.187 1.219-.281 1.985-.281.765 0 1.39.094 1.953.265.484-.437 1.344-.765 1.969-.687.218.422.25 1.515.046 2.047.5.593.766 1.39.766 2.203 0 1.922-1.453 3.375-3.547 3.64.531.344.89 1.094.89 1.954v1.625c0 .468.391.734.86.547C13.781 14.359 16 11.53 16 8.03 16 3.61 12.406 0 7.984 0 3.563 0 0 3.61 0 8.031a7.88 7.88 0 0 0 5.172 7.422c.422.156.828-.125.828-.547v-1.25c-.219.094-.5.156-.75.156-1.031 0-1.64-.562-2.078-1.609-.172-.422-.36-.672-.719-.719-.187-.015-.25-.093-.25-.187 0-.188.313-.328.625-.328.453 0 .844.281 1.25.86.313.452.64.655 1.031.655s.641-.14 1-.5c.266-.265.47-.5.657-.656"/></svg></a><button class="theme-toggle icon-button" aria-label="切换深色模式" title="切换深色模式"><svg class="moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 13A8.5 8.5 0 0 1 11 3.5 8.5 8.5 0 1 0 20.5 13Z"/></svg><svg class="sun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></svg></button><button class="menu-toggle" aria-label="打开导航菜单" aria-controls="menu-dialog" hidden>菜单</button></nav></div></header>
{body}
<footer class="footer wrap"><a href="{BASE}" class="footer-brand">AkiYang<span>{SITE_NAME}</span></a><div><a href="{BASE}articles/?saved=1">稍后阅读</a><a href="{BASE}feed.xml">RSS 订阅</a><a href="{BASE}sitemap.xml">站点地图</a><a href="{BASE}credits/">插画来源</a><a href="{REPO}">源代码 ↗</a><span>独立个人站 · 非 DeepSeek 官方</span></div></footer>
<dialog id="menu-dialog" aria-labelledby="menu-title"><div class="dialog-top"><h2 id="menu-title">网站导航</h2><button class="close-menu icon-button" aria-label="关闭导航菜单">×</button></div><nav aria-label="移动端导航"><a href="{BASE}">首页</a><a href="{BASE}articles/">全部文章</a><a href="{BASE}series/">阅读地图</a><a href="{BASE}guides/">问题选读</a><a href="{BASE}articles/?saved=1">稍后阅读</a><a href="{BASE}skills/">Skills</a><a href="{BASE}feed.xml">RSS 订阅</a><a href="{REPO}" target="_blank" rel="noopener noreferrer">GitHub ↗</a></nav></dialog>
<dialog id="search-dialog" aria-labelledby="search-title"><div class="dialog-top"><h2 id="search-title"><span class="mascot mascot-search" aria-hidden="true"></span>搜索文章与 Skills</h2><button class="close-search icon-button" aria-label="关闭搜索">×</button></div><label for="search-input" class="sr-only">搜索标题、章节或正文</label><input id="search-input" type="search" placeholder="搜索标题、章节或正文…" autocomplete="off"><div class="search-suggestions" aria-label="常用搜索"><button data-search-query="SGLang">SGLang</button><button data-search-query="KV Cache">KV Cache</button><button data-search-query="EPLB">EPLB</button><button data-search-query="Roofline">Roofline</button><button data-search-query="MegaMoE">MegaMoE</button><button data-search-query="压测">压测</button><button data-search-query="Ascend 910C">Ascend 910C</button></div><div id="search-results" aria-live="polite"></div><p class="dialog-hint">↑ ↓ 选择 · Enter 打开 · Esc 关闭 · Ctrl / ⌘ K 搜索</p></dialog>
<dialog id="diagram-dialog" aria-labelledby="diagram-title"><div class="dialog-top"><h2 id="diagram-title">工程图</h2><div class="diagram-controls"><button class="zoom-out icon-button" aria-label="缩小工程图">−</button><button class="zoom-reset" aria-label="工程图适应窗口">适应窗口</button><button class="zoom-in icon-button" aria-label="放大工程图">+</button><button class="close-diagram icon-button" aria-label="关闭工程图">×</button></div></div><div id="diagram-view" tabindex="0" aria-label="工程图，可滚动查看"></div></dialog>
<div class="toast" role="status" aria-live="polite"></div></body></html>'''


class SearchSections(HTMLParser):
    """Index human-readable content by heading, omitting diagram source."""
    def __init__(self):
        super().__init__()
        self.sections = [{'heading': '文章导读', 'anchor': '', 'parts': []}]
        self.heading = False
        self.skip = 0
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'div' and (self.skip or 'diagram' in attrs.get('class', '').split()):
            self.skip += 1
        if self.skip:
            return
        if tag in ('h2', 'h3'):
            self.sections.append({'heading': '', 'anchor': attrs.get('id', ''), 'parts': []})
            self.heading = True
    def handle_endtag(self, tag):
        if self.skip:
            if tag == 'div':
                self.skip -= 1
            return
        if tag in ('h2', 'h3'):
            self.heading = False
    def handle_data(self, data):
        if self.skip:
            return
        if self.heading:
            self.sections[-1]['heading'] += data
        else:
            self.sections[-1]['parts'].append(data)
    def result(self):
        return [{'heading': s['heading'], 'anchor': s['anchor'], 'text': re.sub(r'\s+', ' ', ' '.join(s['parts'])).strip()} for s in self.sections]


def tag_slug(tag):
    # ASCII route independent of label punctuation and translation.
    return hashlib.sha256(tag.encode('utf-8')).hexdigest()[:12]


def tag_links(tags):
    return ''.join(f'<a class="content-tag" href="{BASE}tags/{tag_slug(tag)}/">{esc(tag)}</a>' for tag in tags)


def icon(path):
    return f'<svg class="line-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="{path}"/></svg>'


TOPIC_ICONS = {
    'fundamentals': 'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',
    'ascend': 'M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
    'sglang': 'M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
    'distributed': 'M9 3h6v6H9zM2 16h6v5H2zM16 16h6v5h-6zM12 9v3M5 16v-4h14v4',
    'performance': 'M4 19a10 10 0 1 1 16 0zM12 15l5-6M5 12h1m6-6v1',
    'speculative-decoding': 'M13 2L4 14h7l-1 8 10-12h-8z',
    'benchmark-tuning': 'M3 6h5m4 0h9M3 12h11m4 0h3M3 18h5m4 0h9M8 4h4v4H8zM14 10h4v4h-4zM8 16h4v4H8z',
    'engineering-practice': 'M4 7h16a1 1 0 0 1 1 1v11H3V8a1 1 0 0 1 1-1zM8 7V4h8v3M3 12h18M10 12v2h4v-2',
    'pr-reviews': 'M7 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M5 7v10m2 2a2 2 0 1 1-4 0 2 2 0 1 1 4 0M20 19a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 17V9q0-3-3-3h-4m3-3-3 3 3 3',
}


def article_row(article, *, recent=False, home=False):
    search_text = ' '.join([article['title'], article['excerpt'], article['topic'], *article['tags']])
    summary = article.get('home_summary') if home else None
    title = title_html(article['title'], keep=article.get('title_keep', ()))
    date = article.get('published' if recent else 'modified', '')
    date_label = '发布日期' if recent else '最近更新'
    stamp = f'<time class="card-date" datetime="{esc(date)}" title="{date_label}">{date[:10]}</time>' if date else ''
    url = article['url']
    clock_icon = icon('M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2')
    return f"""<article class="article-card" data-url="{url}" data-search="{esc(search_text)}" data-minutes="{article['minutes']}" data-published="{esc(article.get('published', ''))}" data-modified="{esc(article.get('modified', ''))}">
<a class="card-main" href="{url}"><h3>{title}</h3><p>{esc(summary or article['excerpt'])}</p></a>
<div class="card-meta"><span class="card-topic">{esc(article['category'])}</span>{stamp}<span class="card-time">{clock_icon}{article['minutes']} 分钟</span><span class="read-badge" hidden>已读</span></div>
{bookmark_button(url, article['title'])}</article>"""


def bookmark_button(url, title):
    return f'''<button class="bookmark-button" type="button" data-bookmark="{url}" data-title="{esc(title)}" aria-pressed="false" aria-label="稍后阅读：{esc(title)}" title="稍后阅读" hidden><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4h12v17l-6-4-6 4Z"/></svg><span>稍后读</span></button>'''


def reading_toolbar(url, title):
    return f'''<details class="reading-settings" name="article-options" hidden><summary>阅读设置</summary><div class="reading-toolbar article-option-panel" role="group" aria-label="阅读工具">{bookmark_button(url, title)}<div class="font-controls"><span>字号</span><button class="font-smaller" aria-label="减小正文字号">A−</button><output class="font-value" aria-live="polite">18</output><button class="font-larger" aria-label="增大正文字号">A+</button></div><button class="focus-toggle" aria-pressed="false">专注阅读</button><button type="button" class="forget-position" hidden>清除上次阅读位置</button></div></details>'''


def related_articles(article, articles):
    def score(other):
        return 3 * (article['topic_id'] == other['topic_id']) + len(set(article['tags']) & set(other['tags']))
    candidates = sorted((a for a in articles if a['url'] != article['url'] and score(a)), key=score, reverse=True)[:3]
    if not candidates:
        return ''
    links = ''.join(f'<a href="{a["url"]}"><span>{esc(a["topic"])} · {a["minutes"]} 分钟</span><strong>{esc(a["title"])}</strong></a>' for a in candidates)
    return f'<section class="related-articles" aria-label="延伸阅读"><h2>接着读</h2><div>{links}</div></section>'


def render_document(path, routes):
    source = path.read_text(encoding="utf-8")
    md = markdown.Markdown(extensions=['fenced_code', 'tables', 'toc', 'sane_lists', 'md_in_html', MathBlocksExtension()], extension_configs={'toc': {'permalink': False}})
    rendered = md.convert(re.sub(r'^# .+\n', '', source, count=1))
    diagram = (
        '<div class="diagram">'
        r'<details class="diagram-source"><summary>查看 Mermaid 源码</summary><pre>\1</pre></details></div>'
    )
    rendered = re.sub(r'<pre><code class="language-mermaid">([\s\S]*?)</code></pre>', diagram, rendered)
    rendered = re.sub(r'(<table>[\s\S]*?</table>)', r'<div class="table-wrap"><p class="table-hint" hidden>表格可左右滑动 →</p><div class="table-scroll" tabindex="0" role="region" aria-label="可横向滚动的表格">\1</div></div>', rendered)
    def link(match):
        attr, destination = match.group(1), html.unescape(match.group(2))
        if destination.startswith(('http:', 'https:', '#', 'mailto:', 'data:', '/')):
            return match.group(0)
        file_part, _, fragment = destination.partition('#')
        target = (path.parent / file_part).resolve()
        dest = target.relative_to(ROOT).as_posix()
        image_attrs = ''
        if target.suffix.lower() in ('.svg', '.png', '.jpg', '.jpeg', '.webp', '.gif') and dest.startswith('assets/'):
            resolved = BASE + 'media/' + quote(dest.removeprefix('assets/'))
            if attr == 'src' and target.suffix.lower() == '.svg' and target.is_file():
                svg = target.read_bytes()
                if b'@media (prefers-color-scheme: dark)' in svg:
                    image_attrs = ' data-svg-theme="auto"'
                    dimensions = ElementTree.fromstring(svg).attrib
                    for dimension in ('width', 'height'):
                        value = dimensions.get(dimension, '')
                        if value.isascii() and value.isdecimal():
                            image_attrs += f' {dimension}="{value}"'
        elif attr == 'href' and target in routes:
            resolved = routes[target]
        else:
            prefix = REPO + '/blob/main/' if attr == 'href' else 'https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/'
            resolved = prefix + quote(dest)
        return f'{attr}="{esc(resolved + ("#" + fragment if fragment else ""))}"{image_attrs}'
    rendered = re.sub(r'(href|src)="([^"]+)"', link, rendered)
    rendered = re.sub(r'<img ', '<img loading="lazy" decoding="async" ', rendered)
    rendered = re.sub(r'<a href="(https://github.com/[^" ]+/blob/[a-f0-9]{40}/[^" ]+)"', r'<a class="source-reference" title="跳转到文章引用的固定版本源码" href="\1"', rendered)
    return md, rendered


def skill_card(skill):
    return f'''<a class="skill-card" href="{skill['url']}"><h3>{esc(skill['title'])}</h3><p>{esc(skill['excerpt'])}</p><span class="skill-card-link">介绍与使用 <span aria-hidden="true">→</span></span></a>'''


def build_skills(paths, routes):
    catalog = load_catalog(ROOT)
    package_skills(ROOT, OUT, catalog, REPO)
    skills = []
    for path in paths:
        source = path.read_text(encoding='utf-8')
        heading = re.search(r'^# (.+)$', source, re.M)
        if not heading:
            raise ValueError(f'Skill README needs a title: {path}')
        title = heading.group(1)
        md, rendered = render_document(path, routes)
        parser = SearchSections()
        parser.feed(rendered)
        sections = parser.result()
        sections[0]['heading'] = 'Skill 介绍'
        first_paragraph = re.search(r'<p>([\s\S]*?)</p>', rendered)
        excerpt = html.unescape(re.sub(r'<[^>]+>', '', first_paragraph.group(1))) if first_paragraph else title
        excerpt = excerpt[:160]
        slug = path.parent.name
        url = routes[path.resolve()]
        skill = {'title': title, 'topic': 'Skills', 'kind': 'skill', 'url': url, 'excerpt': excerpt, 'sections': sections}
        entry = catalog.get(slug)
        category = '工程方法'
        download = ''
        if entry:
            category = esc(entry['group'] + ' · ' + entry['origin'])
            skill['tags'] = [slug, entry['group'], entry['origin']]
            download = f'<a class="kit-single" download href="{BASE}skills/{slug}.zip">下载技能 ZIP ↓</a>'
        skills.append(skill)
        source_dir = REPO + '/tree/main/' + path.parent.relative_to(ROOT).as_posix()
        rules_url = REPO + '/blob/main/' + (path.parent / 'SKILL.md').relative_to(ROOT).as_posix()
        body = f'''<div class="reading-progress" aria-hidden="true"></div><main id="main" class="article-layout wrap"><div class="article-column"><nav class="breadcrumbs" aria-label="当前位置"><a href="{BASE}skills/">Skills</a><span>/</span><span>介绍与使用</span></nav><header class="article-header skill-header"><p class="skill-id">{esc(slug)}</p><h1>{esc(title)}</h1><div class="article-meta"><span>{category}</span>{download}<a href="{source_dir}" target="_blank" rel="noopener noreferrer">GitHub 目录 ↗</a><a href="{rules_url}" target="_blank" rel="noopener noreferrer">查看规则 ↗</a><button class="copy-link">复制链接</button></div></header><details class="mobile-toc"><summary>本页目录 <span aria-hidden="true">⌄</span></summary>{md.toc}</details><article class="prose">{rendered}</article><div class="article-end"><a href="{BASE}skills/" class="text-link">← 全部 Skills</a><a href="{source_dir}" class="text-link" target="_blank" rel="noopener noreferrer">在 GitHub 查看文件 ↗</a></div></div><aside class="toc-panel" aria-label="章节导航"><span class="toc-label">本页目录</span>{md.toc}<a class="back-top" href="#top">↑ 回到顶部</a></aside></main>'''
        dest = OUT / 'skills' / slug / 'index.html'
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(shell(title, body + mobile_directory(md.toc), 'article-page skill-page', f'skills/{slug}/', excerpt), encoding='utf-8')
    intro = '可复用的工程方法，面向源码研究、技术写作与内容审核。'
    root_readme = ROOT / 'skills/README.md'
    if root_readme.exists():
        _, root_html = render_document(root_readme, routes)
        paragraph = re.search(r'<p>([\s\S]*?)</p>', root_html)
        if paragraph:
            intro = html.unescape(re.sub(r'<[^>]+>', '', paragraph.group(1)))
    page = catalog_html(BASE, REPO, skills, catalog)
    (OUT / 'skills/index.html').write_text(shell('SGLang 开发 Skills', page, 'skills-index-page', 'skills/', intro), encoding='utf-8')
    order = {slug: i for i, slug in enumerate(catalog)}
    return sorted(skills, key=lambda item: order.get(item['url'].rstrip('/').split('/')[-1], len(order)))


def published_series(paths, routes):
    """Only existing, titled articles participate in order and navigation."""
    available = {p.relative_to(ROOT).as_posix(): p for p in paths}
    series = []
    seen = set()
    for spec in json.loads((ROOT / 'site/series.json').read_text(encoding='utf-8')):
        items = []
        for entry in spec['items']:
            if entry['path'] in seen:
                raise ValueError('Duplicate series article: ' + entry['path'])
            seen.add(entry['path'])
            path = available.get(entry['path'])
            if path is None:
                continue
            heading = re.search(r'^# (.+)$', path.read_text(encoding='utf-8'), re.M)
            if heading:
                items.append({**entry, 'title': heading.group(1), 'url': routes[path.resolve()]})
        if items:
            series.append({**spec, 'items': items, 'url': BASE + 'series/#' + spec['id']})
    return series


def series_navigation(series, current=None, overview=False):
    if not series:
        return ''
    items = series['items']
    current_index = next((i for i, item in enumerate(items) if item['path'] == current), None)
    count = f'{current_index + 1:02d} / {len(items):02d}' if current_index is not None else f'{len(items)} 篇'
    links = ''.join(f'<li><a href="{item["url"]}"' + (' aria-current="page"' if item['path'] == current else '') + f' title="{esc(item["title"])}"><span class="series-number">{i+1:02d}</span><span>{esc(item["label"])}</span></a></li>' for i, item in enumerate(items))
    identity = f' id="{series["id"]}"' if overview else ''
    heading = f'<h2>{esc(series["title"])}</h2>' if overview else f'<a href="{series["url"]}">{esc(series["title"])}</a>'
    return f'<nav class="series-nav"{identity} aria-label="{esc(series["title"])}"><div class="series-heading">{heading}<span>{count}</span></div><ol>{links}</ol></nav>'


def series_pager(series, current):
    if not series:
        return ''
    items = series['items']
    position = next(i for i, item in enumerate(items) if item['path'] == current)
    links = []
    for offset, label, arrow, relation in [(-1, '上一篇', '←', 'prev'), (1, '下一篇', '→', 'next')]:
        index = position + offset
        if 0 <= index < len(items):
            item = items[index]
            links.append(f'<a class="series-page-link {relation}" rel="{relation}" href="{item["url"]}"><span class="pager-label">{arrow} {label}</span><strong>{esc(item["label"])}</strong><span class="pager-title">{esc(item["title"])}</span></a>')
    return '<nav class="series-pager" aria-label="系列前后篇">' + ''.join(links) + '</nav>' if links else ''


SERIES_STAGES = [
    ('foundation', '阶段一 · 零基础入门', '零基础入门', {'ai-infra-foundation'}),
    ('engine', '阶段二 · 引擎与分布式', '引擎与分布式', {'sglang-core', 'distributed-inference', 'speculative-decoding', 'eplb'}),
    ('performance', '阶段三 · 压测与 Ascend 实战', '压测与 Ascend', {'ascend-execution', 'sglang-serving-tuning', 'sglang-aisbench-practice', 'ascend-910c-tuning-cases'}),
    ('advanced', '阶段四 · 自动化与 PR 精读', '自动化与 PR', {'ai-driven-inference-autotuning', 'sglang-pr-reviews'}),
]


def series_stage_for(series_id):
    for stage_id, stage_label, stage_short, members in SERIES_STAGES:
        if series_id in members:
            return stage_id, stage_label, stage_short
    return SERIES_STAGES[-1][0], SERIES_STAGES[-1][1], SERIES_STAGES[-1][2]


def reading_map(series, articles):
    lookup = {a['url']: a for a in articles}
    blocks = []
    for group in series:
        stage_id, stage_label, stage_short = series_stage_for(group['id'])
        total = sum(lookup[item['url']]['minutes'] for item in group['items'])
        fold_limit = 6 if len(group['items']) > 10 else 0
        nodes = []
        for i, item in enumerate(group['items']):
            a = lookup[item['url']]
            desc = item.get('description', a['excerpt'])
            folded_attr = ' data-folded-item' if fold_limit and i >= fold_limit else ''
            search_blob = f"{item['label']} {item['title']} {desc}".lower()
            nodes.append(
                f'''<li class="map-step" data-reading-item="{item['url']}" data-search-text="{esc(search_blob)}"{folded_attr}><a href="{item['url']}"><span class="map-number">{i+1:02d}</span><div class="map-step-body"><h3>{esc(item['label'])}</h3><p>{esc(desc)}</p><span class="map-meta"><span>约 {a['minutes']} 分钟</span><span class="map-status-pill" data-reading-status>未读</span></span></div></a></li>'''
            )
        desc_text = esc(group['description']) if group.get('description') else '按推荐顺序系统阅读本专题。'
        flagship_cls = ' is-flagship' if group['id'] == 'ai-infra-foundation' else ''
        folded_cls = ' is-folded' if fold_limit else ''
        fold_attr = f' data-fold-limit="{fold_limit}"' if fold_limit else ''
        expand_btn = (
            f'''<div class="map-expand-wrap"><button type="button" class="map-expand-btn" data-expand-series aria-expanded="false">展开其余 {len(group['items']) - fold_limit} 篇（共 {len(group['items'])} 篇）</button></div>'''
            if fold_limit else ''
        )
        group_search = f"{group['title']} {group.get('description', '')} {stage_label}".lower()
        blocks.append(
            f'''<section class="reading-map{flagship_cls}{folded_cls}" id="{group['id']}" data-reading-group data-series-id="{group['id']}" data-stage="{stage_id}" data-group-search="{esc(group_search)}"{fold_attr}>
<div class="map-heading">
  <div class="map-heading-main">
    <div class="map-kicker-row"><span class="map-stage-tag">{esc(stage_label)}</span><span class="map-stats">{len(group['items'])} 篇 · 约 {total} 分钟</span></div>
    <h2>{esc(group['title'])}</h2>
    <p>{desc_text}</p>
  </div>
  <div class="map-heading-actions">
    <a class="map-cta" data-continue-reading href="{group['items'][0]['url']}">开始阅读 →</a>
  </div>
</div>
<div class="map-progress-row">
  <div class="map-progress" role="progressbar" aria-label="系列阅读进度" aria-valuemin="0" aria-valuemax="{len(group['items'])}" aria-valuenow="0"><div class="map-progress-fill"></div></div>
  <span class="map-progress-text" data-reading-summary aria-live="polite">已读 0 / {len(group['items'])} 篇</span>
</div>
<ol class="map-steps">{''.join(nodes)}</ol>
{expand_btn}
</section>'''
        )
    return ''.join(blocks)


def build(skip_enhance=False):
    t_start = time.perf_counter()
    if not skip_enhance and not (ROOT / 'node_modules/mermaid').exists():
        raise RuntimeError('Install site dependencies first: pnpm install --frozen-lockfile --ignore-scripts')
    PAGES.clear()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'assets').mkdir(parents=True)
    for path in (ROOT / 'site/assets').iterdir():
        if path.suffix != '.md':
            shutil.copy2(path, OUT / 'assets' / path.name)
    make_site_cover(OUT / 'assets')
    version = asset_version()
    shutil.copy2(ROOT / 'site/assets/style.css', OUT / f'assets/style.{version}.css')
    shutil.copy2(ROOT / 'site/assets/search.mjs', OUT / f'assets/search.{version}.mjs')
    app = (ROOT / 'site/assets/app.js').read_text(encoding='utf-8')
    app = app.replace("'./search.mjs'", f"'./search.{version}.mjs'")
    (OUT / f'assets/app.{version}.js').write_text(app, encoding='utf-8')
    for path in (ROOT / 'assets').rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.svg', '.png', '.jpg', '.jpeg', '.webp', '.gif'):
            target = OUT / 'media' / path.relative_to(ROOT / 'assets')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    # The high-quality homepage hero is stored as small text payload chunks so
    # repository tooling can transport it reliably. Rebuild one normal WebP for
    # the published site; browsers still request a single image.
    hero_payload_dir = ROOT / 'site/asset-payloads/whale-hero-v2'
    hero_payload = ''.join(
        part.read_text(encoding='ascii').strip()
        for part in sorted(hero_payload_dir.glob('part-*.b64'))
    )
    hero_bytes = base64.b64decode(hero_payload, validate=True)
    hero_sha256 = hashlib.sha256(hero_bytes).hexdigest()
    if len(hero_bytes) != 40634 or hero_sha256 != '0b04d52e34bd8192dfa28db1937a442432a9cd1f6b81a62a19ea2ce9cc99ffe0':
        raise RuntimeError('whale-hero-v2 payload is incomplete or corrupted')
    (OUT / 'assets' / 'whale-hero-v2.webp').write_bytes(hero_bytes)
    editorial = json.loads((ROOT / "site/articles.json").read_text(encoding="utf-8"))
    articles = []
    paths = [p for p in sorted((ROOT / 'docs').rglob('*.md')) if p.name != 'README.md']
    routes = {p.resolve(): BASE + 'articles/' + p.parent.name + '/' + p.stem + '/' for p in paths}
    skill_paths = [p for p in sorted((ROOT / 'skills').glob('*/README.md')) if (p.parent / 'SKILL.md').is_file()]
    routes.update({p.resolve(): BASE + 'skills/' + p.parent.name + '/' for p in skill_paths})
    routes[(ROOT / 'skills/README.md').resolve()] = BASE + 'skills/'
    skills = build_skills(skill_paths, routes)
    series_list = published_series(paths, routes)
    series_by_path = {item['path']: series for series in series_list for item in series['items']}
    order = {item['path']: i for series in series_list for i, item in enumerate(series['items'])}
    paths.sort(key=lambda p: (p.parent.name, order.get(p.relative_to(ROOT).as_posix(), 10000), p.name))
    for path in paths:
        source = path.read_text(encoding='utf-8')
        heading = re.search(r'^# (.+)$', source, re.M)
        if not heading:
            continue
        title = heading.group(1)
        article_path = path.relative_to(ROOT).as_posix()
        entry = editorial.get(article_path)
        if entry is None:
            raise ValueError(f'Missing editorial metadata for {path}')
        topic_id = entry.get('topic', path.parent.name)
        if topic_id not in TOPICS:
            raise ValueError(f'Unknown topic {topic_id!r} for {path}')
        # Keep article URLs stable and tied to repository paths even when the
        # editorial topic differs from the physical docs directory.
        slug = path.parent.name + '/' + path.stem
        url = routes[path.resolve()]
        minutes = reading_minutes(source)
        md, rendered = render_document(path, routes)
        parser = SearchSections()
        parser.feed(rendered)
        sections = parser.result()
        excerpt = entry.get('summary') or sections[0]['text'][:110]
        a = {'title': title, 'url': url, 'minutes': minutes, 'excerpt': excerpt, 'sections': sections}
        home_summary = entry.get('home_summary')
        if home_summary is not None:
            if not isinstance(home_summary, str) or not home_summary.strip() or '\n' in home_summary:
                raise ValueError(f'Invalid home_summary for {path}')
            a['home_summary'] = home_summary.strip()
        title_keep = entry.get('title_keep', [])
        if not isinstance(title_keep, list) or any(
            not isinstance(phrase, str) or not phrase.strip() or phrase not in title for phrase in title_keep
        ):
            raise ValueError(f'Invalid title_keep for {path}')
        if title_keep:
            a['title_keep'] = title_keep
        a['path'] = article_path
        a['category'] = entry.get('category', {'ascend': '部署实践', 'fundamentals': '基础原理'}.get(topic_id, '推理工程'))
        role = entry.get('role')
        if role not in CONTENT_ROLES:
            raise ValueError(f'Missing or invalid content role for {path}: {role!r}')
        a['role'] = role
        a['role_label'] = CONTENT_ROLES[role]['label']
        tags = entry.get('tags', [TOPICS[topic_id]])
        if not isinstance(tags, list) or not tags or any(not isinstance(t, str) or not t.strip() for t in tags) or len(set(tags)) != len(tags):
            raise ValueError(f'Invalid tags for {path}')
        a['tags'] = tags.copy()
        # Keep model-specific chips on the article while indexing them under the platform.
        if 'Ascend' not in tags and any(tag.startswith('Ascend ') for tag in tags):
            a['tags'].append('Ascend')
        type_topic = ARTICLE_TYPE_TOPICS.get(a['category'])
        if topic_id == 'performance' and type_topic:
            topic_id = type_topic
        topic = TOPICS[topic_id]
        related_topics = [TAG_TOPICS[tag] for tag in a['tags'] if tag in TAG_TOPICS]
        if type_topic:
            related_topics.append(type_topic)
        a['topic_ids'] = list(dict.fromkeys([topic_id, *related_topics]))
        a.update(topic_id=topic_id, topic=topic)
        articles.append(a)
        current_path = article_path
        dates = history(ROOT, path)
        a.update(dates)
        publication = evidence_panel(source, dates, REPO, current_path)
        current_series = series_by_path.get(current_path)
        series_nav = series_navigation(current_series, current_path)
        pager = series_pager(current_series, current_path)
        if current_series:
            series_nav = f'<details class="article-series" name="article-options"><summary aria-label="系列篇目">系列</summary><div class="article-option-panel series-option-panel">{series_nav}</div></details>'
        pager = f'<div class="reading-actions"><button class="reading-complete" data-article-url="{url}" aria-pressed="false">标记为已读</button><a class="text-link" href="{BASE}series/">返回阅读地图 →</a></div>' + pager
        published = dates.get('published')
        stamp = f'<time datetime="{esc(published)}">{published[:10]}</time>' if published else ''
        body = f"""<div class="reading-progress" aria-hidden="true"></div>
<main id="main" class="article-layout wrap">
<div class="article-column">
<nav class="breadcrumbs" aria-label="当前位置"><a href="{BASE}articles/">文章</a><span aria-hidden="true">/</span><a href="{BASE}topics/{topic_id}/">{esc(topic)}</a></nav>
<header class="article-header">
<h1>{title_html(title, keep=title_keep, article_heading=True)}</h1>
<div class="article-header-meta">
<div class="article-meta"><span class="article-author"><img src="{BASE}assets/whale-note-avatar.webp" width="36" height="36" alt="" decoding="async">AkiYang</span>{stamp}<span>约 {minutes} 分钟阅读</span></div>
<div class="article-options">
<button type="button" class="resume-position" hidden>继续阅读</button>
{reading_toolbar(url, title)}
<details class="source-details" name="article-options"><summary>版本与标签</summary>
<div class="article-option-panel">
{source_status(source)}{publication}
<div class="article-meta"><a href="{REPO}/blob/main/{article_path}" target="_blank" rel="noopener noreferrer">GitHub 原文 ↗</a><button class="copy-link">复制链接</button></div>
<nav class="article-tags header-tags" aria-label="文章标签"><a class="content-tag" href="{BASE}levels/{a['role']}/">{esc(a['role_label'])}</a>{tag_links(tags)}</nav>
</div>
</details>
{series_nav}
</div>
</div>
</header>
<details class="mobile-toc"><summary>本页目录 <span aria-hidden="true">⌄</span></summary>{md.toc}</details>
<article class="prose">{rendered}</article>
{pager}<!--related-articles-->
<div class="article-end"><a href="{BASE}articles/" class="text-link">返回文章目录</a><a href="{REPO}/issues/new?title={quote(f'文章反馈：{title}')}" target="_blank" rel="noopener noreferrer" class="article-feedback-link">发现问题或补充讨论 ↗</a></div>
</div>
<aside class="toc-panel" aria-label="章节导航"><span class="toc-label">本页目录</span>{md.toc}<a class="back-top" href="#top">↑ 回到顶部</a></aside>
</main>"""
        output = OUT / 'articles' / slug / 'index.html'
        output.parent.mkdir(parents=True, exist_ok=True)
        body += mobile_directory(md.toc)
        cover = make_card(OUT, slug, title, topic, excerpt)
        output.write_text(shell(title, body, 'article-page', 'articles/' + slug + '/', excerpt, dates, browser_title=entry.get('seo_title'), meta_description=entry.get('seo_summary', excerpt), social_image=cover), encoding='utf-8')
    for a in articles:
        output = OUT / a['url'].removeprefix(BASE) / 'index.html'
        output.write_text(output.read_text(encoding='utf-8').replace('<!--related-articles-->', related_articles(a, articles)), encoding='utf-8')
    # Preserve legacy article and tag URLs after reorganizing the archives.
    # GitHub Pages cannot emit HTTP 301 responses, so old routes are static
    # noindex redirect pages with a canonical link to the new location.
    redirects_path = ROOT / 'site/redirects.json'
    redirects = json.loads(redirects_path.read_text(encoding='utf-8')) if redirects_path.exists() else {}
    for old_route, new_route in redirects.items():
        old_route = old_route.strip('/') + '/'
        new_route = new_route.strip('/') + '/'
        target = BASE + new_route
        canonical = ORIGIN + target
        dest = OUT / old_route / 'index.html'
        dest.parent.mkdir(parents=True, exist_ok=True)
        message = '此标签已合并。' if old_route.startswith('tags/') else '文章已迁移到新的专题目录。'
        redirect_html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,follow"><meta name="description" content="{message}"><link rel="canonical" href="{canonical}"><noscript><meta http-equiv="refresh" content="0; url={target}"></noscript><title>地址已更新 · AkiYang</title><script>location.replace({json.dumps(target)} + location.search + location.hash);</script></head><body><main><p>{message}</p><p><a href="{target}">前往新地址</a></p></main></body></html>'''
        dest.write_text(redirect_html, encoding='utf-8')

    discovery = json.loads((ROOT / 'site/discovery.json').read_text(encoding='utf-8'))
    by_path = {a['path']: a for a in articles}
    for path in discovery['featured'] + discovery.get('starter_picks', []) + [p for guide in discovery['guides'] for p in guide['items']]:
        if path not in by_path:
            raise ValueError('Discovery links to an unpublished article: ' + path)
    guide_sections = []
    for guide in discovery['guides']:
        members = [by_path[p] for p in guide['items']]
        links = ''.join(f'<li><a href="{a["url"]}"><span class="guide-number">{i:02d}</span><div><h3>{title_html(a["title"])}</h3><p>{esc(a["excerpt"])}</p><span class="guide-meta">{esc(a["role_label"])} · 约 {a["minutes"]} 分钟</span></div><span aria-hidden="true">↗</span></a></li>' for i, a in enumerate(members, 1))
        guide_sections.append(f'<section class="problem-guide" id="{guide["id"]}"><div class="guide-intro"><h2>{esc(guide["title"])}</h2><p>{esc(guide["description"])}</p><span>{len(members)} 篇 · 由浅入深</span></div><ol>{links}</ol></section>')
    guides_body = f'<main id="main" class="archive wrap"><div class="archive-heading"><div><h1>按问题选读</h1><p>按你正在解决的问题，找到对应的概念、源码与实测文章。</p></div><a class="text-link" href="{BASE}series/">全部系列 →</a></div><nav class="guide-jumps" aria-label="选择当前问题">' + ''.join(f'<a href="#{g["id"]}">{esc(g.get("short_title", g["title"]))}</a>' for g in discovery['guides']) + '</nav>' + ''.join(guide_sections) + f'<p class="map-note">需要查一个术语？<a href="{BASE}levels/reference/">打开速查文章 →</a></p></main>'
    (OUT / 'guides').mkdir()
    (OUT / 'guides/index.html').write_text(shell('按问题阅读', guides_body, 'guides-page', 'guides/'), encoding='utf-8')
    published_articles = sorted(
        articles,
        key=lambda a: (
            datetime.fromisoformat(a['published']).timestamp() if a.get('published') else float('-inf'),
            a['url'],
        ),
        reverse=True,
    )
    latest_rows = ''.join(article_row(a, recent=True, home=True) for a in published_articles[:5])
    featured_rows = ''.join(article_row(by_path[p], home=True) for p in discovery['featured'])
    topic_counts = Counter(topic for a in articles for topic in a['topic_ids'])
    role_counts = Counter(a['role'] for a in articles)
    tag_counts = Counter(tag for a in articles for tag in a['tags'])
    topic_links = ''.join(
        f'<a href="{BASE}topics/{t}/">{icon(TOPIC_ICONS[t])}'
        f'<span>{esc(TOPICS[t])}</span><small>{topic_counts[t]} 篇</small></a>'
        for t in TOPICS if t in topic_counts
    )
    home_tag_links = ''.join(
        f'<a href="{BASE}tags/{tag_slug(tag)}/">{esc(tag)}<span>{tag_counts[tag]} 篇</span></a>'
        for tag in HOME_TAGS if tag in tag_counts
    )
    skills_section = f"""<section class="home-skills wrap" aria-labelledby="home-skills-title">
<div class="section-heading"><h2 id="home-skills-title">工程方法</h2><a class="text-link" href="{BASE}skills/">全部 Skills</a></div>
<div class="skills-grid">{''.join(skill_card(skill) for skill in skills[:2])}</div>
</section>""" if skills else ''
    body = f"""<main id="main">
<section class="hero" aria-labelledby="hero-title">
<div class="hero-inner wrap">
<div class="hero-copy">
<h1 id="hero-title">{SITE_NAME}</h1>
<p class="hero-tagline">沿着一次请求读源码，用实测解释性能差异。</p>
<div class="hero-actions">
<a class="hero-link" href="{BASE}series/#ai-infra-foundation">{icon(TOPIC_ICONS['fundamentals'])} 从推理基础读起</a>
<a class="hero-link hero-link-secondary" href="{BASE}articles/">浏览全部文章 <span aria-hidden="true">→</span></a>
</div>
</div>
<div class="hero-illustration">
<svg class="ripples" viewBox="0 0 600 240" aria-hidden="true" fill="none" stroke="currentColor" stroke-linecap="round">
<path d="M1 183Q88 147 212 191T477 184Q538 164 599 172M38 190Q113 163 218 201T477 196Q534 175 577 182"/>
<path d="M86 192Q123 182 173 197M472 208Q508 194 552 192"/>
<g fill="currentColor" stroke="none"><path d="M137 76q10-2 17 6 4-10 16-12-12 5-15 17-6-8-18-11M198 50q7-1 10 3 5-6 12-6-7 2-12 10-3-5-10-7"/></g>
</svg>
<img class="hero-art" src="{BASE}assets/whale-note-home.webp" alt="" width="352" height="440" fetchpriority="high" decoding="async">
</div>
</div>
</section>
<div class="home-columns wrap">
<div>
<section class="latest-section" aria-labelledby="latest-title">
<div class="section-heading"><h2 id="latest-title">最新文章</h2><a class="text-link" href="{BASE}articles/">全部 {len(articles)} 篇 <span aria-hidden="true">→</span></a></div>
<div class="latest-list">{latest_rows}</div>
</section>
<section class="featured-section" aria-labelledby="featured-title">
<div class="section-heading"><h2 id="featured-title">精选文章</h2></div>
{featured_rows}
</section>
</div>
<aside class="home-sidebar" aria-label="阅读入口">
<a class="last-reading" data-last-reading hidden><span>继续上次阅读</span><strong></strong></a>
<section aria-labelledby="topic-index-title">
<div class="section-heading"><h2 id="topic-index-title">按主题浏览</h2><a class="text-link" href="{BASE}guides/">按问题选读 <span aria-hidden="true">→</span></a></div>
<nav class="topic-entries" aria-labelledby="topic-index-title">{topic_links}</nav>
<p class="topic-note">一篇文章可以归入多个主题。</p>
</section>
<section class="home-topics" aria-labelledby="topics-title">
<h2 id="topics-title">按标签找文章</h2>
<nav class="topic-tiles" aria-labelledby="topics-title">{home_tag_links}</nav>
</section>
</aside>
</div>
{skills_section}
</main>"""
    map_series = sorted(series_list, key=lambda group: group['id'] != 'ai-infra-foundation')
    article_lookup = {a['url']: a for a in articles}
    mapped_count = sum(len(group['items']) for group in map_series)
    total_minutes = sum(article_lookup[item['url']]['minutes'] for group in map_series for item in group['items'])
    total_hours = max(1, round(total_minutes / 60))
    first_series_url = map_series[0]['items'][0]['url'] if map_series and map_series[0]['items'] else BASE + 'articles/'
    stage_counts = {}
    for group in map_series:
        st_id, _, _ = series_stage_for(group['id'])
        stage_counts[st_id] = stage_counts.get(st_id, 0) + 1
    stage_pills = [f'<button type="button" class="series-stage-pill" data-stage-filter="all" aria-pressed="true">全部专题 <span>{len(map_series)}</span></button>']
    for st_id, _, st_short, _ in SERIES_STAGES:
        if stage_counts.get(st_id):
            stage_pills.append(f'<button type="button" class="series-stage-pill" data-stage-filter="{st_id}" aria-pressed="false">{esc(st_short)} <span>{stage_counts[st_id]}</span></button>')
    route_cards = []
    for group in map_series:
        st_id, _, st_short = series_stage_for(group['id'])
        g_minutes = sum(article_lookup[item['url']]['minutes'] for item in group['items'])
        flagship_cls = ' is-flagship' if group['id'] == 'ai-infra-foundation' else ''
        route_cards.append(
            f'''<a class="series-route-card{flagship_cls}" href="#{group['id']}" data-route-card="{group['id']}" data-stage="{st_id}">
  <div class="route-card-top"><span class="route-stage-badge">{esc(st_short)}</span><span class="route-count">{len(group['items'])} 篇 · {g_minutes} 分钟</span></div>
  <strong class="route-card-title">{esc(group['title'])}</strong>
  <span class="route-card-desc">{esc(group.get('description', ''))}</span>
  <div class="route-card-foot">
    <span class="route-progress-track" aria-hidden="true"><span class="route-progress-fill" data-route-progress="{group['id']}"></span></span>
    <span class="route-progress-label" data-route-summary="{group['id']}">0 / {len(group['items'])}</span>
  </div>
</a>'''
        )
    series_intro = f'{len(map_series)} 个专题，{mapped_count} 篇文章，读完约需 {total_hours} 小时。'
    series_page = f"""<main id="main" class="archive wrap series-atlas-page">
<section class="series-intro" aria-label="阅读地图概览">
  <div class="series-intro-main">
    <img src="{BASE}assets/whale-note-guide.webp" alt="" width="280" height="280" decoding="async">
    <div>
      <h1>阅读地图</h1>
      <p>{esc(series_intro)}</p>
    </div>
  </div>
  <div class="series-global-progress">
    <div class="series-global-head">
      <span class="series-global-label">阅读进度</span>
      <strong data-global-reading-count>已读 0 / {mapped_count} 篇</strong>
    </div>
    <div class="map-progress map-progress-global" role="progressbar" aria-label="全站阅读进度" aria-valuemin="0" aria-valuemax="{mapped_count}" aria-valuenow="0"><div class="map-progress-fill" data-global-progress-fill></div></div>
    <div class="series-global-foot">
      <span data-global-reading-pct>0% · 进度保存在本机</span>
      <a class="series-global-cta" data-global-continue href="{first_series_url}">开始第一篇 →</a>
    </div>
  </div>
</section>
<div class="series-toolbar" role="region" aria-label="筛选阅读地图">
  <div class="series-stage-tabs" role="group" aria-label="按学习阶段筛选">{''.join(stage_pills)}</div>
  <div class="series-toolbar-controls">
    <input type="search" class="series-filter-input" data-series-filter placeholder="筛选专题或文章..." aria-label="筛选专题或文章">
    <button type="button" class="series-toggle-btn" data-unread-only aria-pressed="false">仅看未读</button>
    <button type="button" class="series-toggle-btn" data-expand-all aria-pressed="false">展开全部</button>
  </div>
</div>
<nav class="series-overview-grid" aria-label="全部系列速览">{''.join(route_cards)}</nav>
<p class="series-empty" data-series-empty hidden>没有匹配的专题或篇目，试试清空关键词或切换筛选条件。</p>
{reading_map(map_series, articles)}
</main>"""
    (OUT / 'series').mkdir(exist_ok=True)
    (OUT / 'series/index.html').write_text(shell('阅读地图', series_page, 'series-index-page', 'series/', series_intro), encoding='utf-8')
    (OUT / 'index.html').write_text(shell(SITE_NAME, body), encoding='utf-8')
    all_tags = sorted(tag_counts, key=str.casefold)
    archive_routes = (
        [(None, None, None)]
        + [(t, None, None) for t in TOPICS]
        + [(None, tag, None) for tag in all_tags]
        + [(None, None, role) for role in CONTENT_ROLES]
    )
    for topic_id, active_tag, active_role in archive_routes:
        selected = [
            a for a in published_articles
            if (topic_id is None or topic_id in a['topic_ids'])
            and (active_tag is None or active_tag in a['tags'])
            and (active_role is None or a['role'] == active_role)
        ]
        label = TOPICS[topic_id] if topic_id else '文章目录'
        route = f'topics/{topic_id}/' if topic_id else 'articles/'
        description = TOPIC_DESCRIPTIONS[topic_id] if topic_id else '按框架、平台和主题找文章。同一篇可出现在多个分类。'
        if active_tag:
            label = active_tag
            route = f'tags/{tag_slug(active_tag)}/'
            description = f'带有「{label}」标签的文章。'
        if active_role:
            label = CONTENT_ROLES[active_role]['label']
            route = f'levels/{active_role}/'
            description = CONTENT_ROLES[active_role]['description']
        all_articles_filter = f'<a href="{BASE}articles/"' + (' aria-current="page"' if route == 'articles/' else '') + f'>全部文章<span>{len(articles)}</span></a>'
        topic_groups = []
        for group, members in TOPIC_GROUPS.items():
            links = ''.join(
                f'<a href="{BASE}topics/{t}/"' + (' aria-current="page"' if t == topic_id else '')
                + f'>{esc(TOPICS[t])}<span>{topic_counts[t]}</span></a>'
                for t in members if topic_counts[t] or t == topic_id
            )
            if links:
                topic_groups.append(f'<span class="filter-label">{group}</span><nav class="topic-filters" aria-label="{group}">{links}</nav>')
        role_filters = ''.join(
            f'<a href="{BASE}levels/{role}/"' + (' aria-current="page"' if role == active_role else '')
            + f'>{esc(spec["label"])}<span>{role_counts[role]}</span></a>'
            for role, spec in CONTENT_ROLES.items()
        )
        tag_filters = ''.join(f'<a href="{BASE}tags/{tag_slug(t)}/"' + (' aria-current="page"' if active_tag == t else '') + f'>{esc(t)}<span>{tag_counts[t]}</span></a>' for t in all_tags)
        catalog_art = ''
        if route == 'articles/':
            catalog_art = f'<img class="catalog-intro-art" src="{BASE}assets/whale-note-archive.webp" width="288" height="263" alt="" decoding="async">'
        archive_cards = ''.join(article_row(a, recent=True) for a in selected)
        page = f'''<main id="main" class="archive wrap">
<div class="archive-heading{' catalog-intro' if catalog_art else ''}">
<div><h1>{esc(label)}</h1><p>{esc(description)}</p></div>
{catalog_art}<a class="text-link" href="{BASE}series/">按顺序阅读 →</a>
</div>
<div class="archive-layout">
<aside class="archive-sidebar" aria-label="文章分类">
<details class="catalog-filters" open>
<summary>浏览分类<span aria-hidden="true">⌄</span></summary>
<div class="catalog-filter-body">
<nav class="topic-filters" aria-label="全部文章">{all_articles_filter}</nav>
{''.join(topic_groups)}
<span class="filter-label">阅读层级</span>
<nav class="tag-filters role-filters" aria-label="阅读层级">{role_filters}</nav>
<details class="tag-disclosure"{' open' if active_tag else ''}>
<summary>更多标签 <span>{len(all_tags)}</span></summary>
<nav class="tag-filters" aria-label="筛选内容标签">{tag_filters}</nav>
</details>
</div>
</details>
</aside>
<section class="archive-results" aria-label="文章列表"><h2 class="sr-only">文章列表</h2><div class="catalog-tools" hidden><label class="catalog-query"><span class="sr-only">筛选当前目录</span><input id="catalog-query" type="search" placeholder="筛选标题、摘要、标签…" autocomplete="off"></label><label class="catalog-sort-label"><span class="sr-only">文章排序</span><select id="catalog-sort"><option value="published">最新发布</option><option value="updated">最近更新</option><option value="shortest">阅读时间短 → 长</option></select></label><button type="button" class="unread-filter" aria-pressed="false">仅看未读</button><button type="button" class="saved-filter" aria-pressed="false">稍后读</button><button type="button" class="catalog-reset" aria-label="重置筛选">重置</button></div><div class="catalog-status"><span data-catalog-count aria-live="polite">{len(selected)} 篇文章</span><button class="archive-search" hidden>搜索全文 ↗</button></div><div class="archive-list">{archive_cards}</div><div class="catalog-more-wrap" hidden><button type="button" class="catalog-more-btn">加载更多文章</button></div><div class="catalog-empty" hidden><span class="mascot mascot-lost" aria-hidden="true"></span><h2>没有找到符合条件的文章</h2><p>换个关键词，或清除筛选条件。阅读与收藏记录仅保存在当前浏览器。</p><button class="catalog-clear">清除筛选</button><a href="{BASE}articles/">查看全部文章</a></div></section></div></main>'''
        dest = OUT / route / 'index.html'
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(shell(label, page, 'archive-page', route, description, indexable=not bool(active_tag)), encoding='utf-8')
    (OUT / 'search.json').write_text(json.dumps(articles + skills, ensure_ascii=False), encoding='utf-8')
    (OUT / '.nojekyll').touch()
    credits = f"""<main id="main" class="credits wrap">
<a class="back-link" href="{BASE}">← 首页</a>
<h1>插画来源</h1>
<p>本站为 AkiYang 的独立个人技术站，非 DeepSeek 官方网站。</p>
<h2>角色设计</h2>
<p>根据站点所有者提供的信息，鲸鱼娘角色设计署名 <a href="https://space.bilibili.com/4168597/dynamic">ZipZipPipe</a>。</p>
<h2>站点插画</h2>
<p>首页抱书、阅读地图翻页和署名头像以站点所有者提供的两张角色图为参考，通过 AI 生成。Q 版状态插画也由 AI 生成。</p>
<h2>历史素材</h2>
<p>Q 版动画由用户提供的视频《【哲风壁纸】deepseek-Q版》转码。原作者信息待核实。历史素材与处理记录见 <a href="{REPO}/blob/main/site/assets/SOURCES.md">SOURCES.md</a>。</p>
<figure class="whale-companion">
<video class="whale-loop" data-src="{BASE}assets/whale-chibi-loop.mp4" poster="{BASE}assets/whale-chibi-poster.jpg" width="640" height="360" preload="none" muted loop playsinline aria-label="Q 版鲸鱼娘静音动画"></video>
<figcaption><button class="whale-motion-toggle" type="button" aria-label="播放鲸鱼娘动画" aria-pressed="false" hidden>播放动画</button></figcaption>
</figure>
</main>"""
    (OUT / 'credits').mkdir()
    (OUT / 'credits/index.html').write_text(shell('插画来源', credits, 'credits-page', 'credits/'), encoding='utf-8')
    error = f'<main id="main" class="error-page wrap"><span class="mascot mascot-lost" aria-hidden="true"></span><span class="eyebrow">404 / PAGE NOT FOUND</span><h1>这一页，游到别处去了。</h1><p>链接可能已经变更，可以从文章目录继续阅读。</p><a class="button-primary" href="{BASE}articles/">浏览文章 →</a></main>'
    (OUT / '404.html').write_text(shell('页面未找到', error, route='404.html'), encoding='utf-8')
    feeds(OUT, published_articles, ORIGIN, BASE)
    prune_card_cache()
    t_py = time.perf_counter() - t_start
    if not skip_enhance:
        t_node_start = time.perf_counter()
        subprocess.run(['node', str(ROOT / 'scripts/enhance_site.mjs')], cwd=ROOT, check=True)
        t_node = time.perf_counter() - t_node_start
        print(f'Built {len(articles)} article(s), {len(topic_counts)} topic(s), {len(skills)} skill(s) into {OUT} (python {t_py:.2f}s, enhance {t_node:.2f}s)')
    else:
        print(f'Built {len(articles)} article(s), {len(topic_counts)} topic(s), {len(skills)} skill(s) into {OUT} (python {t_py:.2f}s, enhance skipped)')

if __name__ == '__main__':
    build(skip_enhance='--skip-enhance' in sys.argv[1:])
