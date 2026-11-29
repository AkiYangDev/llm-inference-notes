"""Preserve TeX before Markdown interprets escapes and underscores."""
import html
import re
from xml.etree import ElementTree
from markdown.extensions import Extension
from markdown.inlinepatterns import InlineProcessor
from markdown.preprocessors import Preprocessor
from markdown.util import AtomicString


class DisplayMath(Preprocessor):
    def run(self, lines):
        # Fenced code has already been stashed by Markdown (priority 25).
        source = '\n'.join(lines)
        def preserve(match):
            tex = html.escape(match.group(1).strip())
            return '\n' + self.md.htmlStash.store(f'<div class="math-block">{tex}</div>') + '\n'
        for pattern in (r'^\$\$[ \t]*\n(.*?)\n\$\$[ \t]*$', r'^\\\[[ \t]*\n(.*?)\n\\\][ \t]*$'):
            source = re.sub(pattern, preserve, source, flags=re.M | re.S)
        return source.split('\n')


class InlineMath(InlineProcessor):
    def handleMatch(self, match, data):
        node = ElementTree.Element('span', {'class': 'math-inline'})
        node.text = AtomicString(match.group(1))
        return node, match.start(0), match.end(0)


class MathBlocksExtension(Extension):
    def extendMarkdown(self, md):
        md.preprocessors.register(DisplayMath(md), 'display_math', 24)
        # Backticks take precedence. TeX then runs before backslash escapes.
        md.inlinePatterns.register(InlineMath(r'\\\((.+?)\\\)', md), 'inline_math', 185)
