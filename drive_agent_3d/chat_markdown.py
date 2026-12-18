"""Normalize common LaTeX delimiters for the workbench's Markdown renderer."""
import re

from .model_labels import model_label

# Match code spans first so literal LaTeX examples keep their original source.
_MARKDOWN_TOKENS = (
    r"(?P<fence>^[ ]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n"
    r".*?(?:^[ ]{0,3}(?P=marker)[`~]*[ \t]*(?=\n|$)|\Z))"
    r"|(?P<code>(?<!`)(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`))"
    r"|(?<!\\)\\\[(?P<display>.*?)\\\]"
    r"|(?<!\\)\\\((?P<inline>[^\n]*?)\\\)"
    # Some replies leave only the square brackets around a standalone equation.
    # Require a recognizable TeX command so ordinary brackets stay as Markdown.
    r"|^[ ]{0,3}\[(?P<bare>[^\n]*\\(?:frac|boxed|sqrt|sum|Delta)\b[^\n]*)\][ \t]*(?=\n|$)"
)
_FLAGS = re.MULTILINE | re.DOTALL
_COMPLETE = re.compile(_MARKDOWN_TOKENS, _FLAGS)
_STREAMING = re.compile(
    _MARKDOWN_TOKENS + r"|(?P<pending>(?<!\\)\\[\[(].*\Z)", _FLAGS
)


def assistant_markdown(text, *, streaming=False):
    """Preserve the original message. Format only the copy rendered in chat."""
    tokens = _STREAMING if streaming else _COMPLETE

    def convert(match):
        if match["display"] is not None or match["bare"] is not None:
            formula = (match["display"] or match["bare"] or "").strip()
            return f"\n\n$$\n{formula}\n$$\n\n" if formula else match[0]
        if match["inline"] is not None and match["inline"].strip():
            return f"${match['inline'].strip()}$"
        if streaming and match["pending"] is not None:
            return ""
        return match[0]

    return tokens.sub(convert, model_label(text))
