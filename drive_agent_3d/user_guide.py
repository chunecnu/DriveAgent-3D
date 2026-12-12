"""Browse the project manual without loading a dataset, model or Agent session."""

from dataclasses import dataclass
from html import escape
from itertools import groupby
from pathlib import Path
import re

import streamlit as st


def label(zh, en):
    return en if st.context.cookies.get("drive_lang") == "en" else zh


GUIDE_FILE = Path(__file__).resolve().parents[1] / "docs/user_guide.md"


@dataclass(frozen=True)
class Topic:
    slug: str
    group: str
    title: str
    question: str
    body: str
    workspace: str


def read_topics(document):
    """Each level-three heading declares a stable topic ID and optional workspace URL."""
    topics = []
    for section in re.split(r"^## ", document, flags=re.MULTILINE)[1:]:
        group, *articles = re.split(r"^### ", section, flags=re.MULTILINE)
        for article in articles:
            heading, content = article.split("\n", 1)
            title, meta = heading.removesuffix(" -->").rsplit(" <!-- ", 1)
            slug, _, workspace = meta.partition(" ")
            question, body = content.strip().split("\n\n", 1)
            topics.append(Topic(slug, group.strip(), title, question, body.strip(), workspace))
    return topics


def search_text(text):
    return (text.casefold().replace("semkitti", "semantickitti").replace("bad case", "badcase")
            .replace("占据", "占用"))


def find_topics(topics, query, group):
    terms = search_text(query).split()
    ranked = []
    for topic in topics:
        if group != "全部" and topic.group != group:
            continue
        heading = search_text(f"{topic.group} {topic.title} {topic.question}")
        full = heading + "\n" + search_text(topic.body)
        if all(term in full for term in terms):
            ranked.append((sum(term in heading for term in terms), topic))
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [topic for _, topic in ranked]


def guide_link(slug, label, *, active=False):
    current = ' aria-current="page"' if active else ""
    return f'<a href="?guide={escape(slug, quote=True)}"{current}>{escape(label)}</a>'


def contents(topics, selected, document):
    links = [guide_link("index", label("目录与搜索", "Contents and search"), active=selected == "index")]
    for group, members in groupby(topics, key=lambda item: item.group):
        links.append(f'<h2>{escape(group)}</h2>')
        links.extend(guide_link(t.slug, t.title, active=t.slug == selected) for t in members)
    st.sidebar.html('<div class="guide-brand">DriveAgent-3D</div>')
    st.sidebar.html('<nav class="guide-nav" aria-label="操作手册目录">' + "".join(links) + "</nav>")
    st.sidebar.download_button(label("下载完整手册", "Download the complete guide"), document, file_name=label("DriveAgent-3D-操作手册.md", "DriveAgent-3D-Guide.md"),
                               mime="text/markdown;charset=utf-8", icon=":material/download:",
                               on_click="ignore", width="stretch")


def topic_rows(topics, *, show_group=False):
    rows = []
    for topic in topics:
        subject = f"{topic.group} · {topic.title}" if show_group else topic.title
        rows.append(f'<a class="guide-row" href="?guide={escape(topic.slug)}">'
                    f'<span>{escape(topic.question)}</span><small>{escape(subject)}</small>'
                    '<span aria-hidden="true">→</span></a>')
    st.html('<div class="guide-rows">' + "".join(rows) + "</div>")


def show_index(topics):
    st.title(label("操作手册", "User guide"), anchor=False)
    st.markdown(label("按你想解决的问题查找入口、操作步骤和可直接使用的 Agent 指令。", "Find a workflow, open its workspace and try an example prompt."))
    query = st.text_input(label("搜索手册", "Search the guide"), key="q", type="search", max_chars=120, live="350ms",
                          placeholder=label("搜索功能或问题，如「新增漏分」「新权重」", "Search for a feature, model or type of error"),
                          icon=":material/search:", label_visibility="collapsed", bind="query-params")
    groups = list(dict.fromkeys(topic.group for topic in topics))
    group = st.pills(label("按数据源或用途筛选", "Filter by dataset or workflow"), ["全部", *groups], default="全部", required=True, format_func=lambda g: label("全部", "All") if g == "全部" else g,
                     key="section", bind="query-params", label_visibility="collapsed", wrap=True)
    matches = find_topics(topics, query, group)
    if not matches:
        st.write(label("没有找到匹配的章节。可以缩短关键词，或切换到「全部」。", "No topics match. Try fewer keywords or choose All."))
        st.html(guide_link("index", label("清除搜索与筛选", "Clear search and filters")))
    elif query.strip():
        st.subheader(label(f"搜索结果 · {len(matches)} 篇", f"Search results · {len(matches)}"), anchor=False)
        topic_rows(matches, show_group=True)
    else:
        for name, members in groupby(matches, key=lambda item: item.group):
            st.subheader(name, anchor=False)
            topic_rows(members)


def show_article(topic):
    trail = guide_link("index", label("操作手册", "User guide")) + f'<span aria-hidden="true"> / </span>{escape(topic.group)}'
    action = ""
    if topic.workspace:
        action = (f'<a class="guide-task" href="{escape(topic.workspace, quote=True)}" target="_blank" '
                  f'rel="noopener">{label("打开对应工作台", "Open workspace")} <span aria-hidden="true">↗</span></a>')
    st.html(f'<div class="guide-path"><nav aria-label="当前位置">{trail}</nav>{action}</div>')
    st.title(topic.title, anchor=False)
    st.html(f'<p class="guide-lead">{escape(topic.question)}</p>')
    with st.container(key="guide_article"):
        # Use the native copy button and wrap long Chinese prompts on narrow screens.
        for index, part in enumerate(re.split(r"^```text\n(.*?)\n```$", topic.body, flags=re.M | re.S)):
            if index % 2:
                with st.container(gap=None):
                    st.caption(label("Agent 提问示例", "Example prompt"))
                    st.code(part, language=None, wrap_lines=True)
            elif part.strip():
                st.markdown(part.strip(), anchors=False)
    st.html('<div class="guide-footer">' + guide_link("index", label("← 返回目录与搜索", "← Back to contents and search")) + "</div>")


def render_guide(slug):
    document = GUIDE_FILE.with_name(label("user_guide.md", "user_guide.en.md")).read_text(encoding="utf-8")
    topics = read_topics(document)
    current = next((topic for topic in topics if topic.slug == slug), None)
    st.html(Path(__file__).with_name("user_guide.css"))
    if st.context.cookies.get("drive_tone") == "dark":
        st.html(Path(__file__).with_name("guide_graphite.css"))
    contents(topics, current.slug if current else "index", document)
    with st.container(key="guide_page"):
        if current:
            show_article(current)
        else:
            if slug not in ("", "index"):
                st.info(label("这个章节链接已失效，可以从下方目录重新选择。", "This chapter is unavailable. Select a topic from the contents."))
            show_index(topics)
