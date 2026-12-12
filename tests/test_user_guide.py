import unittest
from urllib.parse import parse_qs, urlsplit

from streamlit.testing.v1 import AppTest

from drive_agent_3d.platform_agent import PAGES
from drive_agent_3d.user_guide import GUIDE_FILE, find_topics, read_topics


class UserGuideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.topics = read_topics(GUIDE_FILE.read_text(encoding="utf-8"))

    def test_topics_link_to_every_workspace(self):
        slugs = [topic.slug for topic in self.topics]
        self.assertEqual(len(slugs), len(set(slugs)))
        routes = set()
        datasets = set()
        for topic in self.topics:
            self.assertTrue(topic.title and topic.question and topic.body)
            if not topic.workspace:
                continue
            url = urlsplit(topic.workspace)
            self.assertEqual((url.scheme, url.netloc, url.path), ("", "", ""))
            query = parse_qs(url.query)
            dataset, = query["dataset"]
            datasets.add(dataset)
            if dataset == "nuscenes":
                task, = query["task"]
                routes.add(task)
        self.assertEqual(datasets, {"nuscenes", "semantickitti", "waymo"})
        self.assertEqual(routes, set(PAGES))

    def test_search_uses_article_text_and_section(self):
        cases = [
            ("BAD CASE", "nuScenes", "regressions"),
            ("semkitti 新权重", "SemanticKITTI", "sk-retest"),
            ("未来 占据", "nuScenes", "forecast"),
        ]
        for query, group, slug in cases:
            with self.subTest(query=query):
                matches = find_topics(self.topics, query, group)
                self.assertIn(slug, [topic.slug for topic in matches])
                self.assertTrue(all(topic.group == group for topic in matches))
        self.assertEqual(find_topics(self.topics, "没有这一章xyz", "全部"), [])

    def test_web_entry_search_article_and_unknown_bookmark(self):
        def open_guide(slug, **filters):
            page = AppTest.from_file(str(GUIDE_FILE.parents[1] / "app.py"))
            page.query_params.update(guide=slug, **filters)
            page.run()
            self.assertFalse(list(page.exception))
            return page

        index = open_guide("index", q="badcase", section="nuScenes")
        self.assertEqual(index.subheader[0].value, "搜索结果 · 1 篇")
        self.assertEqual(index.get("download_button")[0].proto.label, "下载完整手册")
        article = open_guide("regressions")
        self.assertEqual(article.title[0].value, "连续实例退化诊断")
        self.assertIn("查看整个退化片段的逐帧召回率", article.markdown[0].value)
        self.assertIn("scene-0018", article.code[0].value)
        fallback = open_guide("removed-chapter")
        self.assertEqual(fallback.title[0].value, "操作手册")
        self.assertTrue(fallback.info)
