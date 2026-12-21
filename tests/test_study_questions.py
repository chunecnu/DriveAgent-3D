"""The Pages client selects evidence; it cannot supply new evidence or private archives."""
import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from starlette.applications import Starlette
from starlette.testclient import TestClient
from deploy import study_questions as study


class PublicStudyTest(unittest.TestCase):
    def body(self, key):
        raw = (study.ROOT / (key + ".json")).read_bytes()
        d = json.loads(raw)
        return dict(key=key, version=hashlib.sha256(raw).hexdigest(),
                    turns=[dict(q=d["questions"][0], n=d["focus"])])

    def test_reconcile_all_scans(self):
        for key in study.PUBLIC:
            body = self.body(key)
            data, _ = study.evidence(body)
            self.assertEqual(data["focus"], data["current"]["n"])
            self.assertNotIn("Waymo", data["dataset"])
            for r in data["frames"]:
                self.assertTrue((study.ROOT / f"{'pedestrian' if key=='compare' else key}-{r['n']}.png").is_file())
                if key == "compare":
                    self.assertEqual(len(r["comparison"]), 5)
                    self.assertTrue(all(sum(h) == r["gt"] for h in r["comparison"]))
                else:
                    self.assertEqual(r["hits"] + r["missed"], r["gt"])
                    self.assertEqual(sum(r["errors"].values()), r["missed"])

    def test_reject_stale_invalid_private_and_injected(self):
        body = self.body("rider")
        for change in (dict(key="waymo-person"), dict(key="../a"), dict(version="stale"),
                       dict(turns=[]), dict(turns=[dict(n=0, q="go")]),
                       dict(turns=[dict(n=3120, q="go", gt=1000)]), dict(model="other")):
            with self.assertRaises(ValueError):
                study.evidence({**body, **change})

    def test_route_binds_last_frame_and_fixed_model(self):
        body = self.body("rider")
        body["turns"].append(dict(q="这一帧呢？", n=3121))
        with (patch.object(study, "public_site", return_value=True),
              patch.object(study, "chat_enabled", return_value=True),
              patch.object(study, "public_client") as factory,
              TestClient(Starlette(routes=study.routes)) as c):
            self.assertEqual(c.post("/study/question", json=body).status_code, 403)
            headers = {"Origin": study.PAGES}
            self.assertEqual(c.post("/study/question", headers=headers, json={**body,"key":"waymo-truck"}).status_code, 400)
            factory.assert_not_called()
            from unittest.mock import AsyncMock
            create = AsyncMock(return_value=SimpleNamespace(output_text="verified", status="completed"))
            factory.return_value.__aenter__.return_value.responses.create = create
            r = c.post("/study/question", headers=headers, json=body)
            self.assertEqual(r.status_code, 200)
            self.assertEqual((r.json()["frame"], r.json()["model"]), (3121, "gpt-6.3-astra"))
            sent = json.loads(create.call_args.kwargs["input"])
            self.assertEqual(sent["archive"]["current"]["hits"], 748)
            self.assertEqual(sent["question"], body["turns"][-1])
            self.assertEqual(sent["previous_questions"], body["turns"][:-1])

    def test_device_approval_required_even_with_a_known_url(self):
        base = "/device/waymo/study/"
        with (patch.object(study, "public_site", return_value=True),
              patch.object(study, "chat_enabled", return_value=True),
              patch.object(study, "device_view", return_value=None),
              patch.object(study, "public_client") as factory,
              TestClient(Starlette(routes=study.routes), base_url="https://studio.test") as c):
            self.assertEqual(c.get(base + "waymo-person", follow_redirects=False).status_code, 307)
            for name in ("waymo-truck-3.png", "waymo-impact.pdf", "waymo-person.json"):
                r = c.get(base + "assets/" + name)
                self.assertEqual(r.status_code, 403)
                self.assertIn("no-store", r.headers["cache-control"])
            self.assertEqual(c.post(base + "question", headers={"Origin": "https://studio.test"}, json={}).status_code, 403)
            factory.assert_not_called()

    def test_device_files_and_questions_stay_same_origin(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        base = "/device/waymo/study/"
        with (TemporaryDirectory() as folder,
              patch.object(study, "PRIVATE_ROOT", Path(folder)),
              patch.object(study, "public_site", return_value=True),
              patch.object(study, "device_view", return_value={}),
              patch.object(study, "chat_enabled", return_value=True),
              TestClient(Starlette(routes=study.routes), base_url="https://studio.test") as c):
            sample = json.dumps(dict(dataset="Waymo", frames=[{"n": 3}], questions=["test"])).encode()
            (Path(folder) / "waymo-truck.json").write_bytes(sample)
            body = dict(key="waymo-truck", version=hashlib.sha256(sample).hexdigest(), turns=[dict(q="now", n=3)])
            self.assertEqual(study.evidence(body, paired=True)[0]["current"], {"n": 3})
            with self.assertRaises(ValueError):
                study.evidence(body)
            with self.assertRaises(ValueError):
                study.evidence(self.body("rider"), paired=True)
            page = c.get(base + "waymo-truck")
            self.assertIn('data-paired="waymo-truck"', page.text)
            self.assertEqual(c.get(base + "assets/waymo-truck.json").content, sample)
            self.assertEqual(c.get(base + "assets/other.json").status_code, 404)
            self.assertEqual(c.post(base + "question", headers={"Origin": study.PAGES}, json=body).status_code, 403)
