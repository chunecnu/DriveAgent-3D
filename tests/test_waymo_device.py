import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from starlette.applications import Starlette
from starlette.testclient import TestClient

from deploy.waymo_device_routes import routes
from drive_agent_3d import waymo_device as devices


class WaymoDeviceTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.object(devices, "DB", Path(folder.name) / "devices.sqlite3"))
        self.enterContext(patch.dict(os.environ, DRIVEAGENT_PUBLIC="0"))
        self.origin = "https://workbench.test"

    def link(self):
        return devices.make_link(self.origin, {"waymo_view": "连续多帧", "waymo_count_requested": 5,
                                               "waymo_start_validation_scene": 12,
                                               "general_chat": "other data"}).split("#")[1]

    def test_one_use_and_expiration(self):
        code = self.link()
        with ThreadPoolExecutor(4) as pool:
            tokens = [s for s in pool.map(devices.redeem, [code] * 4) if s]
        self.assertEqual(len(tokens), 1)
        self.assertEqual(devices.device_view(tokens[0]),
                         {"waymo_view": "连续多帧", "waymo_count_requested": 5, "waymo_start_validation_scene": 12})
        with patch.object(devices.time, "time", return_value=0):
            expired = self.link()
        self.assertIsNone(devices.redeem(expired))
        with patch.object(devices.time, "time", return_value=10**10):
            self.assertIsNone(devices.device_view(tokens[0]))
        with patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"), self.assertRaises(PermissionError):
            self.link()

    def test_workstation_confirms_only_the_browser_displaying_the_code(self):
        clients = [TestClient(Starlette(routes=routes), base_url=self.origin) for _ in range(2)]
        first, second = clients
        codes = [c.post("/device/waymo/request", headers={"Origin":self.origin}).json()["code"] for c in clients]
        self.assertNotEqual(*codes)
        self.assertEqual(first.post("/device/waymo/request", headers={"Origin":self.origin}).json()["code"], codes[0])
        self.assertFalse(first.get("/device/waymo/status").json()["connected"])
        with patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"), self.assertRaises(PermissionError):
            devices.approve_device(codes[0])
        self.assertTrue(devices.approve_device(codes[0]))
        self.assertTrue(first.get("/device/waymo/status").json()["connected"])
        self.assertFalse(second.get("/device/waymo/status").json()["connected"])
        self.assertFalse(devices.approve_device(codes[0]))
        with patch.object(devices.time, "time", return_value=10**10):
            self.assertFalse(devices.approve_device(codes[1]))

    def test_private_scan_is_available_only_to_paired_browser(self):
        window = []
        url = devices.store_packet(b"synthetic point packet", window)
        client = TestClient(Starlette(routes=routes), base_url=self.origin)
        code = self.link()
        self.assertEqual(client.get(url).status_code, 403)
        self.assertEqual(client.post("/device/waymo/connect", content=code,
                                     headers={"Origin":"https://elsewhere.test"}).status_code, 403)
        paired = client.post("/device/waymo/connect", content=code, headers={"Origin":self.origin})
        self.assertEqual(paired.status_code, 204)
        self.assertIn("HttpOnly", paired.headers["set-cookie"])
        self.assertIn("Secure", paired.headers["set-cookie"])
        answer = client.get(url)
        self.assertEqual(answer.content, b"synthetic point packet")
        self.assertIn("no-store", answer.headers["cache-control"])
        client.cookies.clear()
        self.assertEqual(client.get(url).status_code, 403)
        window.clear()
        self.assertIsNone(devices.read_packet(url.rsplit("/", 1)[-1]))


class TemporaryOriginTest(unittest.TestCase):
    def test_device_url_expires_and_rejects_unknown_hosts(self):
        import json
        with (TemporaryDirectory() as folder, patch.object(devices, "DB", Path(folder) / "db"),
              patch.object(devices.time, "time", return_value=120)):
            file = Path(folder) / "demo-connection.json"
            self.assertIsNone(devices._temporary_origin())
            for name, until, valid in (("example.app.lhr.life", 130, True),
                                       ("example.app.lhr.life", 120, False),
                                       ("example.app.lhr.life.invalid", 130, False)):
                link = "https://" + name
                file.write_text(json.dumps(dict(origin=link, issued=100, until=until)))
                self.assertEqual(devices._temporary_origin(), link if valid else None)
