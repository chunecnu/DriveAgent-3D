"""Build the Pages shortcuts from verified archive data. Never publish Waymo scans."""

import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from drive_agent_3d import quick_examples as quick
from drive_agent_3d.seg_eval.audit import agent, motion_export

TARGET = Path(__file__).resolve().parents[1] / "docs/badcase/examples/quick"
ROUTE = {quick.NU: "nu", quick.SK: "audit", quick.WM: "waymoEval"}


def preview(folder, key, ex):
    entry = dict(key=key, route=ROUTE[ex.dataset], title=ex.title[0],
                 dataset=quick.LABELS[ex.dataset], tab=ex.tab)
    if ex.dataset == quick.WM:
        return entry
    with patch.object(agent.st, "session_state", {}):
        quick.launch(key)
        s = agent.state(ex.dataset)
        if ex.tab == "events":
            z = s["event_result"]["summary"]
            entry["caption"] = f'{z["cases"]:,} → {z["events"]:,} 个事件 · 覆盖 {z["event_fn_coverage_pct"]:.1f}% 漏分点'
        elif ex.tab == "impact":
            d = s["impact_result"]
            entry["caption"] = f'{d["total"]["events"]:,} 段低召回 → {d["sustained"]["events"]:,} 段持续失效'
        else:
            clip = s["motion_clip"]
            row = clip["rows"][ex.focus - clip["rows"][0]["n"]]
            frame = next(x for x in clip["frames"] if x["n"] == row["n"])
            pred, count = frame["errors"][0]
            if key == "recovery":
                a = next(a for a in clip["recovery"] if a["drop"] == ex.focus)
                summary = f'点数 {a["before"]} → {a["after"]} · 稳定命中滞后 {a["delay_after_restore_s"]:.2f} 秒'
            elif key == "pedestrian":
                e = s["motion_result"]["events"][s["motion_rank"]]
                summary = f'{e["scene"]} · {e["first"]}–{e["last"]} 帧 · {e["errors"]} 点全漏'
            elif key == "approach":
                summary = f'接近速度 {row["closing"]:.2f} m/s · {count:,} 点错成 {pred}'
            elif key == "crossing":
                summary = f'距离 {row["distance"]:.2f} m · {count} 点错成 {pred}'
            else:
                summary = f'{ex.focus:06d} 帧 · {count} 点错分 · 召回率 {row["recall"]:.2f}%'
            entry["caption"] = summary
            local = key in ("rider", "approach")
            raw = motion_export.image({**clip, "frames": [frame]}, local, mark_target=not local)
            image = Image.open(BytesIO(base64.b64decode(raw.split(",", 1)[1])))
            image.thumbnail((300, 218), Image.Resampling.LANCZOS)
            image.save(folder / (key + ".webp"), quality=94)
    return entry


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TARGET) as temp:
        folder = Path(temp)
        entries = [preview(folder, k, v) for k, v in quick.EXAMPLES.items()]
        for image in folder.glob("*.webp"):
            image.replace(TARGET / image.name)
        data = folder / "catalog.json"
        data.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        data.replace(TARGET / data.name)


if __name__ == "__main__":
    main()
