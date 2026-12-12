"""Read-only nuScenes-QA source files, joined by sample token to local sensor data."""
from contextlib import closing
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import ijson
from PIL import Image

from .detection_data import APP, VERSION

CAMERAS = {"CAM_FRONT_LEFT": "左前", "CAM_FRONT": "前方", "CAM_FRONT_RIGHT": "右前",
           "CAM_BACK_LEFT": "左后", "CAM_BACK": "后方", "CAM_BACK_RIGHT": "右后"}


def question_index(root):
    tables = root / VERSION
    sources = {s: root / "nuscenes-qa/questions" / f"NuScenes_{s}_questions.json" for s in ("val", "train")}
    signature = hashlib.sha256(str(root.resolve()).encode())
    for p in [tables / (s + ".json") for s in ("scene","sample","sample_data")] + list(sources.values()):
        stat = p.stat()
        signature.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    cache = APP / ".cache/nuscenes_qa"
    cache.mkdir(exist_ok=True, parents=True)
    target = cache / f"qa-v1-{signature.hexdigest()[:20]}.sqlite"
    if target.exists():
        return target
    with (cache / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return target
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            build = Path(tmp) / "qa.sqlite"
            with closing(sqlite3.connect(build)) as db:
                db.executescript("""
                    CREATE TABLE frames(sample TEXT PRIMARY KEY, scene TEXT, frame INTEGER, UNIQUE(scene,frame));
                    CREATE TABLE sensors(sample TEXT, channel TEXT, file TEXT, token TEXT, PRIMARY KEY(sample,channel));
                    CREATE TABLE questions(id INTEGER PRIMARY KEY, split TEXT, sample TEXT, question TEXT, answer TEXT, kind TEXT, hops INTEGER);
                """)
                names = {r["token"]:r["name"] for r in json.loads((tables/"scene.json").read_text())}
                frame_counts = {}
                for row in sorted(json.loads((tables/"sample.json").read_text()), key=lambda r:r["timestamp"]):
                    scene = names[row["scene_token"]]
                    number = frame_counts.get(scene, 0) + 1
                    frame_counts[scene] = number
                    db.execute("INSERT INTO frames VALUES(?,?,?)", (row["token"],scene,number))
                with (tables / "sample_data.json").open("rb") as stream:
                    def sensor_rows():
                        for r in ijson.items(stream,"item"):
                            if r["is_key_frame"]:
                                path = Path(r["filename"])
                                if path.parent.name in CAMERAS or path.parent.name == "LIDAR_TOP":
                                    yield r["sample_token"], path.parent.name, str(path), r["token"]
                    db.executemany("INSERT INTO sensors VALUES(?,?,?,?)", sensor_rows())
                for split, path in sources.items():
                    with path.open("rb") as stream:
                        db.executemany("INSERT INTO questions(split,sample,question,answer,kind,hops) VALUES(?,?,?,?,?,?)",
                                       ((split,q["sample_token"],q["question"],str(q["answer"]),q["template_type"],q["num_hop"])
                                        for q in ijson.items(stream,"questions.item")))
                db.executescript("CREATE INDEX q_sample ON questions(sample,split,id); CREATE INDEX q_split ON questions(split,sample);")
                db.commit()
            os.replace(build,target)
    return target


def scene_list(db, split):
    return [r[0] for r in db.execute("SELECT DISTINCT f.scene FROM frames f JOIN questions q USING(sample) WHERE q.split=? ORDER BY f.scene",(split,))]


def frame_list(db, scene, split):
    return list(db.execute("SELECT f.frame,f.sample,count(q.id) FROM frames f LEFT JOIN questions q ON q.sample=f.sample AND q.split=? WHERE f.scene=? GROUP BY f.frame ORDER BY f.frame",(split,scene)))


def cameras_for(db, root, sample):
    rows = dict(db.execute("SELECT channel,file FROM sensors WHERE sample=?",(sample,)))
    return {k:root / rows[k] for k in CAMERAS if k in rows}


def jpeg(path, width=960):
    with Image.open(path) as img:
        img.thumbnail((width,width), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        img.convert("RGB").save(buffer,format="JPEG",quality=85)
    return buffer.getvalue()
