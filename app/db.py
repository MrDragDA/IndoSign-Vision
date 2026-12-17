"""SQLite storage for user submissions and the human-in-the-loop review queue.

Tables follow the proposal's data design: image id/path, predicted class, confidence, bounding box,
corrected class/box, verification status, environmental condition, model version, upload time.
(Swap this module for Supabase/Postgres later - the app only uses the functions below.)
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import uuid
import re
from pathlib import Path

import pandas as pd
from PIL import Image

DATA_DIR = Path(__file__).resolve().parent / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "indosign.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS images(
    image_id TEXT PRIMARY KEY,
    image_path TEXT NOT NULL,
    width INTEGER, height INTEGER,
    uploaded_at TEXT NOT NULL,
    env_condition TEXT,
    model_version TEXT,
    consent INTEGER NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'pending',   -- pending | approved | rejected
    reviewed_at TEXT
);
CREATE TABLE IF NOT EXISTS annotations(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id TEXT NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
    source TEXT NOT NULL,              -- model | user_added
    predicted_class TEXT,
    confidence REAL,
    bbox TEXT,                         -- JSON [x1,y1,x2,y2] in pixels (model output)
    user_action TEXT NOT NULL,         -- confirmed | corrected | rejected | added
    corrected_class TEXT,
    corrected_bbox TEXT                -- JSON [x1,y1,x2,y2] if the user changed/added the box
);
"""


def _conn():
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    # Existing Windows/absolute paths are migrated only when the matching upload exists.
    for row in con.execute("SELECT image_id, image_path FROM images").fetchall():
        try:
            path = resolve_image_path(row["image_path"], row["image_id"])
        except (ValueError, OSError):
            continue
        relative = path.relative_to(DATA_DIR).as_posix()
        if row["image_path"] != relative:
            con.execute("UPDATE images SET image_path=? WHERE image_id=?", (relative, row["image_id"]))
    con.commit()
    return con


def resolve_image_path(stored_path: str, image_id: str) -> Path:
    """Resolve only the expected upload inside this installation's data directory.

    Legacy absolute Windows paths are never opened; locate their local upload by ID.
    """
    if not re.fullmatch(r"[0-9a-f]{12}", str(image_id)):
        raise ValueError("Invalid image ID")
    expected = (UPLOAD_DIR / f"{image_id}.jpg").resolve()
    if expected.parent != UPLOAD_DIR.resolve() or not expected.is_file():
        raise FileNotFoundError(f"Upload missing: {image_id}")
    return expected


def _val(x):
    """NULL-safe: pandas returns NaN for SQL NULL."""
    return None if x is None or (isinstance(x, float) and x != x) else x


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def save_submission(image: Image.Image, env_condition: str, model_version: str, consent: bool,
                    annotations: list[dict]) -> str:
    """Store the (EXIF-free) image and its annotations; status starts as 'pending'."""
    if not consent:
        raise ValueError("Consent is required to store an image.")
    image_id = uuid.uuid4().hex[:12]
    clean = Image.new("RGB", image.size)          # fresh image -> no EXIF / GPS metadata is carried over
    clean.paste(image.convert("RGB"))
    path = UPLOAD_DIR / f"{image_id}.jpg"
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    clean.save(path, "JPEG", quality=92)
    with _conn() as con:
        con.execute("INSERT INTO images(image_id,image_path,width,height,uploaded_at,env_condition,model_version,consent) "
                    "VALUES(?,?,?,?,?,?,?,1)",
                    (image_id, path.relative_to(DATA_DIR).as_posix(), clean.width, clean.height, _now(), env_condition, model_version))
        for a in annotations:
            con.execute("INSERT INTO annotations(image_id,source,predicted_class,confidence,bbox,user_action,corrected_class,corrected_bbox) "
                        "VALUES(?,?,?,?,?,?,?,?)",
                        (image_id, a["source"], a.get("predicted_class"), a.get("confidence"),
                         json.dumps(a["bbox"]) if a.get("bbox") else None, a["user_action"],
                         a.get("corrected_class"), json.dumps(a["corrected_bbox"]) if a.get("corrected_bbox") else None))
    return image_id


def list_images(status: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM images" + (" WHERE verification_status=?" if status else "") + " ORDER BY uploaded_at DESC"
    with _conn() as con:
        return pd.read_sql_query(q, con, params=(status,) if status else ())


def annotations_of(image_id: str) -> pd.DataFrame:
    with _conn() as con:
        return pd.read_sql_query("SELECT * FROM annotations WHERE image_id=?", con, params=(image_id,))


def final_annotations(image_id: str) -> list[dict]:
    """What the image's ground truth would be: user corrections win, rejected detections are dropped."""
    out = []
    for r in annotations_of(image_id).itertuples():
        if r.user_action == "rejected":
            continue
        cls = _val(r.corrected_class) or _val(r.predicted_class)      # pandas gives NaN (truthy!) for NULL
        raw_box = _val(r.corrected_bbox) or _val(r.bbox)
        box = json.loads(raw_box) if raw_box else None
        if cls and box:
            out.append({"cls": cls, "box": box, "confidence": r.confidence, "action": r.user_action})
    return out


def set_status(image_id: str, status: str):
    assert status in ("pending", "approved", "rejected")
    with _conn() as con:
        con.execute("UPDATE images SET verification_status=?, reviewed_at=? WHERE image_id=?", (status, _now(), image_id))


def stats() -> dict:
    with _conn() as con:
        imgs = pd.read_sql_query("SELECT verification_status, env_condition FROM images", con)
        acts = pd.read_sql_query("SELECT user_action, predicted_class, corrected_class FROM annotations", con)
    return {"images": imgs, "annotations": acts}


def export_yolo(class_names: list[str], out_dir: Path) -> dict:
    """Write all APPROVED images as a YOLO dataset (images/ + labels/). Unknown class names are skipped."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    idx = {n: i for i, n in enumerate(class_names)}
    n_img = n_box = n_skip = 0
    for r in list_images("approved").itertuples():
        lines = []
        for a in final_annotations(r.image_id):
            if a["cls"] not in idx:
                n_skip += 1
                continue
            x1, y1, x2, y2 = a["box"]
            x1, x2 = max(0, min(x1, r.width)), max(0, min(x2, r.width))
            y1, y2 = max(0, min(y1, r.height)), max(0, min(y2, r.height))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{idx[a['cls']]} {(x1 + x2) / 2 / r.width:.6f} {(y1 + y2) / 2 / r.height:.6f} "
                         f"{(x2 - x1) / r.width:.6f} {(y2 - y1) / r.height:.6f}")
        if not lines:
            continue
        with Image.open(resolve_image_path(r.image_path, r.image_id)) as source:
            source.convert("RGB").save(out_dir / "images" / f"{r.image_id}.jpg", quality=95)
        (out_dir / "labels" / f"{r.image_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_img += 1
        n_box += len(lines)
    return {"images": n_img, "boxes": n_box, "skipped_unknown_class": n_skip}
