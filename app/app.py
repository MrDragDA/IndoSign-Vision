"""IndoSign Vision - Indonesian traffic-sign detection with human-in-the-loop verification.

Run from the project root:   streamlit run app/app.py
Admin access:               INDOSIGN_ADMIN_PASSWORD   (required to unlock Review)
Research prototype only - NOT a road-ready driving system.
"""
from __future__ import annotations

import base64
import io
import hmac
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
import db                                  # noqa: E402
from sign_info import get_info             # noqa: E402

st.set_page_config(page_title="IndoSign Vision", page_icon="🚦", layout="wide")

ENV_OPTIONS = ["Normal / daylight", "Night / low light", "Rain", "Fog / haze",
               "Motion blur", "Faded / worn sign", "Partly hidden", "Other"]
COLORS = {"Correct": (46, 160, 67), "Wrong class": (240, 140, 0), "Not a sign": (220, 40, 40), "Added": (30, 120, 230)}
BOX_EDITOR = components.declare_component("indosign_box_editor", path=str(APP_DIR / "box_editor"))
ACTION_TO_DB = {"Correct": "confirmed", "Wrong class": "corrected", "Not a sign": "rejected"}


# ------------------------------------------------------------------ helpers
def show_image(img, **kw):
    try:
        st.image(img, width="stretch", **kw)
    except Exception:                       # older Streamlit versions
        st.image(img, use_container_width=True, **kw)


def get_font(size: int):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(img: Image.Image, items: list[dict]) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    lw = max(2, img.width // 300)
    font = get_font(max(14, img.width // 55))
    for it in items:
        col = COLORS[it["kind"]]
        d.rectangle(it["box"], outline=col, width=lw)
        tb = d.textbbox((0, 0), it["label"], font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        x, y = it["box"][0], max(it["box"][1] - th - 8, 0)
        d.rectangle([x, y, x + tw + 8, y + th + 8], fill=col)
        d.text((x + 4, y + 2), it["label"], fill="white", font=font)
    return out


def load_image(uploaded) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    if max(img.size) > 2560:
        img.thumbnail((2560, 2560))
    return img


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


def detect(model, img: Image.Image, conf: float, iou: float) -> list[dict]:
    r = model.predict(img, conf=conf, iou=iou, imgsz=640, verbose=False)[0]
    dets = []
    for b in r.boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
        c = int(b.cls[0])
        dets.append({"cls": r.names[c], "conf": float(b.conf[0]), "box": [x1, y1, x2, y2]})
    return sorted(dets, key=lambda d: -d["conf"])[:30]


def info_caption(cls: str):
    info = get_info(cls)
    text = f"**Category:** {info['category']}"
    if info["meaning"]:
        text += f"  \n**Meaning:** {info['meaning']}"
    if info["description"]:
        text += f"  \n{info['description']}"
    st.caption(text)


def image_data(img):
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ------------------------------------------------------------- detection tab
def detection_tab(model, model_version, names, conf, iou, low_conf):
    st.markdown("Upload a street photo. The model proposes signs; **you** confirm or correct them. "
                "Only verified, consented data can ever be used for retraining.")
    uploaded = st.file_uploader("Photo (JPG / PNG)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Upload an image to start.")
        return
    img = load_image(uploaded)
    W, H = img.size
    file_id = hashlib.sha1(uploaded.getvalue()).hexdigest()[:10]

    run_key = (file_id, model_version, round(conf, 3), round(iou, 3))
    tok = hashlib.md5(str(run_key).encode()).hexdigest()[:6]
    if st.session_state.get("run_key") != run_key:
        with st.spinner("Detecting traffic signs..."):
            st.session_state.dets = detect(model, img, conf, iou)
        st.session_state.run_key, st.session_state.added = run_key, []
        st.session_state.edited_boxes = {}
        st.session_state.new_box = None
        st.session_state.editor_event = None
    dets, added = st.session_state.dets, st.session_state.added

    left, right = st.columns([3, 2])
    with left:
        target = st.selectbox("Choose a box to draw or replace",
                              ["new"] + [f"det:{i}" for i in range(len(dets))] + [f"added:{a['id']}" for a in added],
                              format_func=lambda v: "New / missed sign" if v == "new" else (f"Detection #{int(v.split(':')[1])+1}: {dets[int(v.split(':')[1])]['cls']}" if v.startswith("det:") else next((a["cls"] for a in added if a["id"] == v.split(":",1)[1]), "Removed sign")),
                              key=f"target_{tok}")
    items, records, invalid = [], [], False

    with right:
        st.subheader(f"Detections: {len(dets)}")
        if not dets:
            st.warning("No signs found. Lower the confidence threshold in the sidebar, or add a sign manually below.")
        for i, d in enumerate(dets):
            k = f"{tok}_{i}"
            with st.container(border=True):
                flag = "  ⚠️ **low confidence - please check**" if d["conf"] < low_conf else ""
                st.markdown(f"**#{i + 1} {d['cls']}** · {d['conf']:.0%}{flag}")
                action = st.radio("Verdict", list(ACTION_TO_DB), key=f"act_{k}", horizontal=True, label_visibility="collapsed")
                final_cls = d["cls"]
                if action == "Wrong class":
                    final_cls = st.selectbox("Correct class", names, key=f"cls_{k}",
                                             index=names.index(d["cls"]) if d["cls"] in names else 0)
                box = st.session_state.edited_boxes.get(f"det:{i}", d["box"])
                st.caption(f"Box: {box}")
                if box != d["box"] and st.button("Reset box", key=f"reset_{k}"):
                    st.session_state.edited_boxes.pop(f"det:{i}", None)
                    st.rerun()
                if action != "Not a sign" and (box[2] <= box[0] or box[3] <= box[1]):
                    st.error("Invalid box (x2 > x1 and y2 > y1 required).")
                    invalid = True
                if action != "Not a sign":
                    info_caption(final_cls)
                changed_cls = action == "Wrong class" and final_cls != d["cls"]
                user_action = "rejected" if action == "Not a sign" else ("corrected" if changed_cls or box != d["box"] else "confirmed")
                kind = "Not a sign" if action == "Not a sign" else ("Wrong class" if user_action == "corrected" else "Correct")
                if action != "Not a sign":
                    items.append({"id": f"det:{i}", "box": box, "kind": kind, "label": f"#{i+1} {final_cls} {d['conf']:.0%}"})
                records.append({"source": "model", "predicted_class": d["cls"], "confidence": d["conf"], "bbox": d["box"],
                                "user_action": user_action, "corrected_class": final_cls if changed_cls else None,
                                "corrected_bbox": box if box != d["box"] else None})

        with st.expander("➕ Add a sign the model missed"):
            new_cls = st.selectbox("Class", names, key=f"newcls_{tok}")
            new_box = st.session_state.new_box
            st.caption(f"Drawn box: {new_box}" if new_box else "Select New / missed sign on the left and click two opposite corners.")
            if new_box and st.button("Discard draft", key=f"discard_{tok}"):
                st.session_state.new_box = None
                st.rerun()
            if st.button("Add sign", key=f"add_{tok}", disabled=new_box is None):
                import uuid
                added.append({"id": uuid.uuid4().hex, "cls": new_cls, "box": new_box})
                st.session_state.new_box = None
                st.rerun()
        for j, a in enumerate(added):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**Added:** {a['cls']} {a['box']}")
            if c2.button("Remove", key=f"rm_{tok}_{a['id']}"):
                added.pop(j)
                st.rerun()
            items.append({"id": f"added:{a['id']}", "box": a["box"], "kind": "Added", "label": a["cls"]})
            records.append({"source": "user_added", "user_action": "added", "corrected_class": a["cls"], "corrected_bbox": a["box"]})

    with left:
        if st.session_state.new_box:
            items.append({"id": "new", "box": st.session_state.new_box, "kind": "Added", "label": "Draft (not yet added)"})
        payload = [{**it, "color": "#%02x%02x%02x" % COLORS[it["kind"]]} for it in items]
        event = BOX_EDITOR(image=image_data(img), width=W, height=H, items=payload,
                           target=target, run=tok, disabled=bool(st.session_state.get(f"done_{file_id}")), key=f"editor_{tok}", default=None)
        if isinstance(event, dict) and event.get("run") == tok and event.get("event") != st.session_state.editor_event:
            st.session_state.editor_event = event.get("event")
            b = event.get("box", [])
            t = event.get("target")
            if isinstance(b, list) and len(b) == 4 and all(type(v) is int for v in b) and 0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H and b[2]-b[0]>=2 and b[3]-b[1]>=2 and not st.session_state.get(f"done_{file_id}"):
                if t == "new":
                    st.session_state.new_box = b
                elif t in [f"det:{i}" for i in range(len(dets))]:
                    st.session_state.edited_boxes[t] = b
                else:
                    for a in added:
                        if t == f"added:{a['id']}":
                            a["box"] = b
                st.rerun()
        st.caption("Green: confirmed · Orange: corrected · Blue: added · Purple: selected. Rejected signs are hidden.")

    st.divider()
    st.subheader("Submit for review")
    default_env = 1 if np.asarray(img.convert("L")).mean() < 70 else 0
    env = st.selectbox("Condition in this photo", ENV_OPTIONS, index=default_env)
    consent = st.checkbox("I agree that this image and my corrections may be stored and used to build a research dataset. "
                          "Location/EXIF metadata is removed. Automatic face/licence-plate blurring is NOT implemented yet - "
                          "please do not upload photos in which people or plates are clearly identifiable.")
    done = st.session_state.get(f"done_{file_id}")
    if done:
        st.success(f"Submitted. Reference: `{done}` (status: pending review). Thank you!")
    if st.session_state.new_box is not None:
        st.info("Add or discard the draft box before submitting.")
    if st.button("Submit verified annotations", type="primary", disabled=(not consent) or invalid or bool(done) or st.session_state.new_box is not None):
        image_id = db.save_submission(img, env, model_version, consent, records)
        st.session_state[f"done_{file_id}"] = image_id
        st.rerun()


# ---------------------------------------------------------------- review tab
def review_tab(names):
    pw = os.environ.get("INDOSIGN_ADMIN_PASSWORD")
    if not pw or not pw.strip():
        st.warning("Review is locked. The administrator must configure INDOSIGN_ADMIN_PASSWORD before review or export is available.")
        return
    entered = st.text_input("Admin password", type="password", key="review_password")
    if not hmac.compare_digest(entered.encode("utf-8"), pw.encode("utf-8")):
        st.info("Enter the admin password to review submissions.")
        return

    pending = db.list_images("pending")
    st.markdown(f"**{len(pending)}** submissions waiting for review.")
    if len(pending):
        sel = st.selectbox("Submission", pending.image_id.tolist(),
                           format_func=lambda i: f"{i} · {pending.set_index('image_id').loc[i, 'env_condition']}")
        row = pending.set_index("image_id").loc[sel]
        try:
            with Image.open(db.resolve_image_path(row.image_path, sel)) as source:
                img = source.convert("RGB")
        except (OSError, ValueError):
            st.error("The stored image is missing or invalid. Restore the upload before reviewing it.")
            return
        final = db.final_annotations(sel)
        items = [{"box": a["box"], "kind": "Added" if a["action"] == "added" else ("Wrong class" if a["action"] == "corrected" else "Correct"),
                  "label": a["cls"]} for a in final]
        c1, c2 = st.columns([3, 2])
        with c1:
            show_image(annotate(img, items))
        with c2:
            st.write(f"Condition: **{row.env_condition}** · model: `{row.model_version}` · uploaded {row.uploaded_at}")
            st.dataframe(db.annotations_of(sel).drop(columns=["image_id"]), hide_index=True)
            st.caption("Approve only if EVERY visible sign is labelled with the right class and a tight box.")
            a, r = st.columns(2)
            if a.button("✅ Approve", type="primary"):
                db.set_status(sel, "approved"); st.rerun()
            if r.button("❌ Reject"):
                db.set_status(sel, "rejected"); st.rerun()
    st.divider()
    if st.button("Export approved submissions as YOLO dataset"):
        res = db.export_yolo(names, APP_DIR / "data" / "verified_export")
        st.success(f"Exported {res['images']} images / {res['boxes']} boxes to app/data/verified_export "
                   f"({res['skipped_unknown_class']} boxes skipped: class not in current model).")


# ----------------------------------------------------------------- stats tab
def stats_tab():
    s = db.stats()
    imgs, acts = s["images"], s["annotations"]
    if imgs.empty:
        st.info("No submissions yet.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Submissions", len(imgs))
    c2.metric("Approved", int((imgs.verification_status == "approved").sum()))
    model_acts = acts[acts.user_action.isin(["confirmed", "corrected", "rejected"])]
    if len(model_acts):
        c3.metric("Model predictions accepted as-is", f"{(model_acts.user_action == 'confirmed').mean():.0%}")
    st.bar_chart(imgs.verification_status.value_counts())
    st.markdown("**Photos by condition**")
    st.bar_chart(imgs.env_condition.value_counts())
    fixed = acts[acts.user_action == "corrected"]
    if len(fixed):
        st.markdown("**Most common corrections (predicted → correct)**")
        st.dataframe(fixed.groupby(["predicted_class", "corrected_class"]).size().sort_values(ascending=False)
                     .rename("count").reset_index().head(15), hide_index=True)


# ---------------------------------------------------------------------- main
def main():
    st.title("🚦 IndoSign Vision")
    st.caption("Indonesian traffic-sign detection · human-in-the-loop dataset expansion · "
               "**research prototype - not a road-ready driving system**")

    weights = sorted((ROOT / "saved_models").glob("*.pt"))
    with st.sidebar:
        st.header("Settings")
        if not weights:
            st.error("No weights in saved_models/. Train a model first (notebook 04).")
            st.stop()
        default = next((i for i, p in enumerate(weights) if p.stem == "indosign_best"), 0)
        wpath = st.selectbox("Model", weights, index=default, format_func=lambda p: p.stem)
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("NMS IoU", 0.3, 0.9, 0.7, 0.05)
        low_conf = st.slider("Flag detections below", 0.1, 0.9, 0.5, 0.05)

    model = load_model(str(wpath))
    names = [model.names[i] for i in sorted(model.names)]
    version = f"{wpath.stem}"

    tab1, tab2, tab3 = st.tabs(["Detect & verify", "Review (admin)", "Dataset stats"])
    with tab1:
        detection_tab(model, version, names, conf, iou, low_conf)
    with tab2:
        review_tab(names)
    with tab3:
        stats_tab()


main()
