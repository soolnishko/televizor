import os
import io
import json
import time
import threading
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

from flask import (
    Flask, render_template, render_template_string,
    request, redirect, url_for, send_file, flash, Response, jsonify
)

from ultralytics import YOLO

import torch
import torchvision.models as models

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker

from openpyxl import Workbook
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =========================
# PATHS / SETTINGS
# =========================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
OUTPUT_DIR = os.path.join(APP_DIR, "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DB_PATH = os.path.join(APP_DIR, "tv_inventory.db")

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


# =========================
# Translations for Excel/UI (optional)
# =========================
TYPE_RU = {
    "image": "Фото",
    "video": "Видео",
    "camera": "Камера",
    "camera_stream": "Камера",
}


def type_to_ru(t: str) -> str:
    return TYPE_RU.get(t, t)


# =========================
# DB (history)
# =========================
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class RequestLog(Base):
    __tablename__ = "request_logs"

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    input_type = Column(String(20))          # image / video / camera
    input_filename = Column(String(255))

    tv_count = Column(Integer, default=0)
    avg_conf = Column(Float, default=0.0)
    processing_ms = Column(Integer, default=0)

    cls_top1 = Column(String(255), default="")
    cls_top5_json = Column(Text, default="[]")

    output_filename = Column(String(255), default="")


Base.metadata.create_all(engine)



yolo_det = YOLO("yolov8n.pt")

device = "cuda" if torch.cuda.is_available() else "cpu"
cls_weights = models.ResNet18_Weights.DEFAULT
cls_model = models.resnet18(weights=cls_weights).to(device)
cls_model.eval()
cls_preprocess = cls_weights.transforms()
imagenet_labels = cls_weights.meta["categories"]


def _get_tv_class_id(det_model: YOLO):
    for k, v in det_model.names.items():
        if v == "tv":
            return k
    return None


TV_CLASS_ID = _get_tv_class_id(yolo_det)


# =========================
# Utils
# =========================
def ts_name(prefix: str, ext: str) -> str:
    return f"{prefix}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}{ext}"


def is_allowed_file(filename: str) -> bool:
    ext = os.path.splitext(filename.lower())[1]
    return ext in (ALLOWED_IMAGE_EXT | ALLOWED_VIDEO_EXT)


def classify_image_rgb(rgb: np.ndarray, topk: int = 5):
    pil = Image.fromarray(rgb)
    x = cls_preprocess(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = cls_model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    idxs = probs.argsort()[::-1][:topk]
    top5 = [(imagenet_labels[i], float(probs[i])) for i in idxs]
    top1 = top5[0][0] if top5 else ""
    return top1, top5


def save_log(input_type, input_filename, tv_count, avg_conf, processing_ms,
             cls_top1, cls_top5, output_filename):
    db = SessionLocal()
    try:
        row = RequestLog(
            input_type=input_type,
            input_filename=input_filename,
            tv_count=tv_count,
            avg_conf=avg_conf,
            processing_ms=processing_ms,
            cls_top1=cls_top1,
            cls_top5_json=json.dumps(cls_top5, ensure_ascii=False),
            output_filename=output_filename,
        )
        db.add(row)
        db.commit()
    finally:
        db.close()


def save_output_image(rgb: np.ndarray) -> str:
    out_name = ts_name("result", ".jpg")
    out_path = os.path.join(OUTPUT_DIR, out_name)
    Image.fromarray(rgb).save(out_path, quality=92)
    return out_name


# =========================
# Detection for фото/видео
# =========================
def process_image_for_tv(rgb: np.ndarray):
    """
    TV detection for photos:
    - single YOLO pass (NMS inside model)
    """
    start = time.perf_counter()

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    annotated = bgr.copy()

    CONF = 0.12
    IMGSZ = 1280

    r = yolo_det.predict(
        source=annotated,
        conf=CONF,
        imgsz=IMGSZ,
        iou=0.6,
        max_det=600,
        verbose=False,
        classes=[TV_CLASS_ID] if TV_CLASS_ID is not None else None
    )[0]

    count = 0
    confs = []

    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), sc in zip(boxes, scores):
            count += 1
            confs.append(float(sc))
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated, f"tv {float(sc):.2f}",
                (x1, max(0, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2, cv2.LINE_AA
            )

    avg_conf = float(np.mean(confs)) if confs else 0.0
    ms = int((time.perf_counter() - start) * 1000)

    out_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return out_rgb, count, avg_conf, ms


# =========================
# Camera stream (runs only on /camera page)
# =========================
camera_state = {
    "tv_count": 0,
    "avg_conf": 0.0,
    "processing_ms": 0,
    "updated_at": 0.0,
}
camera_lock = threading.Lock()

camera_log_state = {
    "last_log_time": 0.0,
    "last_tv_count": None,
}


def _open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    return cap


def process_image_for_tv_camera_fast(frame_bgr: np.ndarray):
    start = time.perf_counter()

    h, w = frame_bgr.shape[:2]
    target_w = 640
    if w > target_w:
        scale = target_w / w
        frame_bgr = cv2.resize(frame_bgr, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    annotated = frame_bgr.copy()

    CONF = 0.25
    IMGSZ = 416
    MAX_DET = 150

    r = yolo_det.predict(
        source=annotated,
        conf=CONF,
        imgsz=IMGSZ,
        iou=0.6,
        max_det=MAX_DET,
        verbose=False,
        classes=[TV_CLASS_ID] if TV_CLASS_ID is not None else None
    )[0]

    count = 0
    confs = []

    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), sc in zip(boxes, scores):
            count += 1
            confs.append(float(sc))
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

    avg_conf = float(np.mean(confs)) if confs else 0.0
    ms = int((time.perf_counter() - start) * 1000)

    cv2.putText(
        annotated, f"TV: {count}",
        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
        (0, 255, 0), 2, cv2.LINE_AA
    )
    return annotated, count, avg_conf, ms


def gen_camera_stream():
    cap = _open_camera()
    if not cap.isOpened():
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    STREAM_FPS = 12
    DETECT_EVERY_SEC = 1.0
    JPEG_QUALITY = 60

    frame_interval = 1.0 / STREAM_FPS
    last_detect_time = 0.0
    last_jpeg = None

    try:
        while True:
            loop_start = time.perf_counter()

            ok, frame = cap.read()
            if not ok:
                break

            now = time.perf_counter()

            if last_jpeg is None or (now - last_detect_time) >= DETECT_EVERY_SEC:
                last_detect_time = now

                annotated, cnt, avg, ms = process_image_for_tv_camera_fast(frame)

                with camera_lock:
                    camera_state["tv_count"] = int(cnt)
                    camera_state["avg_conf"] = float(avg)
                    camera_state["processing_ms"] = int(ms)
                    camera_state["updated_at"] = time.time()

                # log camera to DB rarely (15s) or when count changes
                now_wall = time.time()
                need_log = False
                last_time = camera_log_state["last_log_time"]
                last_cnt = camera_log_state["last_tv_count"]

                if last_cnt is None or int(cnt) != int(last_cnt):
                    need_log = True
                elif (now_wall - last_time) >= 15:
                    need_log = True

                if need_log:
                    camera_log_state["last_log_time"] = now_wall
                    camera_log_state["last_tv_count"] = int(cnt)

                    save_log(
                        input_type="camera",
                        input_filename="camera_stream",
                        tv_count=int(cnt),
                        avg_conf=float(avg),
                        processing_ms=int(ms),
                        cls_top1="",
                        cls_top5=[],
                        output_filename=""
                    )

                ok2, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok2:
                    last_jpeg = buffer.tobytes()

            if last_jpeg is None:
                ok2, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok2:
                    last_jpeg = buffer.tobytes()

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + last_jpeg + b"\r\n")

            elapsed = time.perf_counter() - loop_start
            to_sleep = frame_interval - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

    finally:
        cap.release()


# =========================
# Flask
# =========================
app = Flask(__name__)
app.secret_key = "dev_secret_key"


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result_ready=False)


CAMERA_PAGE_HTML = """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Камера</title>
  <style>
    :root{--bg1:#eaf5ff;--bg2:#f7fbff;--text:#0b1b2a;--muted:#5b6b7c;--blue:#1e88ff;--blue2:#0b66ff;--shadow:0 10px 28px rgba(6,30,60,.10);--radius:18px;}
    *{box-sizing:border-box;}
    body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial;color:var(--text);background:radial-gradient(900px 500px at 10% 0%, rgba(30,136,255,.20), transparent 60%),linear-gradient(180deg,var(--bg1),var(--bg2));min-height:100vh;}
    a{color:var(--blue2);text-decoration:none;font-weight:900;}
    a:hover{text-decoration:underline;}
    .container{max-width:1000px;margin:0 auto;padding:28px 18px 50px;}
    .top{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px;}
    .card{background:rgba(255,255,255,.9);border-radius:var(--radius);padding:16px;box-shadow:var(--shadow);border:1px solid rgba(30,136,255,.15);}
    .media{border-radius:16px;overflow:hidden;border:1px solid rgba(30,136,255,.16);background:#fff;}
    img{width:100%;display:block;}
    .row{display:flex;gap:10px;margin-top:12px;flex-wrap:wrap;}
    .pill{flex:1 1 200px;background:rgba(30,136,255,.08);border:1px solid rgba(30,136,255,.14);border-radius:16px;padding:10px 12px;}
    .pill .label{font-size:12px;color:var(--muted);}
    .pill .value{font-size:18px;font-weight:900;margin-top:2px;}
  </style>
</head>
<body>
  <div class="container">
    <div class="top">
      <div>
        <div style="font-weight:900; font-size:18px;">Камера</div>
        <div style="color:var(--muted); font-size:13px;">Автоматический подсчёт телевизоров</div>
      </div>
      <a href="/">← На главную</a>
    </div>

    <div class="card">
      <div class="media">
        <img src="/camera_feed" alt="Camera stream">
      </div>

      <div class="row">
        <div class="pill">
          <div class="label">Телевизоров</div>
          <div class="value" id="camCount">—</div>
        </div>
        <div class="pill">
          <div class="label">Средняя уверенность</div>
          <div class="value" id="camConf">—</div>
        </div>
        <div class="pill">
          <div class="label">Время обработки кадра</div>
          <div class="value" id="camMs">—</div>
        </div>
      </div>
    </div>
  </div>

<script>
  async function pollStats(){
    try{
      const r = await fetch("/camera_stats", {cache:"no-store"});
      const s = await r.json();
      document.getElementById("camCount").textContent = s.tv_count ?? "—";
      document.getElementById("camConf").textContent = (s.avg_conf ?? 0).toFixed(2);
      document.getElementById("camMs").textContent = (s.processing_ms ?? 0) + " мс";
    }catch(e){}
  }
  pollStats();
  setInterval(pollStats, 500);
</script>
</body>
</html>
"""


@app.route("/camera", methods=["GET"])
def camera_page():
    return render_template_string(CAMERA_PAGE_HTML)


@app.route("/camera_feed")
def camera_feed():
    return Response(gen_camera_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/camera_stats")
def camera_stats():
    with camera_lock:
        return jsonify(camera_state)


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or f.filename == "":
        flash("Файл не выбран.")
        return redirect(url_for("index"))

    if not is_allowed_file(f.filename):
        flash("Неподдерживаемый формат файла.")
        return redirect(url_for("index"))

    ext = os.path.splitext(f.filename.lower())[1]
    in_name = ts_name("input", ext)
    in_path = os.path.join(UPLOAD_DIR, in_name)
    f.save(in_path)

    try:
        # IMAGE
        if ext in ALLOWED_IMAGE_EXT:
            bgr = cv2.imread(in_path)
            if bgr is None:
                raise ValueError("Не удалось прочитать изображение.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            cls_top1, cls_top5 = classify_image_rgb(rgb)
            out_rgb, tv_count, avg_conf, processing_ms = process_image_for_tv(rgb)
            out_name = save_output_image(out_rgb)

            save_log("image", in_name, tv_count, avg_conf, processing_ms, cls_top1, cls_top5, out_name)

            return render_template(
                "index.html",
                result_ready=True,
                input_filename=in_name,
                output_filename=out_name,
                tv_count=tv_count,
                avg_conf=avg_conf,
                processing_ms=processing_ms,
                cls_top1=cls_top1,
                cls_top5=cls_top5,
                is_video=False
            )

        # VIDEO
        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            raise ValueError("Не удалось открыть видео.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        out_name = ts_name("result_video", ".mp4")
        out_path = os.path.join(OUTPUT_DIR, out_name)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        start = time.perf_counter()
        frame_idx = 0
        step = max(int(fps), 1)  # ~1 frame/sec

        tv_counts, confs = [], []
        first_rgb = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if first_rgb is None:
                first_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                out_rgb, tv_count, avg_conf, _ = process_image_for_tv(rgb)
                tv_counts.append(tv_count)
                confs.append(avg_conf)
                frame = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()

        processing_ms = int((time.perf_counter() - start) * 1000)

        if first_rgb is None:
            first_rgb = np.zeros((224, 224, 3), dtype=np.uint8)

        cls_top1, cls_top5 = classify_image_rgb(first_rgb)
        tv_count = int(np.max(tv_counts)) if tv_counts else 0
        avg_conf = float(np.mean([c for c in confs if c > 0])) if confs else 0.0

        save_log("video", in_name, tv_count, avg_conf, processing_ms, cls_top1, cls_top5, out_name)

        return render_template(
            "index.html",
            result_ready=True,
            input_filename=in_name,
            output_filename=out_name,
            tv_count=tv_count,
            avg_conf=avg_conf,
            processing_ms=processing_ms,
            cls_top1=cls_top1,
            cls_top5=cls_top5,
            is_video=True
        )

    except Exception as e:
        flash(f"Ошибка обработки: {e}")
        return redirect(url_for("index"))


@app.route("/outputs/<path:filename>")
def outputs(filename):
    return send_file(os.path.join(OUTPUT_DIR, filename), as_attachment=False)


@app.route("/history")
def history():
    db = SessionLocal()
    try:
        rows = db.query(RequestLog).order_by(RequestLog.id.desc()).limit(200).all()
        items = []
        for r in rows:
            items.append({
                "id": r.id,
                "created_at": r.created_at,
                "input_type": type_to_ru(r.input_type),
                "input_filename": r.input_filename,
                "tv_count": r.tv_count,
                "avg_conf": r.avg_conf,
                "processing_ms": r.processing_ms,
                "cls_top1": r.cls_top1,
                "output_filename": r.output_filename,
            })
        return render_template("history.html", items=items)
    finally:
        db.close()


@app.route("/report.xlsx")
def report_xlsx():
    db = SessionLocal()
    try:
        rows = db.query(RequestLog).order_by(RequestLog.id.desc()).all()

        wb = Workbook()
        ws = wb.active
        ws.title = "Отчёт"

        ws.append([
            "№",
            "Дата и время (UTC)",
            "Тип источника",
            "Имя файла",
            "Количество телевизоров",
            "Средняя уверенность",
            "Время обработки, мс",
            "Класс (top-1)",
            "Файл результата"
        ])

        for r in rows:
            ws.append([
                r.id,
                r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                type_to_ru(r.input_type),
                r.input_filename,
                r.tv_count,
                round(r.avg_conf, 4),
                r.processing_ms,
                r.cls_top1,
                r.output_filename
            ])

        bio = io.BytesIO()
        wb.save(bio)
        bio.seek(0)
        return send_file(bio, as_attachment=True, download_name="отчет.xlsx")
    finally:
        db.close()


@app.route("/report.pdf")
def report_pdf():
    """
    PDF report in ENGLISH (no Cyrillic -> no black squares in ReportLab default fonts).
    """
    db = SessionLocal()
    try:
        rows = db.query(RequestLog).order_by(RequestLog.id.desc()).all()

        bio = io.BytesIO()
        c = canvas.Canvas(bio, pagesize=A4)
        w, h = A4

        c.setFont("Helvetica-Bold", 14)
        c.drawString(40, h - 50, "Report")

        c.setFont("Helvetica", 10)
        c.drawString(40, h - 70, f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
        c.drawString(40, h - 85, f"Total requests: {len(rows)}")

        y = h - 120
        c.setFont("Helvetica-Bold", 9)
        c.drawString(40, y, "Last 30 requests:")
        y -= 14

        c.setFont("Helvetica", 8)
        for r in rows[:30]:
            line = (
                f"#{r.id} {r.created_at.strftime('%Y-%m-%d %H:%M:%S')} "
                f"type={r.input_type} objects={r.tv_count} conf={r.avg_conf:.2f} ms={r.processing_ms}"
            )
            c.drawString(40, y, line[:140])
            y -= 11
            if y < 60:
                c.showPage()
                y = h - 50
                c.setFont("Helvetica", 8)

        c.save()
        bio.seek(0)
        return send_file(bio, as_attachment=True, download_name="report.pdf")
    finally:
        db.close()


if __name__ == "__main__":
    app.run(debug=True)
