#!/usr/bin/env python3
"""
thumbnailer.py
Simple automated YouTube-style thumbnail generator.

Usage:
    python thumbnailer.py --input_videos ./videos/ --output ./out/ --samples_per_video 30

Produces:
 - thumbnails (16:9, 1:1, 9:16)
 - comparison images (original frame vs generated thumbnail)
 - metadata JSON
"""

import os
import cv2
import math
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
from tqdm import tqdm
from sklearn.cluster import KMeans
from skimage import color, filters
from datetime import datetime

# Try to import ultralytics YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

# ---------------------------
# Utils
# ---------------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def sample_frames(video_path, max_samples=30, method='uniform'):
    """Return list of (frame_index, timestamp_s, frame_bgr)"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Can't open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    samples = []
    if method == 'uniform':
        indices = np.linspace(0, frame_count-1, max(1, max_samples)).astype(int)
    else:
        indices = np.linspace(0, frame_count-1, max(1, max_samples)).astype(int)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        ts = idx / fps
        samples.append((int(idx), ts, frame.copy()))
    cap.release()
    return samples

def sharpness_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def brightness_score(gray):
    return float(np.mean(gray)) / 255.0

def dominant_colors_pil(pil_img, k=3):
    arr = np.asarray(pil_img.convert('RGB')).reshape(-1, 3) / 255.0
    clf = KMeans(n_clusters=k)
    labels = clf.fit_predict(arr)
    centers = clf.cluster_centers_
    counts = np.bincount(labels)
    # return sorted by frequency
    order = np.argsort(-counts)
    return [tuple((centers[i]*255).astype(int)) for i in order]

# ---------------------------
# Detector wrapper
# ---------------------------
class Detector:
    def __init__(self, device='cpu', model_name='yolov8n.pt'):
        self.device = device
        self.model = None
        if YOLO_AVAILABLE:
            try:
                # load a small yolov8 or local weights; ultralytics handles download if needed
                self.model = YOLO(model_name)
            except Exception as e:
                print("YOLO load failed:", e)
                self.model = None
        else:
            print("Ultralytics YOLO not available. Object detection disabled.")

    def predict(self, frame_bgr):
        """Return list of detections: dicts with keys ['xyxy', 'conf', 'cls', 'name']"""
        if self.model is None:
            return []
        # model expects RGB
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.model.predict(img, imgsz=640, device=self.device, verbose=False)
        out = []
        # results is list
        r = results[0]
        if hasattr(r, 'boxes'):
            boxes = r.boxes
            for b in boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().numpy())
                cls = int(b.cls[0].cpu().numpy())
                name = self.model.names.get(cls, str(cls)) if hasattr(self.model, 'names') else str(cls)
                out.append({'xyxy': xyxy, 'conf': conf, 'cls': cls, 'name': name})
        return out

# ---------------------------
# Face detection (OpenCV cascade fallback)
# ---------------------------
_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
def detect_faces_gray(gray):
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    # convert to xyxy
    return [{'xyxy': [int(x), int(y), int(x+w), int(y+h)], 'conf': 1.0, 'name': 'face'} for (x,y,w,h) in faces]

# ---------------------------
# Crop + overlay + filters
# ---------------------------
def auto_crop_focus(frame_pil, focus_boxes, target_ratio=(16,9), pad=1.2):
    """Given PIL image and list of focus_boxes (xyxy), compute crop that centers focus"""
    w, h = frame_pil.size
    # if no boxes, center crop with rule-of-thirds bias
    if not focus_boxes:
        target_w = w
        target_h = int(w * target_ratio[1]/target_ratio[0])
        if target_h > h:
            target_h = h
            target_w = int(h * target_ratio[0]/target_ratio[1])
        left = max(0, (w - target_w)//2)
        top = max(0, (h - target_h)//2)
        return frame_pil.crop((left, top, left+target_w, top+target_h))
    # combine boxes
    xs = []
    ys = []
    x2 = []
    y2 = []
    for b in focus_boxes:
        x1,y1,x22,y22 = b
        xs.append(x1); ys.append(y1); x2.append(x22); y2.append(y22)
    cx = (min(xs)+max(x2))/2
    cy = (min(ys)+max(y2))/2
    # pick crop size to include pad*max(box_width/height) while respecting ratio
    box_w = max(x2) - min(xs)
    box_h = max(y2) - min(ys)
    box_w *= pad
    box_h *= pad
    # desired aspect ratio width/height
    ar = target_ratio[0]/target_ratio[1]
    # choose crop height based on box size and aspect ratio
    crop_w = max(box_w, box_h * ar)
    crop_h = max(box_h, box_w / ar)
    # ensure within image bounds
    crop_w = min(crop_w, w)
    crop_h = min(crop_h, h)
    left = int(max(0, min(w - crop_w, cx - crop_w/2)))
    top = int(max(0, min(h - crop_h, cy - crop_h/2)))
    return frame_pil.crop((left, top, int(left+crop_w), int(top+crop_h)))

def apply_filters(pil_img, enhance_contrast=1.1, sharpen=True):
    img = pil_img.copy()
    if enhance_contrast != 1.0:
        img = ImageOps.autocontrast(img, cutoff=0)
    if sharpen:
        img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
    # gentle vibrance (by increasing saturation in HSV)
    arr = np.array(img.convert('RGB')).astype(np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:,:,1] = np.clip(hsv[:,:,1]*1.05, 0, 255)
    arr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return Image.fromarray(arr)

# --- NEW multiline helper and draw_text (compatible with all Pillow versions) ---
def multiline_text_size(text, font):
    """
    Return (width, height) for multiline text using given font.
    Compatible with Pillow versions that lack getsize_multiline.
    """
    lines = text.splitlines() if text else [""]
    max_w = 0
    total_h = 0
    for line in lines:
        if not line:
            # estimate height from font metrics for empty line
            try:
                bbox = font.getbbox("Ay")
                h = bbox[3] - bbox[1]
                w = 0
            except Exception:
                w, h = font.getsize("Ay")
        else:
            try:
                bbox = font.getbbox(line)
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
            except Exception:
                w, h = font.getsize(line)
        max_w = max(max_w, w)
        total_h += h
    return (max_w, total_h)

def draw_text(pil_img, title, subtitle=None, safe_margin=0.05):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    # load font (use default if not available)
    try:
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        title_font = ImageFont.truetype(font_path, size=int(H*0.12))
        sub_font = ImageFont.truetype(font_path, size=int(H*0.06))
    except Exception:
        title_font = ImageFont.load_default()
        sub_font = ImageFont.load_default()
    # calculate positions: bottom-left
    margin = int(W*safe_margin)
    text_x = margin
    # compute title size (multi-line safe)
    title_w, title_h = multiline_text_size(title, title_font)
    if subtitle:
        sub_w, sub_h = multiline_text_size(subtitle, sub_font)
    else:
        sub_w, sub_h = (0, 0)
    total_h = title_h + (sub_h if subtitle else 0) + margin//2
    rect_top = H - total_h - margin
    rect = (0, rect_top, W, H)
    overlay = Image.new('RGBA', img.size, (0,0,0,0))
    ovdraw = ImageDraw.Draw(overlay)
    ovdraw.rectangle(rect, fill=(0,0,0,150))
    img = Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')
    draw = ImageDraw.Draw(img)
    # outline function
    def text_with_outline(x,y,text,font,outline=2):
        for dx in range(-outline, outline+1):
            for dy in range(-outline, outline+1):
                if dx==0 and dy==0: continue
                draw.text((x+dx, y+dy), text, font=font, fill=(0,0,0))
        draw.text((x,y), text, font=font, fill=(255,255,255))
    # draw title (supports multiline)
    text_y = rect_top + margin//4
    # draw each line of title
    for line in title.splitlines():
        text_with_outline(text_x, text_y, line, title_font, outline=2)
        # advance by line height
        try:
            bbox = title_font.getbbox(line)
            line_h = bbox[3] - bbox[1]
        except Exception:
            _, line_h = title_font.getsize(line)
        text_y += line_h
    if subtitle:
        # small gap before subtitle
        text_y += 6
        for line in subtitle.splitlines():
            text_with_outline(text_x, text_y, line, sub_font, outline=1)
            try:
                bbox = sub_font.getbbox(line)
                line_h = bbox[3] - bbox[1]
            except Exception:
                _, line_h = sub_font.getsize(line)
            text_y += line_h
    return img

# ---------------------------
# Scoring
# ---------------------------
def score_frame(frame_bgr, detections, faces):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    s_sharp = sharpness_score(gray)
    s_bright = brightness_score(gray)
    s_face = len(faces)
    s_obj = len(detections)
    # simple normalized score
    s = (min(s_sharp, 2000)/2000)*0.4 + s_face*0.3/(1+ s_face) + min(1.0, s_obj*0.15) + (0.5*s_bright)
    return float(s), {'sharp': s_sharp, 'bright': s_bright, 'faces': s_face, 'objects': s_obj}

# ---------------------------
# Main pipeline
# ---------------------------
def process_video(video_path, out_dir, detector=None, samples_per_video=30, title_text=None):
    ensure_dir(out_dir)
    base = os.path.splitext(os.path.basename(video_path))[0]
    frames = sample_frames(video_path, max_samples=samples_per_video)
    results = []
    for idx, ts, frame in tqdm(frames, desc=f"Frames {base}"):
        # detect faces and objects
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces_gray(gray)
        objs = detector.predict(frame) if detector else []
        score_val, metrics = score_frame(frame, objs, faces)
        results.append({'frame_idx': idx, 'ts': ts, 'frame': frame, 'score': score_val, 'metrics': metrics, 'faces': faces, 'objects': objs})
    # pick top N frames
    results_sorted = sorted(results, key=lambda r: r['score'], reverse=True)
    selected = results_sorted[:5]  # top 5 candidates
    outputs = []
    for i, r in enumerate(selected):
        frame = r['frame']
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # choose focus boxes: faces first else highest-confidence object
        focus_boxes = []
        if r['faces']:
            focus_boxes = [f['xyxy'] for f in r['faces']]
        elif r['objects']:
            # top 1 object by conf
            best = max(r['objects'], key=lambda o: o['conf'])
            focus_boxes = [best['xyxy']]
        # produce multiple aspect ratios
        for ar in [(16,9),(1,1),(9,16)]:
            crop = auto_crop_focus(pil, focus_boxes, target_ratio=ar)
            filtered = apply_filters(crop)
            # overlay text
            safe_title = title_text or os.path.basename(video_path)
            thumb = draw_text(filtered, title=safe_title, subtitle=f"ts {int(r['ts'])}s")
            # resize to recommended YouTube thumbnail size 1280x720 for 16:9
            if ar == (16,9):
                thumb = thumb.resize((1280, 720), Image.LANCZOS)
            elif ar == (1,1):
                thumb = thumb.resize((800, 800), Image.LANCZOS)
            elif ar == (9,16):
                thumb = thumb.resize((720, 1280), Image.LANCZOS)
            # save
            out_name = f"{base}_cand{i}_ar{ar[0]}x{ar[1]}.jpg"
            out_path = os.path.join(out_dir, out_name)
            thumb.save(out_path, quality=92)
            # comparison image: original frame crop vs thumbnail
            orig_crop = crop.resize(thumb.size, Image.LANCZOS)
            comp = Image.new('RGB', (thumb.width*2, thumb.height))
            comp.paste(orig_crop, (0,0))
            comp.paste(thumb, (thumb.width,0))
            comp_path = os.path.join(out_dir, f"{base}_cand{i}_comp_ar{ar[0]}x{ar[1]}.jpg")
            comp.save(comp_path, quality=90)
            outputs.append({'thumb': out_path, 'comp': comp_path, 'score': r['score'], 'metrics': r['metrics']})
    # save metadata
    meta_path = os.path.join(out_dir, f"{base}_meta.json")
    with open(meta_path, 'w') as f:
        json.dump({'video': video_path, 'generated': [o for o in outputs], 'timestamp': datetime.utcnow().isoformat()}, f, indent=2)
    return outputs

# ---------------------------
# CLI
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_videos', required=True, help='Folder or video file')
    ap.add_argument('--output', required=True, help='Output folder')
    ap.add_argument('--samples_per_video', type=int, default=30)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--model', default='yolov8n.pt', help='YOLO model name or path')
    ap.add_argument('--title', default=None)
    args = ap.parse_args()

    inp = args.input_videos
    if os.path.isdir(inp):
        videos = [os.path.join(inp, f) for f in os.listdir(inp) if f.lower().endswith(('.mp4','.mov','.mkv','.avi'))]
    else:
        videos = [inp]
    ensure_dir(args.output)
    detector = Detector(device=args.device, model_name=args.model) if YOLO_AVAILABLE else None
    for v in videos:
        out_dir = os.path.join(args.output, os.path.splitext(os.path.basename(v))[0])
        ensure_dir(out_dir)
        print(f"Processing {v} -> {out_dir}")
        process_video(v, out_dir, detector=detector, samples_per_video=args.samples_per_video, title_text=args.title)

if __name__ == '__main__':
    main()
