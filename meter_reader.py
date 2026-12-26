import cv2, numpy as np
import ai_edge_litert.interpreter as litert

DIGITS = {(1, 1, 1, 1, 1, 1, 0): 0, (0, 1, 1, 0, 0, 0, 0): 1, (1, 1, 0, 1, 1, 0, 1): 2, (1, 1, 1, 1, 0, 0, 1): 3, (0, 1, 1, 0, 0, 1, 1): 4, (1, 0, 1, 1, 0, 1, 1): 5, (1, 0, 1, 1, 1, 1, 1): 6, (1, 1, 1, 0, 0, 0, 0): 7, (1, 1, 1, 1, 1, 1, 1): 8, (1, 1, 1, 1, 0, 1, 1): 9, (0, 0, 0, 0, 0, 0, 0): '_', (0, 0, 0, 0, 0, 0, 1): '-', (0, 1, 1, 1, 1, 1, 0): 'U', (1, 1, 1, 0, 1, 1, 1): 'A'}
BARS = {'a': (0.5, 0.08), 'b': (0.88, 0.28), 'c': (0.88, 0.72), 'd': (0.5, 0.92), 'e': (0.12, 0.72), 'f': (0.18, 0.28), 'g': (0.5, 0.5)}
THRESH = 190
MODEL = '/content/drive/MyDrive/yolo_runs/meter_100_2/weights/best_int8.tflite'
interp = litert.Interpreter(model_path=MODEL)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]

def letterbox(img, size=640):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)   
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, scale, left, top


def decode(pred, scale, left, top, conf=0.25, iou=0.45):
    cls_scores = pred[4:]
    cls_id = cls_scores.argmax(axis=0)
    score = cls_scores.max(axis=0)
    keep = score > conf
    b = pred[:4, keep].T * 640
    s, c = score[keep], cls_id[keep]
    x1 = (b[:, 0] - b[:, 2]/2 - left) / scale
    y1 = (b[:, 1] - b[:, 3]/2 - top) / scale
    x2 = (b[:, 0] + b[:, 2]/2 - left) / scale
    y2 = (b[:, 1] + b[:, 3]/2 - top) / scale
    boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)   
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), s.tolist(), conf, iou)
    return [(int(c[i]), float(s[i]), *boxes[i]) for i in np.array(idx).flatten()]


def patterns(gray, slots):
    h, w = gray.shape
    out = []
    for (x1, y1, x2, y2) in slots:
        crop = gray[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
        out.append(tuple(read_digit(crop)[1]))
    return out


def dets_to_rows(dets, img_w, img_h):
    rows = []
    for c, s, x, y, w, h in dets:
        rows.append([float(c), (x + w/2)/img_w, (y + h/2)/img_h, w/img_w, h/img_h])
    return rows


def build_slots(rows):
  chars = [r for r in rows if r[0]!=10]
  wide=[r for r in chars if r[0] not in (1,14)]
  if len(chars)==3:
    edges3=sorted(r[1]+r[3]/2 for r in chars)
    if wide:
      W=sorted(r[3] for r in wide)[len(wide)//2]
      yc=sum(r[2] for r in wide)/len(wide)
      H=sum(r[4] for r in wide)/len(wide)
    else:
      W=(edges3[2]-edges3[0])/2/1.3
      yc=sum(r[2] for r in chars)/3
      H=max(r[4] for r in chars)
    return [(re-W,yc-H/2,re,yc+H/2)for re in edges3]
  if not wide:
    return None
  widths=sorted(r[3] for r in wide)
  W=widths[len(widths)//2]
  edges=sorted(r[1]+r[3]/2 for r in wide)
  g= edges[-1]-edges[0]
  n= round(g / (1.3*W))
  spacing=g/n if n>=1 else 1.3*W
  anchor=max(r[1] +r[3]/2 for r in chars)
  yc= sum(r[2] for r in wide)/len(wide)
  H= sum(r[4] for r in wide)/len(wide)
  return [(re-W, yc-H/2,re,yc+H/2) for re in (anchor -2*spacing,anchor-spacing,anchor)]


def read_digit(gray_crop, r=3):
    ch, cw = gray_crop.shape[:2]
    pattern = []
    for name in 'abcdefg':
        fx, fy = BARS[name]
        px, py = int(fx*cw), int(fy*ch)
        patch = gray_crop[max(py-r, 0):min(py+r+1, ch), max(px-r, 0):min(px+r+1, cw)]
        pattern.append(1 if patch.size and patch.mean() > THRESH else 0)
    return DIGITS.get(tuple(pattern)), pattern


def dot_lit(gray, slot, thresh=100):
    h, w = gray.shape
    x1, y1, x2, y2 = slot
    W_s, H_s = x2 - x1, y2 - y1
    c0, c1 = int((x2 + 0.04*W_s)*w), int((x2 + 0.16*W_s)*w)
    r0, r1 = int((y1 + 0.80*H_s)*h), int((y1 + 1.05*H_s)*h)
    patch = gray[r0:r1, c0:c1]
    return int((patch > 200).sum()) > thresh


def readframe(gray,slots):
  h,w=gray.shape
  out=""
  for (x1,y1,x2,y2) in slots:
    crop=gray[int(y1*h):int(y2*h),int(x1*w):int(x2*w)]
    digit,pattern=read_digit(crop)
    out+=str(digit) if digit is not None else "?"
    if dot_lit(gray, (x1,y1,x2,y2),thresh=100):
      out+="."
  return out


def count_bright(gray, slot):
    h, w = gray.shape
    x1, y1, x2, y2 = slot
    region = gray[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
    return int((region > 200).sum())


def max_bars(gray, slots):
    h, w = gray.shape
    best = 0
    for (x1, y1, x2, y2) in slots:
        crop = gray[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
        _, pattern = read_digit(crop)
        best = max(best, sum(pattern))
    return best


def lock_ok(gray, slots, min_bars=2):
    return max_bars(gray, slots) >= min_bars


def slots_match(old, new, tol=0.02):
    for a, b in zip(old, new):
        for i in range(4):
            if abs(a[i] - b[i]) > tol:
                return False
    return True


def run_yolo(frame):
    canvas, scale, left, top = letterbox(frame)
    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    interp.set_tensor(inp['index'], x)
    interp.invoke()
    pred = interp.get_tensor(out['index'])[0]
    return decode(pred, scale, left, top)


def lock_on(frame):
    h, w = frame.shape[:2]
    rows = dets_to_rows(run_yolo(frame), w, h)
    if not rows:
        return None
    s = build_slots(rows)
    if s is None:
        return None
    return [tuple(float(v) for v in sl) for sl in s]


def run_pipeline(frames, N=3, recheck_every=60):
    slots, ref, bad = None, None, 0
    yolo_calls, readings = 0, []
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if slots is None:                         
            slots = lock_on(frame); yolo_calls += 1
            ref = patterns(gray, slots) if slots else None
            readings.append(None)
            continue

        cur = patterns(gray, slots)
        same = sum(a == b for a, b in zip(ref, cur))
        if same >= 2:                             
            bad = 0
            readings.append(readframe(gray, slots))
        else:                                     
            bad += 1
            readings.append(None)
            if bad >= N:
                new = lock_on(frame); yolo_calls += 1
                if new is not None and slots_match(slots, new):
                    ref = cur                     
                else:
                    slots, ref = new, (patterns(gray, new) if new else None)
                bad = 0

        if slots is not None and i % recheck_every == 0:
            new = lock_on(frame); yolo_calls += 1
            if new is not None and not slots_match(slots, new):
                slots, ref = new, patterns(gray, new)
    return readings, yolo_calls
