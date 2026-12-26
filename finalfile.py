import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt

VIDEO = "video.mp4"
START, END = 175, 222                      
WIN, LEVELS, ITERS = 11, 3, 10
MIN_EIG = 2.0                             
FB_MAX = 1.0                              
BOXES = {"Sasuke": (125, 265, 175, 305), "Naruto": (675, 265, 725, 305)}
COLORS = {"Sasuke": (0, 255, 0), "Naruto": (0, 0, 255)}
PCOL = {"Sasuke": "g", "Naruto": "r"}

def compute(img):
    Ix, Iy = np.zeros_like(img), np.zeros_like(img)
    Ix[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2
    Iy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
    return Ix, Iy

def window(img, x, y):
    return cv2.getRectSubPix(img, (WIN, WIN), (float(x), float(y)))

def pyramid(gray):
    p = [cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)]
    for _ in range(LEVELS - 1):
        p.append(cv2.pyrDown(p[-1]))
    return p

def lk(P0, P1, pts, guess=(0.0, 0.0)):
    grads = [compute(im) for im in P0]
    out, good = pts.copy(), np.zeros(len(pts), bool)
    for k, p in enumerate(pts):
        g = np.array(guess, float) / 2 ** (LEVELS - 1)
        for L in range(LEVELS - 1, -1, -1):
            c = p / 2 ** L
            ix = window(grads[L][0], *c).ravel()
            iy = window(grads[L][1], *c).ravel()
            tmpl = window(P0[L], *c)
            A = np.stack([ix, iy], axis=1)
            ATA = A.T @ A
            v = np.zeros(2)
            ok = np.linalg.eigvalsh(ATA)[0] / WIN ** 2 > MIN_EIG
            if ok:
                for _ in range(ITERS):
                    it = (window(P1[L], *(c + g + v)) - tmpl).ravel()
                    d = np.linalg.solve(ATA, -(A.T @ it))
                    v += d
                    if np.linalg.norm(d) < 0.03:
                        break
            g = g + v
            if L:
                g *= 2
        out[k], good[k] = p + g, ok
    return out, good

def track(P0, P1, pts, guess=(0.0, 0.0)):
    p1, a = lk(P0, P1, pts, guess)
    back, b = lk(P1, P0, p1, -np.array(guess))
    return p1, a & b & (np.linalg.norm(back - pts, axis=1) < FB_MAX)

def features(gray, mask, n, dist):
    p = cv2.goodFeaturesToTrack(gray, n, 0.01, dist, mask=mask)
    return np.empty((0, 2)) if p is None else p.reshape(-1, 2).astype(float)

def blob(frame, name, near):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lo, hi = ((95, 25, 0), (150, 225, 85)) if name == "Sasuke" else ((2, 30, 70), (22, 255, 255))
    m = cv2.inRange(hsv, lo, hi)
    keep = np.zeros_like(m)
    x, y = int(near[0]), int(near[1])
    keep[250:345, max(x - 75, 80):min(x + 75, 770)] = 255
    m &= keep
    ys, xs = np.nonzero(m)
    return m, (np.array([xs.mean(), ys.mean()]) if len(xs) >= 8 else None)

def similarity(src, dst):
    keep = np.ones(len(src), bool)
    for _ in range(4):
        x, y = src[keep].T
        one, zero = np.ones_like(x), np.zeros_like(x)
        A = np.vstack([np.stack([x, -y, one, zero], 1), np.stack([y, x, zero, one], 1)])
        b = np.concatenate([dst[keep, 0], dst[keep, 1]])
        a, s, tx, ty = np.linalg.lstsq(A, b, rcond=None)[0]
        M = np.array([[a, -s, tx], [s, a, ty], [0, 0, 1]])
        err = np.linalg.norm(apply(M, src) - dst, axis=1)
        keep = err < max(0.5, 2.5 * np.median(err))
    return M

def apply(M, pts):
    return pts @ M[:2, :2].T + M[:2, 2]

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise RuntimeError("could not open video")
cap.set(cv2.CAP_PROP_POS_FRAMES, START)
ok, frame = cap.read()
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
P0 = pyramid(gray)
H, W = gray.shape
writer = cv2.VideoWriter("tracked.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 12, (W, H))

T = np.eye(3)                              
pos, last_c, traj = {}, {}, {}
used = {n: 0 for n in BOXES}
for n, (x1, y1, x2, y2) in BOXES.items():
    start_xy = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    c = blob(frame, n, start_xy)[1]
    pos[n] = last_c[n] = start_xy if c is None else c
    traj[n] = [(START, *pos[n])]
prev = frame

for f in range(START + 1, END + 1):
    ok, nxt = cap.read()
    if not ok:
        break
    gnext = cv2.cvtColor(nxt, cv2.COLOR_BGR2GRAY)
    P1 = pyramid(gnext)
    mask = np.zeros_like(gray)
    mask[190:290, 60:790] = 255
    for c in pos.values():
        cv2.circle(mask, (int(c[0]), int(c[1])), 45, 0, -1)
    bg = features(gray, mask, 120, 8)
    bg1, good = track(P0, P1, bg)
    M = similarity(bg[good], bg1[good])   
    T = T @ np.linalg.inv(M)

    vis = nxt.copy()
    for name in BOXES:
        old = pos[name]
        m0, c0 = blob(prev, name, old)
        m1, c1 = blob(nxt, name, old)
        guess = c1 - c0 if c0 is not None and c1 is not None else np.zeros(2)
        p = features(gray, cv2.dilate(m0, np.ones((11, 11), np.uint8)), 30, 2)
        sel = np.zeros(len(p), bool)
        if len(p):
            p1, good = track(P0, P1, p, guess)
            sel = good
        if sel.sum() >= 3:
            flow = np.median(p1[sel] - p[sel], axis=0)       
            used[name] += 1
            for q0, q1 in zip(p[sel], p1[sel]):
                d = q1 - apply(M, q0[None])[0]               
                cv2.arrowedLine(vis, tuple(map(int, q1)), tuple(map(int, q1 + 3 * d)),
                                COLORS[name], 1, tipLength=0.3)
        else:
            flow = guess                                     
        pos[name] = old + flow
        if c1 is not None:
            pos[name] += 0.3 * (c1 - pos[name])              
            traj[name].append((f, *apply(T, pos[name][None])[0]))
        cv2.circle(vis, tuple(map(int, pos[name])), 3, COLORS[name], -1)
    writer.write(vis)
    if f == END:
        last_frame, T_end = nxt.copy(), T.copy()
        for n in BOXES:
            print(n, "final image position", pos[n].astype(int))
    prev, gray, P0 = nxt, gnext, P1
writer.release()
cap.release()


fits = {}
for name, pts in traj.items():
    a = np.array(pts)
    traj[name] = a
    t = a[:, 0]
    keep = np.ones(len(t), bool)
    for _ in range(3):
        cx = np.polyfit(t[keep], a[keep, 1], 1)
        cy = np.polyfit(t[keep], a[keep, 2], 1)
        err = np.hypot(np.polyval(cx, t) - a[:, 1], np.polyval(cy, t) - a[:, 2])
        keep = err < max(6, 2.5 * np.median(err))
    fits[name] = (cx, cy)
    np.save(name + ".npy", a)
    print(f"{name}: measured on {used[name]}/{END-START} frames, "
          f"fit error {np.median(err):.1f} px, velocity ({cx[0]:.2f}, {cy[0]:.2f}) px/frame")

(sx, sy), (nx, ny) = fits["Sasuke"], fits["Naruto"]
dp = np.array([sx[1] - nx[1], sy[1] - ny[1]])
dv = np.array([sx[0] - nx[0], sy[0] - ny[0]])
t_hit = -(dp @ dv) / (dv @ dv)             
if t_hit < END:
    print("WARNING: subjects are not approaching each other")
ps = np.array([np.polyval(sx, t_hit), np.polyval(sy, t_hit)])
pn = np.array([np.polyval(nx, t_hit), np.polyval(ny, t_hit)])
hit, gap = (ps + pn) / 2, np.linalg.norm(ps - pn)
print(f"closest approach: frame {t_hit:.1f}, gap {gap:.1f} px, point ({hit[0]:.0f}, {hit[1]:.0f})")

q = apply(np.linalg.inv(T_end), hit[None])[0]
cv2.drawMarker(last_frame, tuple(map(int, q)), (0, 255, 255), cv2.MARKER_STAR, 24, 2)
cv2.imwrite("collision_frame.png", last_frame)

def plot(names, path):
    plt.figure(figsize=(11, 3.5))
    for n in names:
        a = traj[n]
        t = np.linspace(START, t_hit, 100)
        plt.plot(a[:, 1], a[:, 2], PCOL[n] + ".", label=n)
        plt.plot(np.polyval(fits[n][0], t), np.polyval(fits[n][1], t), PCOL[n] + "-")
    plt.plot(*hit, "k*", ms=14, label="predicted collision")
    plt.xlabel("x (px, camera-compensated)"); plt.ylabel("y (px)")
    plt.xlim(80, 780); plt.ylim(330, 180)
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()

plot(["Sasuke"], "traj_sasuke.png")
plot(["Naruto"], "traj_naruto.png")
plot(["Sasuke", "Naruto"], "traj_both.png")

def second_shot(first_video="tracked.mp4", out_path="tracked_full.mp4"):
    frames = []
    cap = cv2.VideoCapture(VIDEO)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 12, (W, H))
    first = cv2.VideoCapture(first_video)         
    while True:
        ok, f = first.read()
        if not ok:
            break
        out.write(f)
    global WIN, LEVELS, FB_MAX
    WIN, LEVELS, FB_MAX = 21, 5, 2.0               
    ref, arrows = 223, []                          
    for i in range(223, len(frames)):
        a = cv2.cvtColor(frames[ref], cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        vis = frames[i].copy()
        mask = np.zeros_like(a)
        mask[60:330, 75:775] = 255                 
        p = features(a, mask, 250, 5)
        new_pose = i > 223 and np.abs(b.astype(float) - a).mean() > 6   
        if new_pose and len(p):
            p1, good = track(pyramid(a), pyramid(b), p)
            if good.sum() >= 10:
                M = similarity(p[good], p1[good])  
                d = p1 - apply(M, p)
                size = np.linalg.norm(d, axis=1)
                sel = good & (size > 1.5) & (size < 100)
                arrows = list(zip(p1[sel], d[sel]))
                print(i, "moving points:", int(sel.sum()))
            ref = i
        for q1, dq in arrows:                      
            col = COLORS["Sasuke"] if q1[0] < W / 2 else COLORS["Naruto"]
            cv2.arrowedLine(vis, tuple(map(int, q1 - dq)), tuple(map(int, q1)),
                            col, 2, tipLength=0.3)
        out.write(vis)
    out.release()

second_shot()
