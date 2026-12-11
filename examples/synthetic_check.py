"""Repeatable check of main.py on rendered checkerboard images.

The script renders 640 x 480 views of the default board (7 x 7 inner corners,
25 mm squares) through a camera with known intrinsics and lens distortion. It
then runs CameraCalibrator from main.py, unchanged, and compares the result with
the known camera:

1. calibrate_from_directory() on 12 tilted views plus one blank image;
2. reprojection error on the 12 fitted views and on 4 held-out views;
3. how far the fitted correction moves held-out corners toward their ideal,
   distortion-free positions;
4. NPZ and JSON outputs reloaded through load_parameters();
5. the live-capture, interactive-correction and reprojection modes, with the
   camera and the display windows replaced by stand-ins;
6. corner refinement on three strongly tilted views with main.py's window and
   with the fixed 23 x 23 pixel window the code used until December 2026.

It prints a summary, writes summary.json and saves the figures used in the
README. Every image is synthetic, so the results check the code, not the
accuracy of a physical camera.

Usage, from the repository root:
    python examples/synthetic_check.py [--out synthetic_output]
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from main import CameraCalibrator  # noqa: E402  (the calibration code, unchanged)

W, H = 640, 480
K_TRUE = np.array([[540.0, 0.0, 316.0], [0.0, 525.0, 242.0], [0.0, 0.0, 1.0]])
D_TRUE = np.array([-0.18, 0.045, 0.0012, -0.0009, 0.0])  # k1, k2, p1, p2, k3
SQUARE = 25.0      # mm, main.py's default square size
INNER = 7          # inner corners per side, main.py's default
SUPER = 3          # samples per pixel along each axis
NOISE = 0.8        # standard deviation of the pixel noise, gray levels
DARK, LIGHT = 30.0, 220.0
CENTER = np.array([75.0, 75.0, 0.0])  # middle of the inner-corner grid, mm

# Board poses: rotation about x, y, z in degrees and position of the board
# center in camera coordinates in mm.
TRAIN = [(-28, 18, 5, -70, -45, 420), (25, -22, -8, 60, 40, 430), (-15, -30, 12, 80, -50, 450),
         (30, 25, -4, -75, 50, 440), (0, 35, 0, -20, 0, 400), (35, 0, 6, 0, -30, 410),
         (-35, -10, -10, 10, 45, 430), (12, -38, 3, 90, 10, 460), (-20, 28, 15, -95, 20, 470),
         (22, 12, -15, 30, -70, 455), (-8, -20, 20, -40, 75, 445), (18, -12, 25, 105, -60, 480)]
HELD_OUT = [(-24, -16, 8, 50, -35, 435), (16, 30, -12, -60, 25, 425),
            (-30, 8, -6, -10, 60, 450), (26, -26, 10, 70, 55, 465)]
TILTED = [(62, 4, 0, 0, 0, 330), (65, -6, 3, 10, -5, 320), (68, 0, -4, -10, 5, 310)]


def pose(rx, ry, rz, tx, ty, tz):
    """Rotation matrix and board-origin translation for a pose given about the board center."""
    rot = [cv2.Rodrigues(np.radians([a if k == i else 0.0 for k in range(3)]).reshape(3, 1))[0]
           for i, a in enumerate((rx, ry, rz))]
    R = rot[2] @ rot[1] @ rot[0]
    t0 = np.array([tx, ty, tz], float) - R @ CENTER
    return R, t0


def render(R, t0, rng, unbounded=False):
    """Render a view through the distorted camera with SUPER x SUPER samples per pixel."""
    offs = (np.arange(SUPER) + 0.5) / SUPER - 0.5
    xs = (np.arange(W)[:, None] + offs[None, :]).ravel()
    ys = (np.arange(H)[:, None] + offs[None, :]).ravel()
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], 1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K_TRUE, D_TRUE).reshape(-1, 2)
    hom = np.linalg.inv(np.column_stack([R[:, 0], R[:, 1], t0]))
    q = hom @ np.vstack([und.T, np.ones(len(und))])
    X, Y = q[0] / q[2], q[1] / q[2]
    i, j = np.floor(X / SQUARE), np.floor(Y / SQUARE)
    inside = (q[2] > 0) & (unbounded | ((i >= -1) & (i <= INNER - 1) & (j >= -1) & (j <= INNER - 1)))
    value = np.where(inside & ((i + j) % 2 == 0), DARK, LIGHT)
    img = value.reshape(H, SUPER, W, SUPER).mean(axis=(1, 3))
    img = img + rng.normal(0.0, NOISE, img.shape)
    gray = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def objp():
    p = np.zeros((INNER * INNER, 3), np.float32)
    p[:, :2] = np.mgrid[0:INNER, 0:INNER].T.reshape(-1, 2) * SQUARE
    return p


def detect(img, cal, win=None):
    """Detection and refinement as main.py does them; win=(11, 11) forces the original fixed window."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, (INNER, INNER), None)
    if not found:
        return None, None
    window = cal._refine_window(corners)
    if win is None:
        return cal._refine_corners(gray, corners), window
    return cv2.cornerSubPix(gray, corners, win, (-1, -1), cal.criteria), win


def align(obs, truth):
    """Reorder detected corners to the board's corner order.

    A square 7 x 7 grid can be detected starting from any corner, so the order
    that matches the known positions best is chosen among the grid's
    rotations and reflections."""
    g = np.asarray(obs, float).reshape(INNER, INNER, 2)
    best = None
    for k in range(4):
        for flip in (False, True):
            c = np.rot90(g, k)
            c = c[:, ::-1] if flip else c
            c = c.reshape(-1, 1, 2)
            if best is None or rms(c, truth) < rms(best, truth):
                best = c
    return best


def rms(a, b):
    d = np.asarray(a, float).reshape(-1, 2) - np.asarray(b, float).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


class FakeCapture:
    """Stands in for cv2.VideoCapture and plays a fixed list of frames."""
    def __init__(self, frames):
        self.frames = list(frames)

    def isOpened(self):
        return True

    def read(self):
        return (True, self.frames.pop(0).copy()) if self.frames else (False, None)

    def release(self):
        pass


@contextlib.contextmanager
def stand_ins(frames, keys, trackbar=0):
    """Replace the camera, the windows and the keyboard while a live mode runs."""
    saved = {n: getattr(cv2, n) for n in ('VideoCapture', 'imshow', 'waitKey', 'destroyAllWindows',
                                          'namedWindow', 'createTrackbar', 'getTrackbarPos')}
    shown, keys = [], list(keys)
    cv2.VideoCapture = lambda index=0: FakeCapture(frames)
    cv2.imshow = lambda name, image: shown.append(image.copy())
    cv2.waitKey = lambda delay=0: keys.pop(0) if keys else ord('q')
    cv2.destroyAllWindows = lambda: None
    cv2.namedWindow = lambda *a, **k: None
    cv2.createTrackbar = lambda *a, **k: None
    cv2.getTrackbarPos = lambda *a, **k: trackbar
    try:
        yield shown
    finally:
        for n, f in saved.items():
            setattr(cv2, n, f)


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        fn(*args)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default='synthetic_output', help='folder for figures and summary.json')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(2025)
    work = tempfile.mkdtemp(prefix='calib_')
    image_dir = os.path.join(work, 'calib_images')
    os.makedirs(image_dir)
    board = objp()
    summary = {'opencv': cv2.__version__, 'numpy': np.__version__}

    # 1. Directory calibration on 12 rendered views and one blank image.
    for n, p in enumerate(TRAIN):
        cv2.imwrite(os.path.join(image_dir, 'view_%02d.png' % n), render(*pose(*p), rng))
    cv2.imwrite(os.path.join(image_dir, 'blank.png'), np.full((H, W, 3), 128, np.uint8))
    npz = os.path.join(work, 'calibration_data.npz')
    cal = CameraCalibrator(image_dir=image_dir, output_file=npz)
    log = quiet(cal.calibrate_from_directory)
    data = np.load(npz)
    K, D = data['camMatrix'], data['distCoef']
    accepted = len(cal.img_points)
    summary.update(candidates=len(TRAIN) + 1, accepted=accepted, point_pairs=accepted * INNER * INNER,
                   fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                   fx_error_pct=float(100 * (K[0, 0] / K_TRUE[0, 0] - 1)),
                   fy_error_pct=float(100 * (K[1, 1] / K_TRUE[1, 1] - 1)),
                   distortion=[float(v) for v in D.ravel()], blank_skipped='blank.png' in log)

    # 2. Reprojection error, fitted and held-out views.
    fit_rms, fit_obs, fit_proj = [], [], []
    for rv, tv, obs in zip(data['rVector'], data['tVector'], cal.img_points):
        proj, _ = cv2.projectPoints(board, rv, tv, K, D)
        fit_rms.append(rms(obs, proj)); fit_obs.append(obs); fit_proj.append(proj)
    held_rms, held_obs, held_proj, before, after = [], [], [], [], []
    held_images = []
    for p in HELD_OUT:
        R, t0 = pose(*p)
        img = render(R, t0, rng)
        held_images.append(img)
        obs, _ = detect(img, cal)
        ok, rv, tv = cv2.solvePnP(board, obs, K, D)
        proj, _ = cv2.projectPoints(board, rv, tv, K, D)
        held_rms.append(rms(obs, proj)); held_obs.append(obs); held_proj.append(proj)
        # 3. Correction check: ideal positions from the known camera without distortion.
        ideal, _ = cv2.projectPoints(board, cv2.Rodrigues(R)[0], t0, K_TRUE, np.zeros(5))
        truth, _ = cv2.projectPoints(board, cv2.Rodrigues(R)[0], t0, K_TRUE, D_TRUE)
        obs_aligned = align(obs, truth)
        fixed = cv2.undistortPoints(obs_aligned.astype(np.float64), K, D, P=K_TRUE)
        before.append((obs_aligned, ideal)); after.append((fixed, ideal))
    summary.update(fitted_rms_px=rms(np.vstack(fit_obs), np.vstack(fit_proj)),
                   held_out_rms_px=rms(np.vstack(held_obs), np.vstack(held_proj)),
                   held_out_point_pairs=len(HELD_OUT) * INNER * INNER,
                   per_view_fitted_px=fit_rms, per_view_held_out_px=held_rms,
                   ideal_deviation_before_px=rms(np.vstack([a for a, _ in before]), np.vstack([b for _, b in before])),
                   ideal_deviation_after_px=rms(np.vstack([a for a, _ in after]), np.vstack([b for _, b in after])))

    # 4. NPZ and JSON outputs reloaded.
    js = os.path.join(work, 'calibration_data.json')
    quiet(CameraCalibrator(image_dir=image_dir, output_file=js).save_parameters, K, D, data['rVector'], data['tVector'])
    k_npz, d_npz = CameraCalibrator(image_dir=image_dir, output_file=npz).load_parameters()
    k_js, d_js = CameraCalibrator(image_dir=image_dir, output_file=js).load_parameters()
    summary['npz_json_identical'] = bool(np.array_equal(k_npz, k_js) and np.array_equal(d_npz, d_js))

    # 5. The live modes with stand-ins for the camera and the windows.
    live_dir = os.path.join(work, 'live_images')
    frames = [cv2.imread(os.path.join(image_dir, 'view_%02d.png' % n)) for n in range(len(TRAIN))]
    live = CameraCalibrator(image_dir=live_dir, output_file=os.path.join(work, 'live.npz'))
    with stand_ins(frames, [ord('s')] * len(frames)):
        quiet(live.calibrate_from_live_feed)
    summary['live_mode_saved'] = len([f for f in os.listdir(live_dir) if f.endswith('.png')])
    summary['live_mode_calibrated'] = os.path.exists(os.path.join(work, 'live.npz'))
    full = render(np.eye(3), np.array([-60.0, -40.0, 300.0]), rng, unbounded=True)
    shown_alpha = {}
    for pct in (0, 100):
        with stand_ins([full], [ord('q')], trackbar=pct) as shown:
            quiet(CameraCalibrator(image_dir=image_dir, output_file=npz).undistort_interactive)
        shown_alpha[pct] = shown[-1]
    summary['interactive_sizes'] = {str(k): list(v.shape[:2]) for k, v in shown_alpha.items()}
    with stand_ins([held_images[0]], [ord('q')]) as shown:
        quiet(CameraCalibrator(image_dir=image_dir, output_file=npz).live_reprojection_error)
    overlay = shown[-1]

    # 6. Corner refinement on strongly tilted views.
    tilt = []
    for p in TILTED:
        R, t0 = pose(*p)
        img = render(R, t0, rng)
        truth, _ = cv2.projectPoints(board, cv2.Rodrigues(R)[0], t0, K_TRUE, D_TRUE)
        g = truth.reshape(INNER, INNER, 2)
        narrow = float(min(np.linalg.norm(np.diff(g, axis=0), axis=2).min(), np.linalg.norm(np.diff(g, axis=1), axis=2).min()))
        c23, _ = detect(img, cal, (11, 11))
        cnew, window = detect(img, cal)
        tilt.append({'pose': p, 'narrowest_square_px': narrow, 'main_window': list(window) if window else None,
                     'rms_fixed_23x23_px': None if c23 is None else rms(align(c23, truth), truth),
                     'rms_main_px': None if cnew is None else rms(align(cnew, truth), truth)})
    summary['tilted_views'] = tilt

    # Figures for the README.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10})
    dark = np.argwhere(cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY) < 100)
    (y0, x0), (y1, x1) = dark.min(axis=0) - 24, dark.max(axis=0) + 24
    crop = overlay[max(y0, 0):y1, max(x0, 0):x1]
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(args.out, 'reprojection-overlay.png'), crop)
    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=200)
    n_fit = len(fit_rms)
    ax.bar(range(1, n_fit + 1), fit_rms, color='#3b6ea8', label='Fitted views')
    ax.bar(range(n_fit + 1, n_fit + len(held_rms) + 1), held_rms, color='#e08a2c', label='Held-out views')
    ax.set_xticks(range(1, n_fit + len(held_rms) + 1))
    ax.set_xlabel('View'); ax.set_ylabel('Reprojection RMS (px)')
    ax.legend(frameon=False); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, 'per-view-reprojection-rms.png')); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.085), dpi=280)
    for a, im, title in zip(axs, (full, shown_alpha[0], shown_alpha[100]),
                            ('Before correction', 'Corrected, alpha = 0', 'Corrected, alpha = 1')):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a.set_title(title); a.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(args.out, 'interactive-correction.png')); plt.close(fig)

    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('OpenCV %s' % summary['opencv'])
    print('Directory mode: %d of %d candidates accepted (%d point pairs); blank image skipped: %s'
          % (summary['accepted'], summary['candidates'], summary['point_pairs'], summary['blank_skipped']))
    print('Focal lengths: fx %.3f px (%+.2f%%), fy %.3f px (%+.2f%%); principal point (%.3f, %.3f) px'
          % (summary['fx'], summary['fx_error_pct'], summary['fy'], summary['fy_error_pct'], summary['cx'], summary['cy']))
    print('Reprojection RMS: %.3f px over the fitted views, %.3f px over %d held-out corners'
          % (summary['fitted_rms_px'], summary['held_out_rms_px'], summary['held_out_point_pairs']))
    print('Held-out corners, RMS distance from ideal positions: %.2f px before correction, %.2f px after'
          % (summary['ideal_deviation_before_px'], summary['ideal_deviation_after_px']))
    print('NPZ and JSON reload identical: %s' % summary['npz_json_identical'])
    print('Live capture stand-in: %d images saved, calibrated: %s' % (summary['live_mode_saved'], summary['live_mode_calibrated']))
    for t in tilt:
        print('Tilted view, narrowest square %.1f px: corner RMS %s px with the old fixed 23 x 23 window, %s px with main.py (half-window %s)'
              % (t['narrowest_square_px'], 'not found' if t['rms_fixed_23x23_px'] is None else '%.2f' % t['rms_fixed_23x23_px'],
                 'not found' if t['rms_main_px'] is None else '%.2f' % t['rms_main_px'], t['main_window']))
    print('Figures and summary.json written to %s' % os.path.abspath(args.out))
    shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
