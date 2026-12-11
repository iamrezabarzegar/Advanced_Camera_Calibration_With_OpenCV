# Camera Calibration with OpenCV

A command-line toolkit that estimates a camera's intrinsic parameters and lens distortion from photos of a planar checkerboard, then reuses them for live undistortion and a live check of the reprojection error. I wrote it in Python with OpenCV in September 2025.

![A frame-filling synthetic checkerboard before correction, with curved lines, and after correction at alpha = 0 and alpha = 1, with straight lines](docs/images/synthetic-interactive-correction.png)

*Synthetic test image: a frame-filling checkerboard rendered through a lens with barrel distortion (left) and the interactive mode's output at the two ends of its scaling slider. The rendering and the check are described under [Verification](#verification-on-rendered-images).*

## What it does

`main.py` defines a `CameraCalibrator` class and a command-line interface with four modes:

| Mode | What it does | Needs |
|---|---|---|
| `live` | Shows the webcam feed, marks the checkerboard when it is found, saves a frame on `s`, and calibrates from the saved frames on `q` | a camera |
| `dir` | Calibrates from the `.png` and `.jpg` images in a folder, skipping images without a detected board | images |
| `undistort_interactive` | Shows the corrected live feed with a slider for the scaling parameter alpha | a camera and a calibration file |
| `reprojection` | Detects the board in the live feed, estimates its pose, and draws the detected corners (green) and the reprojected model corners (red) | a camera and a calibration file |

After a calibration it prints the camera matrix, the five distortion coefficients and the field of view, and saves the parameters as `.npz` (camera matrix, distortion and the pose of every accepted view) or `.json` (camera matrix and distortion only).

## How it works

**Target.** The default board has 7 × 7 inner corners with 25 mm squares. Each inner corner gets board coordinates $(X, Y, 0)$ in millimeters.

**Corners.** For every image, `cv2.findChessboardCorners` finds the inner corners and `cv2.cornerSubPix` refines them to subpixel accuracy, stopping after 30 iterations or a step below 0.001 px. The search window is 23 × 23 pixels, a half-window of (11, 11), as long as the narrowest square in the image is at least 24 pixels wide. On smaller or steeply tilted boards the half-window shrinks to one pixel less than half the narrowest square, so the search never reaches a neighboring corner (see [Verification](#verification-on-rendered-images) for why).

**Camera model.** A board point is moved into camera coordinates by the pose of its view, $(X_c, Y_c, Z_c)$, and divided by depth: $x = X_c / Z_c$ and $y = Y_c / Z_c$. With $r^2 = x^2 + y^2$, OpenCV's model adds radial and tangential distortion,

$$x_d = x\left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + 2 p_1 x y + p_2\left(r^2 + 2x^2\right),$$

$$y_d = y\left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + p_1\left(r^2 + 2y^2\right) + 2 p_2 x y,$$

and the intrinsics map the result to pixels: $u = f_x x_d + c_x$ and $v = f_y y_d + c_y$. `cv2.calibrateCamera` estimates $f_x$, $f_y$, $c_x$, $c_y$, the five coefficients $(k_1, k_2, p_1, p_2, k_3)$ and one rotation and translation per view, by minimizing the distance between the detected corners and the projected model corners. I report that distance as the reprojection RMS over $N$ corner pairs,

$$\mathrm{RMS} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left\Vert \mathbf{x}_i - \hat{\mathbf{x}}_i \right\Vert^2} .$$

**Field of view.** From the image width $w$ and height $h$ in pixels, the code prints $2\arctan(w / 2f_x)$ horizontally, $2\arctan(h / 2f_y)$ vertically and $2\arctan(\sqrt{w^2 + h^2} / 2f_x)$ diagonally. These assume a centered principal point, and the diagonal value also assumes $f_x \approx f_y$.

**Inspection.** The interactive mode calls `cv2.getOptimalNewCameraMatrix` with the slider's alpha, undistorts each frame and crops it to the valid region: alpha = 0 keeps only valid pixels, alpha = 1 keeps the whole source image. The reprojection mode runs `cv2.solvePnP` on each detected board and draws the projected model corners over the detected ones, so any offset shows directly.

## Verification on rendered images

The notebook's sample output has no images or residuals behind it, so I checked the code against cameras I could define exactly. [`examples/synthetic_check.py`](examples/synthetic_check.py) renders 640 × 480 views of the default board through a camera with $f_x = 540$, $f_y = 525$, $c_x = 316$, $c_y = 242$ px, radial coefficients $-0.18$ and $0.045$, and tangential coefficients $0.0012$ and $-0.0009$. Each pixel averages 3 × 3 samples, and Gaussian noise with a standard deviation of 0.8 gray levels is added. The script then runs `main.py`'s class unchanged:

| Check | Result |
|---|---|
| Directory mode, 12 tilted views and 1 blank image | 12 of 13 accepted (588 corner pairs); the blank image is skipped |
| $f_x$ (known 540 px) | 540.108 px (+0.02%) |
| $f_y$ (known 525 px) | 525.156 px (+0.03%) |
| Principal point (known 316, 242 px) | (315.319, 242.024) px |
| Reprojection RMS, 12 fitted views | 0.075 px |
| Reprojection RMS, 4 held-out views, intrinsics fixed | 0.067 px (196 corners) |
| Held-out corners, RMS distance from their ideal distortion-free positions | 1.42 px before correction, 0.71 px after |
| NPZ and JSON files reloaded with `load_parameters()` | identical camera matrix and distortion |
| `live`, `undistort_interactive` and `reprojection` modes, with a stand-in camera and windows | all ran; the live mode saved 12 frames and calibrated |

These are the numbers of a run on 11 December 2026 (Python 3.11, OpenCV 5.1.0, NumPy 2.4.6, Linux, 16 s). The noise generator is seeded, so a rerun with the same library versions prints the same values. The fitted coefficients were $k_1 = -0.1802$, $k_2 = 0.0443$, $p_1 = 0.0012$, $p_2 = -0.0011$ and $k_3 = -0.0123$. The fitted principal point sits 0.7 px from the known one horizontally and less than 0.1 px vertically.6 px from the known one horizontally and 0.1 px vertically.

![Bar chart of the reprojection RMS of every view: between 0.04 and 0.14 px for the 12 fitted views and between 0.05 and 0.08 px for the 4 held-out views](docs/images/synthetic-per-view-reprojection-rms.png)

*Per-view reprojection RMS of the synthetic run. Each bar uses the 49 corners of one board.*

<img src="docs/images/synthetic-reprojection-overlay.png" alt="A tilted synthetic checkerboard with green dots on the 49 detected corners and red crosses on the reprojected corners, which coincide" width="360">

*The reprojection mode on a held-out synthetic view, enlarged two times: detected corners (green) and reprojected corners (red) coincide.*

The [project report](docs/Camera%20Calibration%20with%20OpenCV%20-%20Project%20Report.pdf) also documents an earlier synthetic run with a different renderer: focal lengths within 0.42% of the known values, 0.149 px RMS on the fitted views and 0.113 px on held-out views. Neither run measures the accuracy of a physical camera; they show that the calibration, the saved files and the correction behave correctly when the right answer is known.

The check also exposed a weakness that I have since fixed. Until December 2026 the refinement always used the 23 × 23 pixel window. On three strongly tilted views, where the narrowest squares were 10.9 to 13.7 pixels wide, a window reaching 11 pixels to each side of a corner is about as wide as a whole square, and it left the refined corners 0.68 to 3.98 px RMS from their true positions. With the window sized to the board, the same corners are 0.10 to 0.16 px away. On the 12 ordinary views the reprojection RMS moved from 0.073 to 0.075 px.

## Running it

```bash
python -m pip install -r requirements.txt
python main.py --help
```

```bash
python main.py --mode live --path calib_images --output calibration_data.npz
python main.py --mode dir --path calib_images --output calibration_data.npz
python main.py --mode undistort_interactive --output calibration_data.npz
python main.py --mode reprojection --output calibration_data.npz
```

Set `--rows`, `--cols` and `--size` to the inner-corner counts and square size of your own board. In the live modes, camera index 0 is used and `q` closes the window. Capture 10 to 20 views with the board at different positions, distances and tilts, and keep the camera's resolution the same for calibration and inspection. Use a `.json` output name to save only the camera matrix and distortion.

To repeat the verification:

```bash
python examples/synthetic_check.py --out synthetic_output
```

It prints the table above and writes the figures and a `summary.json` file to `synthetic_output/`. The check needs no camera or display.

## Project layout

```
main.py                                            CameraCalibrator class and command-line interface
examples/synthetic_check.py                        repeatable check on rendered images
Advanced_Camera_Calibration_With_OpenCV_Reza_Barzegar.ipynb   notebook with explanations and an example session
requirements.txt                                   Python dependencies
docs/                                              project report (PDF and Word) and README images
LICENSE                                            MIT license
```

## Limitations

- The directory mode takes the image size from the last image it reads and assumes every image has that size. The saved calibration does not store the size, so the live modes rely on the camera delivering the same resolution.
- The directory mode prints no reprojection error, and the live overlay shows the error only visually. It also ignores the success flag of `cv2.solvePnP`.
- Small reprojection residuals can coexist with errors in individual distortion coefficients, because the coefficients partly compensate each other.
- The notebook's example session is illustrative: its images and residuals are not available, so its focal lengths (491.57 and 493.62 px) cannot be checked against data. Its usage notes mention a 9 × 6 board, while the code's default is 7 × 7.

## Report

[Project report (PDF)](docs/Camera%20Calibration%20with%20OpenCV%20-%20Project%20Report.pdf) · [Word version](docs/Camera%20Calibration%20with%20OpenCV%20-%20Project%20Report.docx)

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology
