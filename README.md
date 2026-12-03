# Camera Calibration with OpenCV

This Python toolkit estimates camera intrinsics and lens distortion from planar checkerboard images. It supports live capture, calibration from saved images, interactive undistortion, and a live overlay of detected and reprojected corners.

## Run locally

Install Python, OpenCV, and NumPy.

```sh
python -m pip install opencv-python numpy
python main.py --help
```

The default target has 7 × 7 inner corners at 25 mm spacing. Set `--rows`, `--cols`, and `--size` to match your target. Use pictures with consistent dimensions and a variety of checkerboard positions and tilts.

```sh
python main.py --mode dir --path calib_images --output calibration_data.npz
python main.py --mode live --path calib_images --output calibration_data.npz
python main.py --mode undistort_interactive --output calibration_data.npz
python main.py --mode reprojection --output calibration_data.npz
```

The directory mode reads `.png` and `.jpg` files and skips views without a detected checkerboard. Live capture uses camera index 0. Press `s` to save a detected view and `q` to begin calibration. The interactive modes also use camera index 0 and close with `q`.

## Outputs and limits

The calibration prints intrinsics, distortion coefficients, and field-of-view estimates. NPZ output also saves a pose for each accepted view. Use a `.json` extension to save intrinsics and distortion only. Use the same image dimensions for inspection and calibration. The reprojection overlay shows discrepancies visually. The program does not print a numerical reprojection error.

The [project report](docs/Camera%20Calibration%20with%20OpenCV%20-%20Project%20Report.pdf) documents the synthetic calibration, held-out reprojection and correction checks, and limitations.
