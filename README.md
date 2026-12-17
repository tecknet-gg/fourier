# Fourier Odd Harmonics

A small portable Python GUI for drawing one cycle of a periodic graph, extracting its odd-harmonic Fourier series, and plotting an odd-harmonic series back into a graph.

## What it does

**Draw -> Odd Harmonics**

- Drag across the plot to draw exactly one period, from `x = 0` to `x = 2π`.
- On release the app fits the odd harmonics (`n = 1, 3, 5, ...`) up to the chosen maximum odd `n`.
- Shows:
  - the DC term `c0`
  - every odd harmonic coefficient `a_n` and `b_n`
  - a paste-ready coefficient table
  - a formula in the form `c0 + Σ [a_n cos(n x) + b_n sin(n x)]`
  - the blue original drawing and the red dashed odd-harmonic reconstruction
  - reconstruction RMSE, so you can judge accuracy immediately
- `Copy Series` copies the series to the clipboard. `Send to Series -> Graph` loads it into the other tab.

**Series -> Graph**

Accepts either of these formats:

1. The generated coefficient table:

   ```text
   c0 = 0.0
   1 0.0 1.2732395447351628
   3 0.0 0.4244131815783875
   ```

   Columns are `n`, `a_n`, `b_n`, where `f(x) = c0 + a_n cos(n x) + b_n sin(n x)`. Only positive odd `n` are allowed.

2. A mathematical expression in `x`, for example:

   ```text
   4/pi*(sin(x) + sin(3*x)/3 + sin(5*x)/5 + sin(7*x)/7)
   ```

   Supported: `+ - * / **`, parentheses, `sin`, `cos`, `tan`, `sqrt`, `abs`, `pi`, `tau`, `e`, numbers, and `x`. Expressions must be periodic over one cycle (`f(0) = f(2π)`).

The reconstructed plot auto-scales vertically so overshoot and Gibbs ringing are not clipped.

**Graph -> Binary / Binary -> Graph**

For sending a periodic graph by eye over a lamp (for example a bulb on a rheostat):

- **Graph -> Binary:** draw one full cycle, then copy the generated bit stream.
- The stream includes calibration bits `10101010`, a compact header and scale, quantized Fourier coefficients, an 8-bit CRC, and an end marker `01010101`.
- Bits are sent MSB-first: `1` = bulb ON, `0` = bulb OFF, one steady beat per bit (about 0.5-0.8 s per bit).
- **Binary -> Graph:** type or paste the received bits (spaces and line breaks are ignored) and press **Decode & Plot**. The app verifies the CRC and redraws the graph.
- Typical streams are 16 bytes (128 bits), roughly 64-102 seconds at that manual beat rate. The encoder chooses the most accurate compact representation automatically: full Fourier, odd sine, odd cosine, or odd anti-periodic.

## Accuracy

The drawing is treated as a piecewise-linear function over one period. Its Fourier coefficients are computed by exact analytic integration over every drawn segment, so there is no FFT bin leakage or coarse-grid approximation. For a perfect square wave drawn with jumps at `0` and `1/2`, the odd sine coefficients match `4 / (π n)` to machine precision. For a triangle wave they match `(8 / π²)(-1)^((n-1)/2) / n²` to machine precision.

## Download and run

Release assets are attached to the GitHub Releases page:

- **macOS:** `Fourier-Odd-Harmonics-macOS.zip` - unzip and move `Fourier Odd Harmonics.app` to `/Applications`.
- **Windows:** `Fourier-Odd-Harmonics-Windows.exe` - download and double-click.
- **Portable source:** `fourier.py` - a single dependency-free file using only the Python standard library (Tkinter). Run it with `python fourier.py` on macOS, Windows, or Linux with Python 3.9+.

The builds are not code-signed with a paid developer certificate. On macOS, right-click the app and choose **Open** the first time (or allow it in System Settings -> Privacy & Security). On Windows, if SmartScreen appears, choose **More info -> Run anyway**. The portable `fourier.py` is the fallback if you prefer not to bypass those prompts.

## Development

```bash
python3 -m unittest discover -s tests -v
```

Build the macOS app locally:

```bash
./build_mac.sh
```

The script creates a `.build-venv`, builds `dist/Fourier Odd Harmonics.app` with PyInstaller, ad-hoc signs it, and zips it as `dist/Fourier-Odd-Harmonics-macOS.zip`.

GitHub Actions builds the release assets on a version tag (`v*`) and publishes them to the release. See `.github/workflows/release.yml`.
