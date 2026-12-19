CDE / TARPS — VERSION 2
DCS F-14 KS-87 image strip merger

WINDOWS
Extract the ZIP into a writable folder and double-click Start.cmd.
Python 3.12 with Tcl/Tk is recommended. The first launch installs NumPy,
SciPy and OpenCV in a local virtual environment. Subsequent launches and
all image processing work offline.

QUICK START
1. Keep the output resolution at 100%, or choose 75%, 50%, or 25% for
   reduced processing and smaller mosaics.
2. Click Choose folder and select the folder containing the original frames.
   It searches subfolders and ignores unrelated files. If there are no
   extracted frames and exactly one ZIP, the ZIP is read automatically.
3. Processing starts immediately. A timestamped TARPS_pass_*.html is saved
   in your selected folder and opened in your default web browser.
   Choose ZIP and Choose PNGs also remain available.

The merger supports 2–30 square KS-87 PNG images with matching dimensions
from one continuous pass. Preserve the original filenames and select one
sequence, with no duplicate filename or unrelated pass. If a folder
contains multiple ZIP archives and no frames, choose the intended ZIP.

LOW DETAIL
Normal feature matching runs first. If matches are sparse, the program
raises local contrast and detects weaker features. Large-patch correlation
is a further fallback, comparing broad visible structures in the overlap.
It checks correlation, repeat ambiguity and reverse consistency. The warp
is more conservative where feature support is sparse. Completely uniform
or non-overlapping frames cannot reliably be aligned and produce an error.
The output resolution setting is independent of low-detail matching; it
resizes input frames before processing.

VIEWER
Wheel to zoom, drag to move, left-click a visible point to inspect it.
Fit shows the full pass. Track shows estimated image centers. Save point
creates a marker. Export CSV before closing the viewer if you need your
saved points. Save PNG exports the imagery. The HTML has the full mosaic
embedded and runs offline. Viewer source and existing geographic estimate
are unchanged from v1; ground coordinate estimates remain approximate.
Calibration and markers are session-only. This is a DCS simulator utility.

TESTING
The original 11-frame sample was merged successfully at 50% resolution.
A separate test downsampled every original exposure to 256x256, applied
blur and reduced its contrast to 28%. All 11 were aligned. Large-patch
correlation also recovered a known 120-pixel shift in a smooth synthetic
scene and rejected blank frames. These are sample tests; other scenes
may have too little unique texture or overlap.
