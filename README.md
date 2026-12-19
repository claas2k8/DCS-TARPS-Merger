<p align="center"><img src="patch.png" width="224" alt="TARPS RGS-87 patch"></p>

# TARPS/RGS-87 · Reconnaissance Ground Station

An unofficial DCS F-14 utility. RGS-87 is a fictional designation inspired by the KS-87 camera.

An offline viewer and image stitcher for DCS F-14 KS-87 simulator photographs. Choose a folder, a ZIP, or individual PNGs. The program opens the resulting interactive HTML mosaic in your browser. The viewer supports point selection, landmark calibration, CSV export and PNG export.

## Windows x64

Extract the complete portable distribution and run **TARPS_Merger.exe**. Keep the runtime folder next to it. This build includes Python 3.12, Tcl/Tk, OpenCV, SciPy and NumPy. Their license notices are included in the runtime directory.

For a source checkout, install Python 3.12 with Tcl/Tk and run Start.cmd. The first launch installs dependencies. See README.txt for input requirements.

## Limits

Use one continuous overlapping pass per folder, with 2 to 30 matching square KS-87 frames. Separate disconnected passes into different folders. Coordinates are estimates based on image centers and aircraft metadata. Check them against known landmarks in the simulator. The generated HTML contains the imagery and flight coordinates. Keep it private unless you intend to share those details.

## Builds

The Windows workflow builds a single-file PyInstaller executable from merge.py and viewer.html on pushes to main or version tags. It can also be started manually. Download the artifact from the successful run.

The portable distribution uses launcher.c and run.py with an embedded Python runtime. The launcher starts runtime/pythonw.exe with runtime/run.py as its script. Its Windows x64 build uses Zig 0.13 with the MinGW headers and the Windows subsystem. The GitHub workflow builds directly from the Python app and does not need the portable launcher.
