#!/bin/bash
# Launch the Strava Run Analytics dashboard on a Mac: double-click this file in Finder.
# Everything happens in run.py, which also works on Windows and Linux (python run.py).

cd "$(dirname "$0")"
exec python3 run.py
