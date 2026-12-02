# Visual Odometry Project

Reliability-aware indoor monocular visual odometry implemented in Python.

## Files

- `vo_system.py` — application for running visual odometry on image folders,
  video files, a webcam, or a phone camera stream.
- `cv project report.pdf` — project report.

## Setup

Requires Python and the packages listed in `requirements.txt`.

```powershell
python -m pip install -r requirements.txt
```

## Examples

Run on a video:

```powershell
python vo_system.py --video my_video.mp4 --calib fr1
```

Run with a webcam:

```powershell
python vo_system.py --source webcam
```

Use `python vo_system.py --help` to see all available options.
