"""
Stage 9 – Animation Export
============================
Converts a list of BGR frames into a looping animation.

Supported formats:
  GIF  – using imageio (universal, small file)
  MP4  – using OpenCV VideoWriter (H.264 via mp4v codec)

Note: For GIF, frames are converted to RGB (imageio expects RGB).
      For MP4, frames stay as BGR (OpenCV convention).
"""

import os
import cv2
import numpy as np

try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False


def export_animation(frames: list,
                     output_dir: str,
                     fmt: str = "gif",
                     fps: int = 24) -> str:
    """
    Export frames as a GIF or MP4.

    Parameters
    ----------
    frames     : list of (H, W, 3) uint8 BGR images
    output_dir : directory to write the output file
    fmt        : 'gif' or 'mp4'
    fps        : frames per second

    Returns
    -------
    output_path : str  – full path to the created file
    """
    os.makedirs(output_dir, exist_ok=True)
    h, w = frames[0].shape[:2]

    if fmt == "gif":
        output_path = os.path.join(output_dir, "parallax_animation.gif")
        _export_gif(frames, output_path, fps)
    else:
        output_path = os.path.join(output_dir, "parallax_animation.mp4")
        _export_mp4(frames, output_path, fps, w, h)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"   Exported {len(frames)} frames @ {fps} fps  →  "
          f"{os.path.basename(output_path)}  ({size_kb:.1f} KB)")
    return output_path


def _export_gif(frames: list, path: str, fps: int):
    """Save frames as a looping GIF using imageio."""
    if not IMAGEIO_AVAILABLE:
        raise ImportError("imageio is required for GIF export.  "
                          "Run: pip install imageio[ffmpeg]")

    # imageio needs RGB, not BGR
    rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    duration   = 1.0 / fps    # seconds per frame

    imageio.mimsave(
        path,
        rgb_frames,
        duration=duration,
        loop=0,           # 0 = infinite loop
    )


def _export_mp4(frames: list, path: str, fps: int, w: int, h: int):
    """Save frames as an MP4 using OpenCV VideoWriter."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))

    if not writer.isOpened():
        raise RuntimeError("Could not open VideoWriter. "
                           "Check that OpenCV has video support.")

    for frame in frames:
        writer.write(frame)   # BGR expected by OpenCV

    writer.release()


def save_frame_sequence(frames: list, output_dir: str):
    """
    Optional helper – save each frame as a separate PNG.
    Useful for debugging or manual inspection.
    """
    seq_dir = os.path.join(output_dir, "frames")
    os.makedirs(seq_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(os.path.join(seq_dir, f"frame_{i:04d}.png"), frame)
    print(f"   Frame sequence saved to {seq_dir}/")
