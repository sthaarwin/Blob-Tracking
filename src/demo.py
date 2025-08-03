#!/usr/bin/env python3
"""
Demo script for the Beat-Synced Video Effect Generator
Uses the exact tracking effect implementation with TrackedPoint class and moviepy.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import tempfile
from pathlib import Path
import uuid
import subprocess
import sys
import time

import cv2
import librosa
import moviepy.editor as mpy
import numpy as np


# ---------------------------------------------------------------------------
# Helpers (copied from main.py)
# ---------------------------------------------------------------------------

def _extract_audio(video_path: Path, sr: int = 22050) -> Path:
    """Write the audio track of *video_path* to a temporary wav file and return its path."""
    tmp_dir = Path(tempfile.mkdtemp())
    wav_path = tmp_dir / "temp_audio.wav"
    # MoviePy uses FFmpeg under the hood
    clip = mpy.VideoFileClip(str(video_path))
    clip.audio.write_audiofile(str(wav_path), fps=sr, logger=None, verbose=False)
    return wav_path


def _detect_onsets(wav_path: Path, sr: int = 22050) -> np.ndarray:
    """Return an array of onset times (in seconds) detected in the audio file."""
    y, _ = librosa.load(str(wav_path), sr=sr)
    return librosa.onset.onset_detect(y=y, sr=sr, units="time")


class TrackedPoint:
    """A feature point tracked across successive frames."""

    def __init__(
        self,
        pos: tuple[float, float],
        life: int,
        size: int,
        label: str,
        font_scale: float,
        text_color: tuple[int, int, int],
        vertical: bool,
    ):
        self.pos = np.array(pos, dtype=np.float32)  # shape (2,)
        self.life = life  # remaining frames
        self.size = size  # constant box size
        self.label = label  # text label shown inside box
        self.font_scale = font_scale  # scale factor for cv2.putText
        self.text_color = text_color  # BGR color tuple
        self.vertical = vertical  # whether to render text vertically


def render_tracked_effect(
    video_in: Path,
    video_out: Path,
    *,
    fps: float | None,
    pts_per_beat: int,
    ambient_rate: float,
    jitter_px: float,
    life_frames: int,
    min_size: int,
    max_size: int,
    neighbor_links: int,
    orb_fast_threshold: int,
    bell_width: float,
    seed: int | None,
):
    """Generate a video where feature points are spawned on beats and tracked with LK optical flow."""

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    clip = mpy.VideoFileClip(str(video_in))
    if fps is None:
        fps = clip.fps

    # Pre-compute beat times
    wav_path = _extract_audio(video_in)
    onset_times = _detect_onsets(wav_path)
    logging.info("%d onsets detected", len(onset_times))

    # ORB detector for spawning
    orb = cv2.ORB_create(nfeatures=1500, fastThreshold=orb_fast_threshold)

    active: list[TrackedPoint] = []
    onset_idx = 0
    prev_gray: np.ndarray | None = None

    def make_frame(t: float):
        nonlocal prev_gray, onset_idx, active
        frame = clip.get_frame(t).copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        f_idx = int(round(t * fps))

        # 1. Track existing points with LK optical flow
        if prev_gray is not None and active:
            prev_pts = np.array([p.pos for p in active], dtype=np.float32).reshape(-1, 1, 2)
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_pts, None, winSize=(21, 21), maxLevel=3
            )
            new_active: list[TrackedPoint] = []
            for tp, new_pt, ok in zip(active, next_pts.reshape(-1, 2), status.reshape(-1)):
                if not ok:
                    continue
                x, y = new_pt
                if 0 <= x < w and 0 <= y < h and tp.life > 0:
                    tp.pos = new_pt
                    tp.life -= 1
                    if jitter_px > 0:
                        tp.pos += np.random.normal(0, jitter_px, size=2)
                        tp.pos[0] = np.clip(tp.pos[0], 0, w - 1)
                        tp.pos[1] = np.clip(tp.pos[1], 0, h - 1)
                    new_active.append(tp)
            active = new_active

        # 2. Spawn new points on each beat that has passed
        while onset_idx < len(onset_times) and t >= onset_times[onset_idx]:
            logging.debug("Beat @ %.2fs — spawning points", onset_times[onset_idx])
            kps = orb.detect(gray, None)
            # Sort by response strength
            kps = sorted(kps, key=lambda k: k.response, reverse=True)
            target_spawn = random.randint(1, pts_per_beat)
            spawned = 0
            for kp in kps:
                if spawned >= target_spawn:
                    break
                x, y = kp.pt
                if any(np.linalg.norm(tp.pos - (x, y)) < 10 for tp in active):
                    continue  # too close to an existing point
                size = _sample_size_bell(min_size, max_size, bell_width)
                # generate random label
                r = random.random()
                if r < 0.33:
                    label = ''.join(random.choices('ABCDEF0123456789', k=6))
                elif r < 0.66:
                    label = str(random.randint(1, 999))
                else:
                    label = str(uuid.uuid4())[:8]

                # text styling attributes
                font_scale = random.uniform(1.0, 1.8)  # larger text than before
                text_color = random.choice([(255, 255, 255), (0, 0, 0), (255, 0, 255)])  # white/black/purple (BGR)
                vertical = random.random() < 0.25  # 25% chance to render vertically

                active.append(TrackedPoint((x, y), life_frames, size, label, font_scale, text_color, vertical))
                spawned += 1
            logging.info("Spawned %d points", spawned)
            onset_idx += 1

        # 2b. Ambient random spawns each frame (noise)
        if ambient_rate > 0:
            noise_n = np.random.poisson(ambient_rate / fps)
            for _ in range(noise_n):
                x = random.uniform(0, w)
                y = random.uniform(0, h)
                size = _sample_size_bell(min_size, max_size, bell_width)
                label_choices = [
                    ''.join(random.choices('ABCDEF0123456789', k=6)),
                    str(random.randint(1, 999)),
                    str(uuid.uuid4())[:8],
                ]
                label = random.choice(label_choices)

                # text styling attributes (ambient)
                font_scale = random.uniform(1.0, 1.8)
                text_color = random.choice([(255, 255, 255), (0, 0, 0), (255, 0, 255)])
                vertical = random.random() < 0.25

                active.append(TrackedPoint((x, y), life_frames, size, label, font_scale, text_color, vertical))

        # 3. Draw edges (nearest neighbors)
        coords = [tp.pos for tp in active]
        for i, p in enumerate(coords):
            dists = [ (j, np.linalg.norm(p - coords[j])) for j in range(len(coords)) if j != i ]
            dists.sort(key=lambda x: x[1])
            for j, _ in dists[:neighbor_links]:
                cv2.line(frame, tuple(p.astype(int)), tuple(coords[j].astype(int)), (255, 255, 255), 1)

        # 4. Draw squares for each point
        for tp in active:
            x, y = tp.pos
            s = tp.size
            tl = (int(x - s // 2), int(y - s // 2))
            br = (int(x + s // 2), int(y + s // 2))
            # Invert colors inside box for pop effect
            roi = frame[tl[1]:br[1], tl[0]:br[0]]
            if roi.size:
                frame[tl[1]:br[1], tl[0]:br[0]] = 255 - roi
            cv2.rectangle(frame, tl, br, (255, 255, 255), 1)
            # draw label text with new styling
            if tp.vertical:
                y_cursor = tl[1] + 2
                line_height = int(12 * tp.font_scale)
                for ch in tp.label:
                    cv2.putText(
                        frame,
                        ch,
                        (tl[0] + 2, y_cursor),
                        cv2.FONT_HERSHEY_PLAIN,
                        tp.font_scale,
                        tp.text_color,
                        1,
                        cv2.LINE_AA,
                    )
                    y_cursor += line_height
                    if y_cursor > br[1] - 2:
                        break  # stop if text would overflow box
            else:
                cv2.putText(
                    frame,
                    tp.label,
                    (tl[0] + 2, br[1] - 4),
                    cv2.FONT_HERSHEY_PLAIN,
                    tp.font_scale,
                    tp.text_color,
                    1,
                    cv2.LINE_AA,
                )

        prev_gray = gray
        return frame

    out_clip = mpy.VideoClip(make_frame, duration=clip.duration)
    out_clip = out_clip.set_audio(clip.audio)
    out_clip.write_videofile(str(video_out), fps=fps, codec="libx264", audio_codec="aac")


def _sample_size_bell(min_s: int, max_s: int, width_div: float = 6.0) -> int:
    """Sample size with adjustable bell width; smaller width_div => wider distribution."""
    mean = (min_s + max_s) / 2.0
    sigma = (max_s - min_s) / width_div
    for _ in range(10):
        val = np.random.normal(mean, sigma)
        if min_s <= val <= max_s:
            return int(val)
    # fallback clamp
    return int(np.clip(val, min_s, max_s))


# ---------------------------------------------------------------------------
# Demo functions
# ---------------------------------------------------------------------------

def create_sample_video(output_path="sample_video.mp4", duration=10, fps=30):
    """
    Create a sample video with moving shapes and audio for testing.
    
    Args:
        output_path: Path for the output video
        duration: Duration in seconds
        fps: Frames per second
    """
    print(f"Creating sample video: {output_path}")
    
    # Video properties
    width, height = 640, 480
    total_frames = duration * fps
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Generate frames with moving shapes
    for frame_idx in range(total_frames):
        # Create black background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add moving circle
        t = frame_idx / fps
        circle_x = int(width/2 + 200 * np.sin(t * 2 * np.pi / 3))
        circle_y = int(height/2 + 100 * np.cos(t * 2 * np.pi / 3))
        cv2.circle(frame, (circle_x, circle_y), 30, (0, 255, 0), -1)
        
        # Add moving rectangle
        rect_x = int(width/2 + 150 * np.cos(t * 2 * np.pi / 2))
        rect_y = int(height/2 + 80 * np.sin(t * 2 * np.pi / 2))
        cv2.rectangle(frame, (rect_x-20, rect_y-20), (rect_x+20, rect_y+20), (255, 0, 0), -1)
        
        # Add some texture
        for i in range(20):
            x = int(np.random.random() * width)
            y = int(np.random.random() * height)
            cv2.circle(frame, (x, y), 2, (100, 100, 100), -1)
        
        out.write(frame)
        
        if frame_idx % 100 == 0:
            print(f"  Generated frame {frame_idx}/{total_frames}")
    
    out.release()
    print(f"Sample video created: {output_path}")
    
    # Add audio using ffmpeg if available
    try:
        # Create a simple audio track with beats
        audio_cmd = [
            'ffmpeg', '-y',
            '-f', 'lavfi',
            '-i', f'sine=frequency=440:duration={duration}',
            '-i', output_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-shortest',
            f'temp_{output_path}'
        ]
        
        result = subprocess.run(audio_cmd, capture_output=True, text=True)
        if result.returncode == 0:
            os.replace(f'temp_{output_path}', output_path)
            print("  Added audio track to sample video")
        else:
            print("  Warning: Could not add audio (ffmpeg may not be installed)")
            
    except FileNotFoundError:
        print("  Warning: ffmpeg not found - sample video will be silent")
        print("  Install ffmpeg for full audio processing capabilities")


def demo_tracking_effect():
    """Demonstrate the exact tracking effect from main.py."""
    print("🎶 Beat-Synced Tracking Effect Demo 🎶")
    print("=" * 50)
    
    # Create sample video if it doesn't exist
    sample_path = "sample_video.mp4"
    if not os.path.exists(sample_path):
        print("Creating sample video for demonstration...")
        create_sample_video(sample_path)
    
    print(f"\nProcessing sample video: {sample_path}")
    print("Using exact tracking effect implementation...")
    
    # Set up logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    
    try:
        render_tracked_effect(
            video_in=Path(sample_path),
            video_out=Path("demo_tracking_output.mp4"),
            fps=None,  # Use source FPS
            pts_per_beat=15,
            ambient_rate=3.0,
            jitter_px=0.5,
            life_frames=8,
            min_size=15,
            max_size=35,
            neighbor_links=2,
            orb_fast_threshold=20,
            bell_width=4.0,
            seed=42,
        )
        
        print("\n🎉 Demo completed successfully!")
        print("📁 Output file: demo_tracking_output.mp4")
        print("\n✨ The demo video showcases:")
        print("  🎵 Beat detection with librosa onset detection")
        print("  🔍 ORB keypoint detection at beat times")
        print("  📈 Lucas-Kanade optical flow tracking")
        print("  🟦 Tracked points with inverted color boxes")
        print("  🔤 Dynamic labels (hex, numbers, UUIDs)")
        print("  🕸️  Nearest neighbor connection lines")
        print("  🧊 Ambient point spawning during silence")
        print("  ✨ Vertical and horizontal text rendering")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('librosa', 'librosa'),
        ('moviepy', 'moviepy'),
        ('scipy', 'scipy'),
    ]
    
    missing_packages = []
    
    for module_name, package_name in required_packages:
        try:
            __import__(module_name)
            print(f"  ✅ {package_name}")
        except ImportError:
            print(f"  ❌ {package_name} - NOT INSTALLED")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install them with: pip install " + " ".join(missing_packages))
        return False
    else:
        print("\n✅ All dependencies are installed!")
        return True


def main():
    """Main demo function."""
    print("Beat-Synced Tracking Effect Demo Script")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "check":
            check_dependencies()
        elif sys.argv[1] == "sample":
            create_sample_video()
        elif sys.argv[1] == "demo":
            if check_dependencies():
                demo_tracking_effect()
        else:
            print("Usage:")
            print("  python demo.py check    - Check dependencies")
            print("  python demo.py sample   - Create sample video")
            print("  python demo.py demo     - Run tracking effect demo")
    else:
        # Show menu
        print("Demo Options:")
        print("1. Check dependencies")
        print("2. Create sample video")
        print("3. Run tracking effect demo")
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == "1":
            check_dependencies()
        elif choice == "2":
            create_sample_video()
        elif choice == "3":
            if check_dependencies():
                demo_tracking_effect()
        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()