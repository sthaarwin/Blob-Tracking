#!/usr/bin/env python3
"""
Demo script for the Beat-Synced Video Effect Generator
Creates a sample video with audio for testing the effect generator.
"""

import cv2
import numpy as np
import os
import subprocess
import sys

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

def demo_beat_sync_generator():
    """Demonstrate the beat-synced video generator."""
    print("🎶 Beat-Synced Video Effect Generator Demo 🎶")
    print("=" * 50)
    
    # Create sample video if it doesn't exist
    sample_path = "sample_video.mp4"
    if not os.path.exists(sample_path):
        print("Creating sample video for demonstration...")
        create_sample_video(sample_path)
    
    # Import and use the generator
    try:
        from main import BeatSyncedVideoGenerator
        
        print(f"\nProcessing sample video: {sample_path}")
        generator = BeatSyncedVideoGenerator(sample_path, "demo_output.mp4")
        
        success = generator.generate_effect_video()
        
        if success:
            print("\n🎉 Demo completed successfully!")
            print("📁 Output file: demo_output.mp4")
            print("\n✨ The demo video showcases:")
            print("  🎵 Beat detection from audio")
            print("  🔍 ORB keypoint tracking on moving shapes")
            print("  🟦 Pulsing squares synchronized to beats")
            print("  🔤 Jittering labels with motion")
            print("  🕸️  Dynamic connection mesh")
            print("  🧊 Ambient effects during quiet moments")
        else:
            print("\n❌ Demo failed - check error messages above")
            
    except ImportError as e:
        print(f"Error importing main module: {e}")
        print("Make sure you're running from the correct directory")

def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('librosa', 'librosa'),
        ('scipy', 'scipy'),
        ('matplotlib', 'matplotlib')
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

if __name__ == "__main__":
    print("Beat-Synced Video Effect Generator - Demo Script")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "check":
            check_dependencies()
        elif sys.argv[1] == "sample":
            create_sample_video()
        elif sys.argv[1] == "demo":
            if check_dependencies():
                demo_beat_sync_generator()
        else:
            print("Usage:")
            print("  python demo.py check  - Check dependencies")
            print("  python demo.py sample - Create sample video")
            print("  python demo.py demo   - Run full demo")
    else:
        # Run full demo by default
        if check_dependencies():
            demo_beat_sync_generator()