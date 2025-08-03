# Beat-Synced Video Effect Generator

A powerful offline video effect generator that transforms any input video into an animated, beat-synced visual experience using computer vision and audio processing. **Now with live camera support!**

## Features

🎶 **Beat Detection**: Uses Librosa to detect audio beats and trigger dynamic visuals  
🔍 **ORB Keypoint Detection**: Identifies key features in video frames  
📈 **Lucas-Kanade Optical Flow**: Tracks motion and places animated elements  
🧠 **Dynamic Labels**: Alphanumeric labels that jitter and move with motion  
🕸️ **Reactive Mesh**: Dynamic lines connecting visual elements  
🧊 **Ambient Effects**: Square spawns during silent periods  
🎥 **Offline Processing**: No internet required, all processing done locally  
📹 **Live Camera Support**: Real-time effects with your webcam or external camera  

## Technologies Used

- **Python**: Core programming language
- **OpenCV**: Computer vision and video processing
- **Librosa**: Audio analysis and beat detection
- **NumPy**: Numerical computations
- **SciPy**: Signal processing

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd Blob-Tracking
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Interactive Mode

Run the main script and choose your input mode:

```bash
python src/main.py
```

The script will ask you to choose between:
1. **Video file mode** - Process existing video files
2. **Live camera mode** - Real-time effects with your camera

### Video File Mode

Process existing video files with beat-synced effects:

```bash
python src/main.py
# Choose option 1, then enter:
# - Input video file path
# - Output video file path (optional)
```

### Live Camera Mode

Create real-time visual effects with your camera:

```bash
python src/main.py
# Choose option 2, then enter:
# - Camera ID (0 for default, 1 for external)
# - Audio file path for beat sync (optional)
```

**Live Camera Controls:**
- `q` - Quit the application
- `r` - Toggle video recording
- `b` - Manually trigger beat effect

### Programmatic Usage

```python
from src.main import BeatSyncedVideoGenerator, LiveCameraEffectGenerator

# Video file processing
generator = BeatSyncedVideoGenerator("input_video.mp4", "output_video.mp4")
success = generator.generate_effect_video()

# Live camera processing
camera_generator = LiveCameraEffectGenerator(camera_id=0, audio_file="music.mp3")
camera_generator.process_live_camera()
```

### Demo Script

Test different features with the demo script:

```bash
# Check if all dependencies are installed
python src/demo.py check

# Test live camera effects
python src/demo.py camera

# Create sample video for testing
python src/demo.py sample

# Run video processing demo
python src/demo.py demo
```

## How It Works

### Video File Processing
1. **Audio Extraction**: Extracts audio from the input video using Librosa
2. **Beat Detection**: Analyzes the audio to identify beats and tempo
3. **Visual Processing**: Applies computer vision and generates synchronized effects
4. **Output**: Renders the final beat-synced video

### Live Camera Processing
1. **Camera Feed**: Captures real-time video from your camera
2. **Beat Sync**: Uses audio file or simulated beats for timing
3. **Real-time Effects**: Applies visual effects in real-time
4. **Optional Recording**: Can record the live effects to video file

## Visual Effects

- **Pulsing Squares**: Semi-transparent colored squares that pulse with the beat
- **Jittering Labels**: Alphanumeric characters that move with intensity
- **Dynamic Connections**: Lines that connect nearby visual elements
- **Beat Indicators**: Visual feedback showing when beats are detected
- **Ambient Elements**: Floating squares during quiet sections
- **Optical Flow Tracking**: Elements follow motion in the video/camera feed

## Camera Requirements

- **Webcam**: Built-in or USB webcam
- **External Camera**: USB cameras, capture cards
- **Resolution**: Automatically set to 640x480 for optimal performance
- **Frame Rate**: 30 FPS for smooth real-time effects

## File Structure

```
Blob-Tracking/
├── src/
│   ├── main.py          # Main video effect generator with camera support
│   └── demo.py          # Demo script with camera testing
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── LICENSE             # GPL v3 License
```

## Requirements

- Python 3.8+
- Camera/Webcam (for live mode)
- FFmpeg (for video processing)
- Sufficient RAM for video processing (recommended 4GB+)

## Supported Formats

- **Input Video**: MP4, AVI, MOV, MKV (any format supported by OpenCV)
- **Output Video**: MP4 (H.264 codec)
- **Audio**: MP3, WAV, M4A (any format supported by Librosa)
- **Camera**: Any OpenCV-compatible camera device

## Performance Tips

- **Video Files**: Use shorter videos for faster processing
- **Live Camera**: Ensure good lighting for better keypoint detection
- **Recording**: Close other applications to free up system resources
- **Audio Sync**: Use high-quality audio files for better beat detection

## Examples

### Video File Processing
```bash
python src/main.py
# Select: 1 (Video file)
# Input: my_music_video.mp4
# Output: my_effects_video.mp4
```

### Live Camera with Audio Sync
```bash
python src/main.py
# Select: 2 (Live camera)
# Camera ID: 0
# Audio file: my_song.mp3
```

### Live Camera with Simulated Beats
```bash
python src/main.py
# Select: 2 (Live camera)
# Camera ID: 0
# Audio file: [leave empty for simulated beats]
```

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Troubleshooting

### Common Issues

1. **"Camera not accessible"**: Ensure camera is connected and not in use
2. **"File not found" error**: Ensure the input video path is correct
3. **Slow processing**: Try with shorter/lower resolution videos
4. **Audio extraction fails**: Ensure the video/audio file has a valid audio track

### Camera Issues

- **No camera detected**: Check camera connection and drivers
- **Camera in use**: Close other applications using the camera
- **Poor performance**: Ensure adequate lighting and close unnecessary programs

### Dependencies Issues

If you encounter issues with package installation:

```bash
# Update pip
pip install --upgrade pip

# Install packages individually
pip install opencv-python
pip install librosa
pip install numpy scipy matplotlib
```

## Example Output

The generator creates visually rich videos with:
- Beat-synchronized pulsing effects
- Motion-tracking visual elements  
- Dynamic interconnected meshes
- Rhythmic ambient effects
- Real-time beat detection indicators

Perfect for creating music videos, visual art, live performances, or enhancing any video content with rhythm-based effects!