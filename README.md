# Beat-Synced Video Effect Generator

A powerful offline video effect generator that transforms any input video into an animated, beat-synced visual experience using computer vision and audio processing.

## Features

🎶 **Beat Detection**: Uses Librosa to detect audio beats and trigger dynamic visuals  
🔍 **ORB Keypoint Detection**: Identifies key features in video frames  
📈 **Lucas-Kanade Optical Flow**: Tracks motion and places animated elements  
🧠 **Dynamic Labels**: Alphanumeric labels that jitter and move with motion  
🕸️ **Reactive Mesh**: Dynamic lines connecting visual elements  
🧊 **Ambient Effects**: Square spawns during silent periods  
🎥 **Offline Processing**: No internet required, all processing done locally  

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

### Basic Usage

Run the main script and follow the prompts:

```bash
python src/main.py
```

The script will ask for:
- Input video file path
- Output video file path (optional, defaults to `output_beat_synced.mp4`)

### Programmatic Usage

```python
from src.main import BeatSyncedVideoGenerator

# Create generator
generator = BeatSyncedVideoGenerator("input_video.mp4", "output_video.mp4")

# Generate beat-synced video
success = generator.generate_effect_video()
```

## How It Works

1. **Audio Extraction**: Extracts audio from the input video using Librosa
2. **Beat Detection**: Analyzes the audio to identify beats and tempo
3. **Visual Processing**: 
   - Detects ORB keypoints in each frame
   - Tracks motion using Lucas-Kanade optical flow
   - Places pulsing squares at keypoint locations on beats
   - Adds jittering alphanumeric labels
   - Creates dynamic connections between nearby elements
   - Spawns ambient squares during silent periods
4. **Synchronization**: Aligns visual effects with detected beats
5. **Output**: Renders the final beat-synced video

## Visual Effects

- **Pulsing Squares**: Semi-transparent colored squares that pulse with the beat
- **Jittering Labels**: Alphanumeric characters that move with intensity
- **Dynamic Connections**: Lines that connect nearby visual elements
- **Beat Indicators**: Visual feedback showing when beats are detected
- **Ambient Elements**: Floating squares during quiet sections
- **Optical Flow Tracking**: Elements follow motion in the video

## File Structure

```
Blob-Tracking/
├── src/
│   └── main.py          # Main video effect generator
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── LICENSE             # GPL v3 License
```

## Requirements

- Python 3.8+
- FFmpeg (for video processing)
- Sufficient RAM for video processing (recommended 4GB+)

## Supported Formats

- **Input**: MP4, AVI, MOV, MKV (any format supported by OpenCV)
- **Output**: MP4 (H.264 codec)

## Performance Tips

- Use shorter videos for faster processing
- Lower resolution videos process faster
- Ensure sufficient disk space for output files

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Troubleshooting

### Common Issues

1. **"File not found" error**: Ensure the input video path is correct
2. **Slow processing**: Try with a shorter or lower resolution video
3. **Audio extraction fails**: Ensure the video has an audio track
4. **Output video corruption**: Check available disk space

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

Perfect for creating music videos, visual art, or enhancing any video content with rhythm-based effects!