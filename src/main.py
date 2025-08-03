import cv2
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os
import random
import string
import math
import time
import threading
import queue
from typing import List, Tuple, Dict, Optional

# Configure OpenCV to handle display backend issues
os.environ['QT_QPA_PLATFORM'] = 'xcb'  # Force X11 backend instead of Wayland
cv2.setNumThreads(1)  # Prevent threading issues

class BeatSyncedVideoGenerator:
    def __init__(self, input_video_path: str, output_path: str = "output_beat_synced.mp4"):
        """
        Initialize the beat-synced video effect generator.
        
        Args:
            input_video_path: Path to input video file
            output_path: Path for output video file
        """
        self.input_video_path = input_video_path
        self.output_path = output_path
        
        # Video properties
        self.cap = cv2.VideoCapture(input_video_path)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Audio analysis
        self.audio_data = None
        self.sr = 22050
        self.beat_times = []
        self.beat_frames = []
        self.onset_strength = None
        
        # Visual elements
        self.keypoints_history = []
        self.visual_elements = []
        self.connections = []
        self.ambient_squares = []
        
        # ORB detector for keypoint detection
        self.orb = cv2.ORB_create(nfeatures=50)
        
        # Lucas-Kanade optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Colors for visual elements
        self.colors = [
            (255, 100, 100), (100, 255, 100), (100, 100, 255),
            (255, 255, 100), (255, 100, 255), (100, 255, 255),
            (200, 150, 100), (150, 200, 100), (100, 150, 200)
        ]
        
        print(f"Initialized video generator:")
        print(f"  Resolution: {self.width}x{self.height}")
        print(f"  FPS: {self.fps}")
        print(f"  Total frames: {self.total_frames}")
    
    def extract_audio_features(self):
        """Extract audio from video and analyze beats."""
        print("Extracting audio features...")
        
        # Extract audio using librosa
        self.audio_data, self.sr = librosa.load(self.input_video_path, sr=self.sr)
        
        # Beat tracking
        tempo, beats = librosa.beat.beat_track(
            y=self.audio_data, 
            sr=self.sr, 
            hop_length=512
        )
        
        # Convert beat times to frame indices
        self.beat_times = librosa.frames_to_time(beats, sr=self.sr)
        self.beat_frames = [int(t * self.fps) for t in self.beat_times]
        
        # Onset strength for visual intensity
        self.onset_strength = librosa.onset.onset_strength(
            y=self.audio_data, 
            sr=self.sr
        )
        
        print(f"  Detected {len(self.beat_times)} beats")
        print(f"  Tempo: {tempo:.1f} BPM")
    
    def detect_keypoints_and_flow(self, frame, prev_frame=None, prev_points=None):
        """Detect ORB keypoints and track with optical flow."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if prev_frame is None or prev_points is None:
            # Initial keypoint detection
            keypoints = self.orb.detect(gray, None)
            points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
            return points.reshape(-1, 1, 2), gray
        
        # Track existing points with optical flow
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        
        try:
            next_points, status, error = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_points, None, **self.lk_params
            )
            
            # Keep only good points
            good_new = next_points[status == 1]
            good_old = prev_points[status == 1]
            
            # Add new keypoints if we have too few
            if len(good_new) < 20:
                new_keypoints = self.orb.detect(gray, None)
                if new_keypoints:
                    new_points = np.array([kp.pt for kp in new_keypoints[:10]], dtype=np.float32)
                    good_new = np.vstack([good_new, new_points.reshape(-1, 1, 2)])
            
            return good_new, gray
            
        except Exception as e:
            # Fallback to new detection
            keypoints = self.orb.detect(gray, None)
            points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
            return points.reshape(-1, 1, 2), gray
    
    def create_visual_element(self, position, beat_intensity=1.0, element_type='square'):
        """Create a visual element at given position."""
        return {
            'position': position,
            'size': random.randint(20, 60) * beat_intensity,
            'color': random.choice(self.colors),
            'type': element_type,
            'life': 60,  # frames
            'pulse_phase': random.random() * 2 * math.pi,
            'label': random.choice(string.ascii_uppercase + string.digits),
            'jitter_offset': [0, 0],
            'velocity': [random.uniform(-2, 2), random.uniform(-2, 2)]
        }
    
    def update_visual_elements(self, frame_idx, is_beat=False, beat_intensity=1.0):
        """Update all visual elements."""
        # Update existing elements
        for element in self.visual_elements[:]:
            element['life'] -= 1
            element['pulse_phase'] += 0.2
            
            # Add jitter to labels
            element['jitter_offset'] = [
                random.uniform(-3, 3) * beat_intensity,
                random.uniform(-3, 3) * beat_intensity
            ]
            
            # Move ambient elements
            if element['type'] == 'ambient':
                element['position'][0] += element['velocity'][0]
                element['position'][1] += element['velocity'][1]
                
                # Bounce off edges
                if element['position'][0] < 0 or element['position'][0] > self.width:
                    element['velocity'][0] *= -1
                if element['position'][1] < 0 or element['position'][1] > self.height:
                    element['velocity'][1] *= -1
            
            # Remove expired elements
            if element['life'] <= 0:
                self.visual_elements.remove(element)
        
        # Add ambient squares during silent periods
        if not is_beat and random.random() < 0.02:
            ambient_pos = [random.randint(50, self.width-50), random.randint(50, self.height-50)]
            ambient_element = self.create_visual_element(ambient_pos, 0.5, 'ambient')
            self.visual_elements.append(ambient_element)
    
    def create_connections(self):
        """Create dynamic connections between visual elements."""
        self.connections = []
        elements_pos = [elem['position'] for elem in self.visual_elements]
        
        for i, pos1 in enumerate(elements_pos):
            for j, pos2 in enumerate(elements_pos[i+1:], i+1):
                distance = np.linalg.norm(np.array(pos1) - np.array(pos2))
                if distance < 200:  # Connect nearby elements
                    self.connections.append({
                        'start': pos1,
                        'end': pos2,
                        'strength': max(0.1, 1.0 - distance / 200),
                        'color': random.choice(self.colors)
                    })
    
    def draw_visual_elements(self, frame, beat_intensity=1.0):
        """Draw all visual elements on the frame."""
        overlay = frame.copy()
        
        # Draw connections first (behind elements)
        for conn in self.connections:
            alpha = int(conn['strength'] * 100 * beat_intensity)
            color = tuple(int(c * alpha / 255) for c in conn['color'])
            cv2.line(overlay, 
                    tuple(map(int, conn['start'])), 
                    tuple(map(int, conn['end'])), 
                    color, 2)
        
        # Draw visual elements
        for element in self.visual_elements:
            pos = element['position']
            size = element['size']
            color = element['color']
            
            # Pulsing effect
            pulse = 1.0 + 0.3 * math.sin(element['pulse_phase']) * beat_intensity
            current_size = int(size * pulse)
            
            # Draw square
            top_left = (int(pos[0] - current_size//2), int(pos[1] - current_size//2))
            bottom_right = (int(pos[0] + current_size//2), int(pos[1] + current_size//2))
            
            # Make squares semi-transparent
            alpha = 0.7
            square_overlay = overlay.copy()
            cv2.rectangle(square_overlay, top_left, bottom_right, color, -1)
            overlay = cv2.addWeighted(overlay, 1-alpha, square_overlay, alpha, 0)
            
            # Draw border
            cv2.rectangle(overlay, top_left, bottom_right, 
                         tuple(min(255, c + 50) for c in color), 2)
            
            # Draw jittering label
            label_pos = (
                int(pos[0] + element['jitter_offset'][0]),
                int(pos[1] + element['jitter_offset'][1])
            )
            cv2.putText(overlay, element['label'], label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return overlay
    
    def process_video(self):
        """Process the entire video with beat-synced effects."""
        print("Processing video with beat-synced effects...")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.width, self.height))
        
        frame_idx = 0
        prev_frame = None
        prev_points = None
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Check if current frame is a beat
            is_beat = frame_idx in self.beat_frames
            
            # Calculate beat intensity from onset strength
            time_idx = min(int(frame_idx * len(self.onset_strength) / self.total_frames), 
                          len(self.onset_strength) - 1)
            beat_intensity = min(3.0, self.onset_strength[time_idx] / np.mean(self.onset_strength))
            
            # Detect keypoints and optical flow
            current_points, gray = self.detect_keypoints_and_flow(frame, prev_frame, prev_points)
            
            # Add visual elements on beats at keypoint locations
            if is_beat and len(current_points) > 0:
                # Add elements at keypoints
                for point in current_points[:5]:  # Limit to 5 elements per beat
                    pos = [float(point[0][0]), float(point[0][1])]
                    element = self.create_visual_element(pos, beat_intensity)
                    self.visual_elements.append(element)
            
            # Update visual elements
            self.update_visual_elements(frame_idx, is_beat, beat_intensity)
            
            # Create connections between elements
            self.create_connections()
            
            # Draw all visual effects
            result_frame = self.draw_visual_elements(frame, beat_intensity)
            
            # Add beat indicator
            if is_beat:
                cv2.circle(result_frame, (50, 50), int(30 * beat_intensity), 
                          (0, 255, 255), -1)
                cv2.putText(result_frame, "BEAT", (70, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # Add frame info
            cv2.putText(result_frame, f"Frame: {frame_idx}/{self.total_frames}", 
                       (10, self.height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            out.write(result_frame)
            
            # Update for next iteration
            prev_frame = frame.copy()
            prev_points = current_points
            frame_idx += 1
            
            # Progress indicator
            if frame_idx % 100 == 0:
                progress = (frame_idx / self.total_frames) * 100
                print(f"  Progress: {progress:.1f}%")
        
        # Cleanup
        self.cap.release()
        out.release()
        print(f"Video processing complete! Output saved to: {self.output_path}")
    
    def generate_effect_video(self):
        """Main method to generate the beat-synced effect video."""
        try:
            self.extract_audio_features()
            self.process_video()
            return True
        except Exception as e:
            print(f"Error generating effect video: {e}")
            return False

class LiveCameraEffectGenerator:
    def __init__(self, camera_id=0, audio_file=None, headless=False):
        """
        Initialize the live camera effect generator.
        
        Args:
            camera_id: Camera device ID (0 for default camera)
            audio_file: Optional audio file for beat detection (if None, uses microphone)
            headless: Run without display window (for recording only)
        """
        self.camera_id = camera_id
        self.audio_file = audio_file
        self.headless = headless
        
        # Initialize camera
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open camera {camera_id}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        # Audio processing
        self.audio_data = None
        self.sr = 22050
        self.beat_times = []
        self.current_beat_intensity = 1.0
        self.last_beat_time = 0
        
        # Visual elements
        self.visual_elements = []
        self.connections = []
        self.frame_count = 0
        self.start_time = time.time()
        
        # Computer vision
        self.orb = cv2.ORB_create(nfeatures=30)
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        self.colors = [
            (255, 100, 100), (100, 255, 100), (100, 100, 255),
            (255, 255, 100), (255, 100, 255), (100, 255, 255),
            (200, 150, 100), (150, 200, 100), (100, 150, 200)
        ]
        
        # Audio processing thread
        self.audio_queue = queue.Queue()
        self.running = False
        
        print(f"Initialized live camera generator:")
        print(f"  Camera: {camera_id}")
        print(f"  Resolution: {self.width}x{self.height}")
        print(f"  FPS: {self.fps}")
        print(f"  Headless mode: {headless}")

    def load_audio_file(self):
        """Load and analyze audio file for beat detection."""
        if self.audio_file and os.path.exists(self.audio_file):
            print(f"Loading audio file: {self.audio_file}")
            self.audio_data, self.sr = librosa.load(self.audio_file, sr=self.sr)
            
            # Beat tracking
            tempo, beats = librosa.beat.beat_track(
                y=self.audio_data, 
                sr=self.sr, 
                hop_length=512
            )
            
            self.beat_times = librosa.frames_to_time(beats, sr=self.sr)
            print(f"  Detected {len(self.beat_times)} beats")
            print(f"  Tempo: {tempo:.1f} BPM")
            return True
        return False
    
    def detect_beat_realtime(self, current_time):
        """Detect if current time corresponds to a beat."""
        if not self.beat_times:
            # Simple beat simulation if no audio file
            beat_interval = 0.5  # 120 BPM
            return (current_time % beat_interval) < 0.1
        
        # Check if current time is close to any beat time
        for beat_time in self.beat_times:
            if abs(current_time - beat_time) < 0.1:
                if current_time - self.last_beat_time > 0.2:  # Avoid duplicate beats
                    self.last_beat_time = current_time
                    return True
        return False
    
    def create_visual_element(self, position, beat_intensity=1.0, element_type='square'):
        """Create a visual element at given position."""
        return {
            'position': position,
            'size': random.randint(15, 40) * beat_intensity,
            'color': random.choice(self.colors),
            'type': element_type,
            'life': 45,  # frames (1.5 seconds at 30fps)
            'pulse_phase': random.random() * 2 * math.pi,
            'label': random.choice(string.ascii_uppercase + string.digits),
            'jitter_offset': [0, 0],
            'velocity': [random.uniform(-1.5, 1.5), random.uniform(-1.5, 1.5)]
        }
    
    def update_visual_elements(self, is_beat=False, beat_intensity=1.0):
        """Update all visual elements."""
        # Update existing elements
        for element in self.visual_elements[:]:
            element['life'] -= 1
            element['pulse_phase'] += 0.15
            
            # Add jitter to labels
            element['jitter_offset'] = [
                random.uniform(-2, 2) * beat_intensity,
                random.uniform(-2, 2) * beat_intensity
            ]
            
            # Move ambient elements
            if element['type'] == 'ambient':
                element['position'][0] += element['velocity'][0]
                element['position'][1] += element['velocity'][1]
                
                # Bounce off edges
                if element['position'][0] < 0 or element['position'][0] > self.width:
                    element['velocity'][0] *= -1
                if element['position'][1] < 0 or element['position'][1] > self.height:
                    element['velocity'][1] *= -1
            
            # Remove expired elements
            if element['life'] <= 0:
                self.visual_elements.remove(element)
        
        # Add ambient squares during non-beat periods
        if not is_beat and random.random() < 0.01:
            ambient_pos = [random.randint(50, self.width-50), random.randint(50, self.height-50)]
            ambient_element = self.create_visual_element(ambient_pos, 0.4, 'ambient')
            self.visual_elements.append(ambient_element)
    
    def create_connections(self):
        """Create dynamic connections between visual elements."""
        self.connections = []
        elements_pos = [elem['position'] for elem in self.visual_elements]
        
        for i, pos1 in enumerate(elements_pos):
            for j, pos2 in enumerate(elements_pos[i+1:], i+1):
                distance = np.linalg.norm(np.array(pos1) - np.array(pos2))
                if distance < 150:  # Connect nearby elements
                    self.connections.append({
                        'start': pos1,
                        'end': pos2,
                        'strength': max(0.1, 1.0 - distance / 150),
                        'color': random.choice(self.colors)
                    })
    
    def draw_visual_elements(self, frame, beat_intensity=1.0):
        """Draw all visual elements on the frame."""
        overlay = frame.copy()
        
        # Draw connections first (behind elements)
        for conn in self.connections:
            alpha = int(conn['strength'] * 80 * beat_intensity)
            color = tuple(int(c * alpha / 255) for c in conn['color'])
            cv2.line(overlay, 
                    tuple(map(int, conn['start'])), 
                    tuple(map(int, conn['end'])), 
                    color, 2)
        
        # Draw visual elements
        for element in self.visual_elements:
            pos = element['position']
            size = element['size']
            color = element['color']
            
            # Pulsing effect
            pulse = 1.0 + 0.3 * math.sin(element['pulse_phase']) * beat_intensity
            current_size = int(size * pulse)
            
            # Draw square
            top_left = (int(pos[0] - current_size//2), int(pos[1] - current_size//2))
            bottom_right = (int(pos[0] + current_size//2), int(pos[1] + current_size//2))
            
            # Make squares semi-transparent
            alpha = 0.6
            square_overlay = overlay.copy()
            cv2.rectangle(square_overlay, top_left, bottom_right, color, -1)
            overlay = cv2.addWeighted(overlay, 1-alpha, square_overlay, alpha, 0)
            
            # Draw border
            cv2.rectangle(overlay, top_left, bottom_right, 
                         tuple(min(255, c + 40) for c in color), 2)
            
            # Draw jittering label
            label_pos = (
                int(pos[0] + element['jitter_offset'][0]),
                int(pos[1] + element['jitter_offset'][1])
            )
            cv2.putText(overlay, element['label'], label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return overlay
    
    def process_live_camera(self, record_output=False, output_path="live_camera_effects.mp4", duration=None):
        """Process live camera feed with real-time effects."""
        if self.headless:
            print("Starting headless camera processing...")
            print("Processing will run for specified duration or until interrupted")
        else:
            print("Starting live camera processing...")
            print("Press 'q' to quit, 'r' to toggle recording, 'b' to simulate beat")
        
        # Load audio file if provided
        audio_loaded = self.load_audio_file()
        if not audio_loaded:
            print("No audio file loaded - using simulated beats")
        
        # Setup video writer for recording
        video_writer = None
        recording = record_output or self.headless  # Always record in headless mode
        
        if recording:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            if self.headless and not output_path.endswith('.mp4'):
                output_path = f"headless_effects_{int(time.time())}.mp4"
            video_writer = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))
            print(f"Recording enabled: {output_path}")
        
        self.running = True
        prev_frame = None
        prev_points = None
        start_processing_time = time.time()
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read from camera")
                    break
                
                # Check duration limit for headless mode
                if duration and (time.time() - start_processing_time) > duration:
                    print(f"Duration limit ({duration}s) reached")
                    break
                
                self.frame_count += 1
                current_time = time.time() - self.start_time
                
                # Detect beats
                is_beat = self.detect_beat_realtime(current_time)
                
                # Calculate beat intensity (simulate audio analysis)
                if is_beat:
                    self.current_beat_intensity = random.uniform(1.5, 3.0)
                else:
                    self.current_beat_intensity = max(0.5, self.current_beat_intensity * 0.95)
                
                # Detect keypoints and optical flow with proper error handling
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_frame is None or prev_points is None or len(prev_points) == 0:
                    # Initial keypoint detection
                    keypoints = self.orb.detect(gray, None)
                    if keypoints:
                        current_points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
                        if len(current_points) > 0:
                            current_points = current_points.reshape(-1, 1, 2)
                        else:
                            current_points = np.empty((0, 1, 2), dtype=np.float32)
                    else:
                        current_points = np.empty((0, 1, 2), dtype=np.float32)
                else:
                    # Track with optical flow
                    try:
                        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                        
                        # Ensure prev_points is properly shaped
                        if len(prev_points.shape) == 2 and prev_points.shape[1] == 2:
                            prev_points = prev_points.reshape(-1, 1, 2)
                        
                        if len(prev_points) > 0:
                            next_points, status, error = cv2.calcOpticalFlowPyrLK(
                                prev_gray, gray, prev_points, None, **self.lk_params
                            )
                            
                            # Keep only good points - handle empty arrays
                            if len(status) > 0:
                                good_mask = status.flatten() == 1
                                if np.any(good_mask):
                                    good_points = next_points[good_mask]
                                else:
                                    good_points = np.empty((0, 1, 2), dtype=np.float32)
                            else:
                                good_points = np.empty((0, 1, 2), dtype=np.float32)
                            
                            # Add new keypoints if needed
                            if len(good_points) < 15:
                                new_keypoints = self.orb.detect(gray, None)
                                if new_keypoints:
                                    new_points = np.array([kp.pt for kp in new_keypoints[:10]], dtype=np.float32)
                                    if len(new_points) > 0:
                                        new_points = new_points.reshape(-1, 1, 2)
                                        if len(good_points) > 0:
                                            current_points = np.vstack([good_points, new_points])
                                        else:
                                            current_points = new_points
                                    else:
                                        current_points = good_points
                                else:
                                    current_points = good_points
                            else:
                                current_points = good_points
                        else:
                            # No previous points, detect new ones
                            keypoints = self.orb.detect(gray, None)
                            if keypoints:
                                current_points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
                                if len(current_points) > 0:
                                    current_points = current_points.reshape(-1, 1, 2)
                                else:
                                    current_points = np.empty((0, 1, 2), dtype=np.float32)
                            else:
                                current_points = np.empty((0, 1, 2), dtype=np.float32)
                            
                    except Exception as e:
                        if not self.headless:
                            print(f"Optical flow error: {e}")
                        # Fallback to new detection
                        keypoints = self.orb.detect(gray, None)
                        if keypoints:
                            current_points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
                            if len(current_points) > 0:
                                current_points = current_points.reshape(-1, 1, 2)
                            else:
                                current_points = np.empty((0, 1, 2), dtype=np.float32)
                        else:
                            current_points = np.empty((0, 1, 2), dtype=np.float32)
                
                # Add visual elements on beats - with safe array access
                if is_beat and len(current_points) > 0:
                    # Ensure points are properly shaped
                    if len(current_points.shape) == 3 and current_points.shape[1] == 1:
                        points_to_use = current_points[:3]  # Limit to 3 elements per beat
                        for point in points_to_use:
                            if len(point) > 0 and len(point[0]) >= 2:
                                pos = [float(point[0][0]), float(point[0][1])]
                                element = self.create_visual_element(pos, self.current_beat_intensity)
                                self.visual_elements.append(element)
                    elif len(current_points.shape) == 2 and current_points.shape[1] >= 2:
                        points_to_use = current_points[:3]  # Limit to 3 elements per beat
                        for point in points_to_use:
                            if len(point) >= 2:
                                pos = [float(point[0]), float(point[1])]
                                element = self.create_visual_element(pos, self.current_beat_intensity)
                                self.visual_elements.append(element)
                
                # Update visual elements
                self.update_visual_elements(is_beat, self.current_beat_intensity)
                
                # Create connections
                self.create_connections()
                
                # Draw effects
                result_frame = self.draw_visual_elements(frame, self.current_beat_intensity)
                
                # Add beat indicator
                if is_beat:
                    cv2.circle(result_frame, (30, 30), int(20 * self.current_beat_intensity), 
                              (0, 255, 255), -1)
                
                # Add UI info
                if not self.headless:
                    cv2.putText(result_frame, f"FPS: {self.fps} | Elements: {len(self.visual_elements)} | Points: {len(current_points)}", 
                               (10, self.height - 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    
                    if recording:
                        cv2.putText(result_frame, "REC", (self.width - 60, 25),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    cv2.putText(result_frame, "Press 'q' to quit, 'r' to record, 'b' for beat", 
                               (10, self.height - 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Display frame with proper error handling (only if not headless)
                if not self.headless:
                    try:
                        cv2.imshow('Live Beat-Synced Effects', result_frame)
                    except Exception as e:
                        print(f"Display error: {e}")
                        print("Switching to headless mode...")
                        self.headless = True
                
                # Record if enabled
                if recording and video_writer:
                    video_writer.write(result_frame)
                
                # Handle keyboard input (only if not headless)
                if not self.headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        if recording:
                            recording = False
                            if video_writer:
                                video_writer.release()
                                video_writer = None
                            print("Recording stopped")
                        else:
                            recording = True
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            timestamp = int(time.time())
                            output_path = f"live_effects_{timestamp}.mp4"
                            video_writer = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))
                            print(f"Recording started: {output_path}")
                    elif key == ord('b'):
                        # Simulate beat with safe array access
                        if len(current_points) > 0:
                            points_to_use = current_points[:2]  # Limit to 2 elements
                            for point in points_to_use:
                                try:
                                    if len(current_points.shape) == 3 and len(point) > 0 and len(point[0]) >= 2:
                                        pos = [float(point[0][0]), float(point[0][1])]
                                    elif len(current_points.shape) == 2 and len(point) >= 2:
                                        pos = [float(point[0]), float(point[1])]
                                    else:
                                        continue
                                    element = self.create_visual_element(pos, 2.0)
                                    self.visual_elements.append(element)
                                except (IndexError, ValueError) as e:
                                    if not self.headless:
                                        print(f"Point access error: {e}")
                                    continue
                else:
                    # Headless mode - just wait a bit to maintain frame rate
                    time.sleep(1.0 / self.fps)
                
                # Progress indicator for headless mode
                if self.headless and self.frame_count % 100 == 0:
                    elapsed = time.time() - start_processing_time
                    print(f"Processed {self.frame_count} frames in {elapsed:.1f}s")
                
                # Update for next iteration - ensure proper format
                prev_frame = frame.copy()
                prev_points = current_points.copy() if len(current_points) > 0 else None
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Unexpected error in camera processing: {e}")
        finally:
            self.cleanup(video_writer)
    
    def cleanup(self, video_writer=None):
        """Clean up resources."""
        self.running = False
        if video_writer:
            video_writer.release()
        self.cap.release()
        cv2.destroyAllWindows()
        print("Camera effects stopped")

def main():
    """Main function to run the beat-synced video generator."""
    print("🎶 Beat-Synced Video Effect Generator 🎶")
    print("=====================================")
    
    # Choose input mode
    print("Select input mode:")
    print("1. Video file")
    print("2. Live camera")
    
    mode = input("Enter choice (1 or 2): ").strip()
    
    if mode == "2":
        # Live camera mode
        print("\n📹 Live Camera Mode")
        print("==================")
        
        camera_id = input("Enter camera ID (0 for default, 1 for external): ").strip()
        camera_id = int(camera_id) if camera_id.isdigit() else 0
        
        audio_file = input("Enter audio file path for beat sync (optional): ").strip()
        if audio_file and not os.path.exists(audio_file):
            print("Audio file not found - using simulated beats")
            audio_file = None
        
        try:
            generator = LiveCameraEffectGenerator(camera_id, audio_file)
            generator.process_live_camera()
        except Exception as e:
            print(f"Error with camera: {e}")
            print("Make sure your camera is connected and not in use by another application")
    
    else:
        # Video file mode (original functionality)
        print("\n🎥 Video File Mode")
        print("==================")
        
        input_path = input("Enter path to input video file: ").strip()
        
        if not os.path.exists(input_path):
            print(f"Error: File '{input_path}' not found!")
            return
        
        output_path = input("Enter output path (press Enter for default 'output_beat_synced.mp4'): ").strip()
        if not output_path:
            output_path = "output_beat_synced.mp4"
        
        generator = BeatSyncedVideoGenerator(input_path, output_path)
        
        success = generator.generate_effect_video()
        
        if success:
            print("\n🎉 Success! Your beat-synced video is ready!")
            print(f"📁 Output file: {output_path}")
            print("\n✨ Features added:")
            print("  🎵 Beat detection and synchronization")
            print("  🔍 ORB keypoint detection")
            print("  📈 Lucas-Kanade optical flow tracking")
            print("  🟦 Dynamic pulsing squares")
            print("  🔤 Jittering alphanumeric labels")
            print("  🕸️  Reactive connection mesh")
            print("  🧊 Ambient square spawns")
        else:
            print("\n❌ Error occurred during processing. Please check your input file.")

if __name__ == "__main__":
    main()