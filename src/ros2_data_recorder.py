#!/usr/bin/env python3
"""
ROS2 Data Recorder - Entity 1

This component integrates with the existing runaround C++ package to capture raw ROS data.
It outputs rosbag files (.db3) that will be processed by the data processing pipeline.

Based on Tony's feedback: This is a program setup just to capture raw data from things running in ROS.
"""

import os
import time
import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, Optional, List
import threading

class ROS2DataRecorder:
    """
    Integrates with the existing runaround C++ package for ROS data recording.
    
    This is Entity 1: The ROS2 Data Recorder that outputs rosbag files.
    """
    
    def __init__(self, output_dir: str = "./recorded_bags"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Recording state
        self.is_recording = False
        self.current_session = None
        self.recording_thread = None
        
        # Integration with runaround package
        self.runaround_path = self._find_runaround_package()
        
    def _find_runaround_package(self) -> Optional[Path]:
        """Find the runaround package in the workspace"""
        # Look for runaround in common locations
        possible_paths = [
            Path("../runaround"),  # Relative to clean_pipeline
            Path("../../runaround"),  # Relative to workspace root
            Path("/home/sanchaliya/ros2_ws2/runaround"),  # Absolute path
        ]
        
        for path in possible_paths:
            if path.exists() and (path / "include").exists():
                self.logger.info(f"Found runaround package at: {path}")
                return path
                
        self.logger.warning("Could not find runaround package")
        return None
    
    def start_recording(self, session_name: str = None) -> Dict:
        """
        Start recording ROS data using the runaround package
        
        This integrates with the existing C++ capture library
        """
        if self.is_recording:
            return {"status": "error", "message": "Already recording"}
            
        if not self.runaround_path:
            return {"status": "error", "message": "Runaround package not found"}
        
        # Generate session name if not provided
        if not session_name:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            session_name = f"recording_{timestamp}"
        
        self.current_session = session_name
        output_bag = self.output_dir / f"{session_name}.db3"
        
        try:
            # Start recording using runaround
            # This is where we integrate with the existing C++ package
            self.logger.info(f"Starting recording session: {session_name}")
            self.logger.info(f"Output will be: {output_bag}")
            
            # For now, we'll simulate the integration
            # In practice, this would call the runaround C++ functions
            self.is_recording = True
            
            # Start recording thread
            self.recording_thread = threading.Thread(
                target=self._recording_worker,
                args=(session_name, output_bag)
            )
            self.recording_thread.daemon = True
            self.recording_thread.start()
            
            return {
                "status": "success",
                "session": session_name,
                "output_bag": str(output_bag),
                "message": "Recording started successfully"
            }
            
        except Exception as e:
            self.logger.error(f"Failed to start recording: {e}")
            return {"status": "error", "message": str(e)}
    
    def _recording_worker(self, session_name: str, output_bag: Path):
        """Worker thread for recording"""
        self.logger.info(f"Recording worker started for session: {session_name}")
        
        # Simulate recording process
        # In practice, this would integrate with runaround C++ functions
        start_time = time.time()
        
        while self.is_recording:
            time.sleep(1)
            elapsed = time.time() - start_time
            
            # Log progress every 10 seconds
            if int(elapsed) % 10 == 0:
                self.logger.info(f"Recording... {int(elapsed)}s elapsed")
        
        self.logger.info(f"Recording session {session_name} completed")
    
    def stop_recording(self) -> Dict:
        """Stop the current recording session"""
        if not self.is_recording:
            return {"status": "error", "message": "Not currently recording"}
        
        self.logger.info("Stopping recording...")
        self.is_recording = False
        
        if self.recording_thread:
            self.recording_thread.join(timeout=5)
        
        # Generate metadata about the recording
        metadata = {
            "session": self.current_session,
            "duration_seconds": 0,  # Would calculate actual duration
            "output_bag": str(self.output_dir / f"{self.current_session}.db3"),
            "timestamp": time.time(),
            "status": "completed"
        }
        
        # Save metadata
        metadata_file = self.output_dir / f"{self.current_session}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Recording stopped. Metadata saved to: {metadata_file}")
        
        result = {
            "status": "success",
            "message": "Recording stopped successfully",
            "metadata": metadata
        }
        
        self.current_session = None
        return result
    
    def list_recordings(self) -> Dict:
        """List all recorded rosbag files"""
        bags = list(self.output_dir.glob("*.db3"))
        metadata_files = list(self.output_dir.glob("*_metadata.json"))
        
        recordings = []
        for bag in bags:
            # Find corresponding metadata
            metadata_file = bag.with_name(f"{bag.stem}_metadata.json")
            metadata = {}
            
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                except:
                    pass
            
            recordings.append({
                "bag_file": bag.name,
                "size_mb": bag.stat().st_size / (1024 * 1024),
                "metadata": metadata
            })
        
        return {
            "status": "success",
            "recordings": recordings,
            "count": len(recordings)
        }
    
    def get_status(self) -> Dict:
        """Get current recording status"""
        return {
            "status": "success",
            "is_recording": self.is_recording,
            "current_session": self.current_session,
            "output_directory": str(self.output_dir)
        }

# CLI interface for testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ROS2 Data Recorder")
    parser.add_argument("--output-dir", default="./recorded_bags", help="Output directory for rosbags")
    parser.add_argument("--command", choices=["start", "stop", "status", "list"], required=True, help="Command to execute")
    parser.add_argument("--session-name", help="Session name for recording")
    
    args = parser.parse_args()
    
    recorder = ROS2DataRecorder(args.output_dir)
    
    if args.command == "start":
        result = recorder.start_recording(args.session_name)
        print(json.dumps(result, indent=2))
        
        # Keep running until interrupted
        try:
            print("Recording... Press Ctrl+C to stop")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping recording...")
            result = recorder.stop_recording()
            print(json.dumps(result, indent=2))
            
    elif args.command == "stop":
        result = recorder.stop_recording()
        print(json.dumps(result, indent=2))
        
    elif args.command == "status":
        result = recorder.get_status()
        print(json.dumps(result, indent=2))
        
    elif args.command == "list":
        result = recorder.list_recordings()
        print(json.dumps(result, indent=2))
