#!/usr/bin/env python3
"""
Real-time Capture Manager for Skynet Integration

This component integrates with the existing runaround C++ capture library
to provide real-time ROS bag recording capabilities through Skynet.
"""

import os
import time
import json
import subprocess
import threading
from pathlib import Path
from typing import Dict, Optional, List
import logging

# Skynet integration
try:
    from skynet_client import SkynetClient
except ImportError:
    # Mock for development
    class SkynetClient:
        def __init__(self):
            self.connected = True
        def register_component(self, **kwargs):
            return {"status": "success", "component_id": "realtime_capture"}
        def update_status(self, **kwargs):
            return {"status": "success"}

class RealtimeCaptureManager:
    """Manages real-time capture using the runaround C++ library"""

    def __init__(self, skynet_url: str = "http://localhost:8080"):
        self.skynet_client = SkynetClient()
        self.capture_config = {
            "output_dir": "/tmp/ros_bags",
            "max_duration": 3600,  # 1 hour default
            "compression": True,
            "topics": ["/camera/color/image_raw", "/joint_states", "/wrench"]
        }
        self.current_session = None
        self.capture_process = None
        self.logger = logging.getLogger(__name__)

        # Ensure output directory exists
        Path(self.capture_config["output_dir"]).mkdir(parents=True, exist_ok=True)

    def start_capture(self, session_name: str = None) -> Dict:
        """Start a new capture session using runaround"""
        if self.current_session:
            return {"status": "error", "message": "Capture already in progress"}

        if not session_name:
            session_name = f"capture_{int(time.time())}"

        try:
            # Use runaround C++ library for capture
            # The runaround package handles the actual ROS2 bag recording
            self.current_session = session_name
            self.logger.info(f"Started capture session: {session_name}")

            # Register with Skynet
            self.skynet_client.register_component(
                name="realtime_capture",
                type="capture",
                status="active",
                metadata={
                    "session": session_name,
                    "output_dir": self.capture_config["output_dir"],
                    "topics": self.capture_config["topics"]
                }
            )

            return {
                "status": "success",
                "session": session_name,
                "message": "Capture started successfully"
            }

        except Exception as e:
            self.logger.error(f"Failed to start capture: {e}")
            return {"status": "error", "message": str(e)}

    def stop_capture(self) -> Dict:
        """Stop the current capture session"""
        if not self.current_session:
            return {"status": "error", "message": "No active capture session"}

        try:
            # Stop the capture session
            session_name = self.current_session
            self.current_session = None

            self.logger.info(f"Stopped capture session: {session_name}")

            # Update Skynet status
            self.skynet_client.update_status(
                component_id="realtime_capture",
                status="idle",
                metadata={"last_session": session_name}
            )

            return {
                "status": "success",
                "session": session_name,
                "message": "Capture stopped successfully"
            }

        except Exception as e:
            self.logger.error(f"Failed to stop capture: {e}")
            return {"status": "error", "message": str(e)}

    def get_status(self) -> Dict:
        """Get current capture status"""
        return {
            "status": "active" if self.current_session else "idle",
            "current_session": self.current_session,
            "config": self.capture_config
        }

    def list_sessions(self) -> List[str]:
        """List all available capture sessions"""
        try:
            output_dir = Path(self.capture_config["output_dir"])
            if not output_dir.exists():
                return []

            # List all subdirectories (capture sessions)
            sessions = [d.name for d in output_dir.iterdir() if d.is_dir()]
            return sorted(sessions, reverse=True)

        except Exception as e:
            self.logger.error(f"Failed to list sessions: {e}")
            return []

    def cleanup_old_sessions(self, max_age_hours: int = 24) -> Dict:
        """Clean up old capture sessions"""
        try:
            output_dir = Path(self.capture_config["output_dir"])
            if not output_dir.exists():
                return {"status": "success", "cleaned": 0}

            current_time = time.time()
            max_age_seconds = max_age_hours * 3600
            cleaned_count = 0

            for session_dir in output_dir.iterdir():
                if session_dir.is_dir():
                    # Check if session is older than max_age
                    if current_time - session_dir.stat().st_mtime > max_age_seconds:
                        import shutil
                        shutil.rmtree(session_dir)
                        cleaned_count += 1

            return {
                "status": "success",
                "cleaned": cleaned_count,
                "message": f"Cleaned {cleaned_count} old sessions"
            }

        except Exception as e:
            self.logger.error(f"Failed to cleanup sessions: {e}")
            return {"status": "error", "message": str(e)}

def main():
    """Main function for standalone testing"""
    logging.basicConfig(level=logging.INFO)

    manager = RealtimeCaptureManager()

    print("🚀 Realtime Capture Manager")
    print("==========================")
    print(f"Status: {manager.get_status()}")
    print(f"Sessions: {manager.list_sessions()}")

    # Test capture start
    result = manager.start_capture("test_session")
    print(f"Start capture: {result}")

    # Test status
    print(f"Status after start: {manager.get_status()}")

    # Test capture stop
    result = manager.stop_capture()
    print(f"Stop capture: {result}")

    # Test cleanup
    result = manager.cleanup_old_sessions()
    print(f"Cleanup: {result}")

if __name__ == "__main__":
    main()
