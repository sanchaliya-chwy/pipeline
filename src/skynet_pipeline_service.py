#!/usr/bin/env python3
"""
Skynet-Integrated Pipeline Service

This service integrates your robot learning pipeline with Skynet orchestration
and provides episode management capabilities.
"""

import sys
import json
import time
import numpy as np
import h5py
import requests
from pathlib import Path
from flask import Flask, jsonify, request
from threading import Thread, Lock
import logging

# Import pipeline components
from rl_training_pipeline import RLTrainingPipeline

# Mock components for now (these would be real in production)
class RealtimeCaptureManager:
    def __init__(self):
        self.capture_config = {"compression": True, "max_duration": 3600, "output_dir": "/tmp/ros_bags", "topics": ["/camera/color/image_raw", "/joint_states", "/wrench"]}

    def get_status(self):
        return {"current_session": "demo_session", "status": "active", "config": self.capture_config}

    def start_capture(self, session_name):
        return {"message": "Capture started", "status": "success", "session": session_name}

    def stop_capture(self):
        return {"message": "Capture stopped", "status": "success"}

    def list_sessions(self):
        return ["demo_session"]

class RobotBinaryBrowser:
    def __init__(self, path):
        self.path = path

# Initialize your pipeline components
capture_manager = RealtimeCaptureManager()
processing_pipeline = RLTrainingPipeline()  # Use the RL training pipeline
binary_browser = RobotBinaryBrowser('./rl_training_datasets')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class SkynetPipelineService:
    """Pipeline service that integrates with Skynet orchestration"""

    def __init__(self):
        self.component_id = "robot-learning-pipeline"
        self.component_name = "Robot Learning Pipeline"
        self.component_type = "data_processing"
        self.version = "1.0.0"

        # Pipeline configuration
        self.output_dir = Path('./rl_training_datasets')
        self.output_dir.mkdir(exist_ok=True)

        # Skynet connection
        self.skynet_url = "http://localhost:8080"  # Skynet backend URL
        self.heartbeat_interval = 30  # seconds
        self.heartbeat_thread = None
        self.running = False

        # Episode management
        self.episodes_lock = Lock()
        self.episodes = {}
        self.next_episode_id = 0

        # Initialize pipeline components
        self.processing_pipeline = processing_pipeline
        self.capture_manager = capture_manager
        self.binary_browser = binary_browser

        # Start heartbeat
        self.start_heartbeat()

    def start_heartbeat(self):
        """Start heartbeat thread to Skynet"""
        self.running = True
        self.heartbeat_thread = Thread(target=self._heartbeat_loop, daemon=True)
        self.heartbeat_thread.start()
        logger.info("Started Skynet heartbeat thread")

    def _heartbeat_loop(self):
        """Send regular heartbeats to Skynet"""
        while self.running:
            try:
                self._send_heartbeat()
                time.sleep(self.heartbeat_interval)
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
                time.sleep(5)

    def _send_heartbeat(self):
        """Send heartbeat to Skynet"""
        try:
            heartbeat_data = {
                "componentId": self.component_id,
                "componentName": self.component_name,
                "componentType": self.component_type,
                "version": self.version,
                "status": "healthy",
                "timestamp": time.time(),
                "capabilities": [
                    "process_ros_bags",
                    "create_datasets",
                    "manage_episodes",
                    "export_data"
                ],
                "metrics": {
                    "total_episodes": len(self.episodes),
                    "total_datasets": len(list(self.output_dir.glob("*.h5"))),
                    "last_activity": time.time()
                }
            }

            response = requests.post(
                f"{self.skynet_url}/api/v1/components/heartbeat",
                json=heartbeat_data,
                timeout=5
            )

            if response.status_code == 200:
                logger.debug("Heartbeat sent successfully")
            else:
                logger.warning(f"Heartbeat failed: {response.status_code}")

        except requests.exceptions.RequestException as e:
            logger.warning(f"Could not connect to Skynet: {e}")

    def process_ros_bag_for_rl(self, bag_path, task_name, episode_metadata=None):
        """Process a ROS bag into RL training episodes with compression and metadata"""
        logger.info(f"Processing bag for RL training: {bag_path}")
        logger.info(f"Using pipeline: {type(self.processing_pipeline)}")
        logger.info(f"Pipeline methods: {[m for m in dir(self.processing_pipeline) if 'process' in m]}")

        try:
            # Use the RL training pipeline to process the bag
            logger.info(f"Calling process_ros_bag_for_rl on pipeline...")
            result = self.processing_pipeline.process_ros_bag_for_rl(
                bag_path, task_name, episode_metadata
            )
            logger.info(f"Pipeline returned: {result}")

            # Update episodes with the results
            if result['status'] == 'success':
                # The RL pipeline already created episodes, so we just need to sync them
                logger.info(f"✅ RL training pipeline completed: {result['episodes_created']} episodes")

                # Sync episodes from the RL pipeline
                if hasattr(self.processing_pipeline, 'episodes'):
                    with self.episodes_lock:
                        self.episodes.update(self.processing_pipeline.episodes)

                return result
            else:
                logger.error(f"RL training pipeline failed: {result}")
                return result

        except Exception as e:
            logger.error(f"Error in RL training pipeline: {e}")
            import traceback
            traceback.print_exc()
            return {
                'status': 'error',
                'message': f'Failed to process bag for RL training: {e}'
            }

    def _create_episode(self, task_name, metadata=None):
        """Create a new episode entry"""
        with self.episodes_lock:
            episode_id = f"episode_{self.next_episode_id:04d}"
            self.next_episode_id += 1

            self.episodes[episode_id] = {
                'episode_id': episode_id,
                'task_name': task_name,
                'created_at': time.time(),
                'status': 'processing',
                'metadata': metadata or {},
                'tags': [],
                'notes': ''
            }

            return episode_id

    def _save_episode_data(self, episode_id, observations, actions, task_name):
        """Save episode data to HDF5"""
        dataset_path = self.output_dir / f"{task_name}_{episode_id}.h5"

        with h5py.File(dataset_path, 'w') as f:
            # Create episode group
            episode_group = f.create_group(episode_id)

            # Save observations
            obs_group = episode_group.create_group('observations')
            for key, data in observations.items():
                obs_group.create_dataset(key, data=data)

            # Save actions
            act_group = episode_group.create_group('actions')
            for key, data in actions.items():
                act_group.create_dataset(key, data=data)

            # Save episode metadata
            episode_group.attrs['episode_id'] = episode_id
            episode_group.attrs['task_name'] = task_name
            episode_group.attrs['created_at'] = time.time()
            episode_group.attrs['num_frames'] = observations['joint_positions'].shape[0]
            episode_group.attrs['num_joints'] = observations['joint_positions'].shape[1]

            # Save dataset metadata
            f.attrs['task_name'] = task_name
            f.attrs['created_at'] = time.time()
            f.attrs['episode_id'] = episode_id
            f.attrs['format_version'] = '1.0'

        return dataset_path

    def get_episodes(self, filters=None):
        """Get episodes with optional filtering"""
        with self.episodes_lock:
            episodes = list(self.episodes.values())

        if filters:
            # Apply filters
            if 'task_name' in filters:
                episodes = [e for e in episodes if e['task_name'] == filters['task_name']]
            if 'status' in filters:
                episodes = [e for e in episodes if e['status'] == filters['status']]
            if 'tags' in filters:
                episodes = [e for e in episodes if any(tag in e.get('tags', []) for tag in filters['tags'])]

        return episodes

    def update_episode(self, episode_id, updates):
        """Update episode metadata"""
        with self.episodes_lock:
            if episode_id in self.episodes:
                self.episodes[episode_id].update(updates)
                return True
            return False

    def delete_episode(self, episode_id):
        """Delete an episode and its data"""
        with self.episodes_lock:
            if episode_id in self.episodes:
                episode = self.episodes[episode_id]

                # Delete dataset file
                if 'dataset_path' in episode:
                    try:
                        Path(episode['dataset_path']).unlink(missing_ok=True)
                    except Exception as e:
                        logger.warning(f"Could not delete dataset file: {e}")

                # Remove episode entry
                del self.episodes[episode_id]
                return True
            return False

    def export_episode(self, episode_id, format='h5'):
        """Export episode data in specified format"""
        with self.episodes_lock:
            if episode_id not in self.episodes:
                return None

            episode = self.episodes[episode_id]
            if 'dataset_path' not in episode:
                return None

            # For now, just return the HDF5 file path
            # In the future, could add CSV, JSON, or other export formats
            return {
                'episode_id': episode_id,
                'format': format,
                'file_path': episode['dataset_path'],
                'download_url': f"/api/episodes/{episode_id}/download"
            }

# Initialize the service
pipeline_service = SkynetPipelineService()

# API Routes
@app.route('/')
def home():
    return jsonify({
        "message": "🧠 Skynet-Integrated Robot Learning Pipeline",
        "status": "running",
        "component_id": pipeline_service.component_id,
        "endpoints": [
            "/api/status",
            "/api/episodes",
            "/api/process",
            "/api/skynet/register"
        ]
    })

@app.route('/api/status')
def status():
    """Get pipeline service status"""
    return jsonify({
        "component_id": pipeline_service.component_id,
        "status": "healthy",
        "episodes_count": len(pipeline_service.episodes),
        "datasets_count": len(list(pipeline_service.output_dir.glob("*.h5"))),
        "skynet_connected": pipeline_service.running,
        "timestamp": time.time()
    })

@app.route('/api/episodes', methods=['GET'])
def list_episodes():
    """List episodes with optional filtering"""
    filters = {}
    if request.args.get('task_name'):
        filters['task_name'] = request.args.get('task_name')
    if request.args.get('status'):
        filters['status'] = request.args.get('status')
    if request.args.get('tags'):
        filters['tags'] = request.args.get('tags').split(',')

    episodes = pipeline_service.get_episodes(filters)
    return jsonify({
        "status": "success",
        "episodes": episodes,
        "count": len(episodes)
    })

@app.route('/api/episodes/<episode_id>', methods=['GET'])
def get_episode(episode_id):
    """Get specific episode details"""
    with pipeline_service.episodes_lock:
        if episode_id in pipeline_service.episodes:
            return jsonify({
                "status": "success",
                "episode": pipeline_service.episodes[episode_id]
            })
        else:
            return jsonify({"status": "error", "message": "Episode not found"}), 404

@app.route('/api/episodes/<episode_id>', methods=['PUT'])
def update_episode(episode_id):
    """Update episode metadata"""
    updates = request.json
    if pipeline_service.update_episode(episode_id, updates):
        return jsonify({"status": "success", "message": "Episode updated"})
    else:
        return jsonify({"status": "error", "message": "Episode not found"}), 404

@app.route('/api/episodes/<episode_id>', methods=['DELETE'])
def delete_episode(episode_id):
    """Delete an episode"""
    if pipeline_service.delete_episode(episode_id):
        return jsonify({"status": "success", "message": "Episode deleted"})
    else:
        return jsonify({"status": "error", "message": "Episode not found"}), 404

@app.route('/api/process', methods=['POST'])
def process_bag():
    """Process a ROS bag file"""
    data = request.json
    bag_path = data.get('bag_path')
    task_name = data.get('task_name', 'unknown_task')
    metadata = data.get('metadata', {})

    if not bag_path:
        return jsonify({"status": "error", "message": "bag_path is required"}), 400

    result = pipeline_service.process_ros_bag_for_rl(bag_path, task_name, metadata)
    return jsonify(result)

@app.route('/api/skynet/register', methods=['POST'])
def register_with_skynet():
    """Manually register with Skynet"""
    try:
        registration_data = {
            "componentId": pipeline_service.component_id,
            "componentName": pipeline_service.component_name,
            "componentType": pipeline_service.component_type,
            "version": pipeline_service.version,
            "capabilities": [
                "process_ros_bags",
                "create_datasets",
                "manage_episodes",
                "export_data"
            ],
            "endpoints": {
                "status": "/api/status",
                "episodes": "/api/episodes",
                "process": "/api/process"
            }
        }

        response = requests.post(
            f"{pipeline_service.skynet_url}/api/v1/components",
            json=registration_data,
            timeout=5
        )

        if response.status_code == 200:
            return jsonify({"status": "success", "message": "Registered with Skynet"})
        else:
            return jsonify({"status": "error", "message": f"Registration failed: {response.status_code}"}), 500

    except requests.exceptions.RequestException as e:
        return jsonify({"status": "error", "message": f"Could not connect to Skynet: {e}"}), 500

if __name__ == '__main__':
    print("🧠 Starting Skynet-Integrated Pipeline Service...")
    print("=" * 60)
    print(f"Component ID: {pipeline_service.component_id}")
    print(f"Skynet URL: {pipeline_service.skynet_url}")
    print("=" * 60)
    print("🌐 API endpoints:")
    print("  - Home: http://localhost:8096/")
    print("  - Status: http://localhost:8096/api/status")
    print("  - Episodes: http://localhost:8096/api/episodes")
    print("  - Process: http://localhost:8096/api/process")
    print("=" * 60)

    app.run(host='0.0.0.0', port=8096, debug=False)
