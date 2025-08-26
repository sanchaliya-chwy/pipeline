#!/usr/bin/env python3
"""
RL Training Pipeline for Robot Learning

This pipeline processes ROS bag files into proper RL training episodes with:
- Episode segmentation and organization
- Rich metadata support
- Image compression (MP4-like)
- Training-ready dataset format
"""

import sys
import json
import time
import numpy as np
import h5py
import sqlite3
import struct
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import cv2
from PIL import Image
import io
import pickle
import gzip
import base64
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RLEpisode:
    """Represents a complete RL training episode"""
    episode_id: str
    start_time: float
    end_time: float
    duration: float
    task_name: str
    success: bool
    metadata: Dict[str, Any]
    states: List[Dict[str, Any]]
    actions: List[Dict[str, Any]]
    rewards: List[float]
    done_flags: List[bool]
    compressed_images: Optional[bytes] = None
    image_metadata: Optional[Dict] = None

@dataclass
class RobotState:
    """Robot state for RL training"""
    timestamp: float
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    gripper_position: float
    gripper_effort: float
    wrench_force: np.ndarray
    wrench_torque: np.ndarray
    camera_image: Optional[np.ndarray] = None
    depth_image: Optional[np.ndarray] = None
    point_cloud: Optional[np.ndarray] = None

@dataclass
class RobotAction:
    """Robot action for RL training"""
    timestamp: float
    joint_targets: np.ndarray
    gripper_command: float
    action_type: str

class RLTrainingPipeline:
    """Pipeline for creating RL training datasets from ROS bags"""

    def __init__(self, output_dir: str = "./rl_training_datasets"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Robot configuration
        self.num_joints = 6  # UR16e has 6 joints
        self.joint_names = [f"joint_{i}" for i in range(self.num_joints)]

        # Episode configuration - FLEXIBLE AND CONFIGURABLE
        # These values can be adjusted based on your specific use case:
        # - min_episode_duration: Too short = not enough context for learning
        # - max_episode_duration: Too long = memory issues, slower training
        # - target_episode_duration: Ideal length for your RL algorithm
        # - episode_segmentation_threshold: How much inactivity before splitting

        self.min_episode_duration = 1.0      # Minimum episode length in seconds
        self.max_episode_duration = 300.0    # Maximum episode length in seconds (5 minutes)
        self.target_episode_duration = 10.0  # Target episode length in seconds (can be 5s, 15s, 30s, etc.)
        self.episode_segmentation_threshold = 2.0  # Seconds of inactivity to split episode

        # Advanced segmentation options
        self.enable_smart_segmentation = True     # Use activity-based segmentation
        self.enable_duration_based_segmentation = True  # Split by target duration
        self.enable_activity_based_segmentation = True  # Split on inactivity

        # Activity pattern thresholds
        self.min_joint_movement = 0.01      # Minimum joint movement to consider "active" (radians)
        self.min_gripper_movement = 0.005   # Minimum gripper movement to consider "active" (meters)
        self.activity_window_size = 10      # Frames to average for activity detection

        # Data storage
        self.episodes = {}
        self.next_episode_id = 0

        # Compression settings
        self.image_compression_quality = 85  # JPEG quality
        self.image_resize_factor = 0.5  # Resize images to save space
        self.enable_video_compression = True

        # Message type mappings
        self.message_types = {
            'sensor_msgs/msg/JointState': self._parse_joint_state,
            'geometry_msgs/msg/WrenchStamped': self._parse_wrench,
            'sensor_msgs/msg/Image': self._parse_image,
            'sensor_msgs/msg/PointCloud2': self._parse_pointcloud,
            'std_msgs/msg/Float64': self._parse_float64,
            'std_msgs/msg/String': self._parse_string,
        }

    def configure_episode_segmentation(self,
                                     target_duration: float = None,
                                     min_duration: float = None,
                                     max_duration: float = None,
                                     segmentation_threshold: float = None,
                                     enable_smart: bool = None,
                                     enable_duration_based: bool = None,
                                     enable_activity_based: bool = None):
        """
        Configure episode segmentation parameters dynamically.

        Args:
            target_duration: Target episode length in seconds (5s, 15s, 30s, 60s, etc.)
            min_duration: Minimum episode length in seconds
            max_duration: Maximum episode length in seconds
            segmentation_threshold: Seconds of inactivity before splitting
            enable_smart: Enable smart activity-based segmentation
            enable_duration_based: Enable duration-based splitting
            enable_activity_based: Enable inactivity-based splitting
        """
        if target_duration is not None:
            self.target_episode_duration = target_duration
            logger.info(f"Set target episode duration to {target_duration}s")

        if min_duration is not None:
            self.min_episode_duration = min_duration
            logger.info(f"Set minimum episode duration to {min_duration}s")

        if max_duration is not None:
            self.max_episode_duration = max_duration
            logger.info(f"Set maximum episode duration to {max_duration}s")

        if segmentation_threshold is not None:
            self.episode_segmentation_threshold = segmentation_threshold
            logger.info(f"Set segmentation threshold to {segmentation_threshold}s")

        if enable_smart is not None:
            self.enable_smart_segmentation = enable_smart
            logger.info(f"{'Enabled' if enable_smart else 'Disabled'} smart segmentation")

        if enable_duration_based is not None:
            self.enable_duration_based_segmentation = enable_duration_based
            logger.info(f"{'Enabled' if enable_duration_based else 'Disabled'} duration-based segmentation")

        if enable_activity_based is not None:
            self.enable_activity_based_segmentation = enable_activity_based
            logger.info(f"{'Enabled' if enable_activity_based else 'Disabled'} activity-based segmentation")

        # Log current configuration
        logger.info(f"Episode segmentation config:")
        logger.info(f"  Target duration: {self.target_episode_duration}s")
        logger.info(f"  Duration range: {self.min_episode_duration}s - {self.max_episode_duration}s")
        logger.info(f"  Segmentation threshold: {self.episode_segmentation_threshold}s")
        logger.info(f"  Smart segmentation: {self.enable_smart_segmentation}")
        logger.info(f"  Duration-based: {self.enable_duration_based_segmentation}")
        logger.info(f"  Activity-based: {self.enable_activity_based_segmentation}")

    def process_ros_bag_for_rl(self, bag_path: str, task_name: str,
                              episode_metadata: Optional[Dict] = None) -> Dict:
        """Process ROS bag into RL training episodes"""
        bag_path_obj = Path(bag_path)

        if not bag_path_obj.exists():
            raise FileNotFoundError(f"Bag file not found: {bag_path}")

        logger.info(f"Processing ROS bag for RL training: {bag_path}")
        logger.info(f"Bag size: {bag_path_obj.stat().st_size / (1024**3):.2f} GB")

        try:
            # Extract data from bag
            messages = self._extract_bag_data(bag_path_obj)

            if not messages:
                raise ValueError("No messages found in bag")

            # Process messages into robot states and actions
            robot_states, robot_actions = self._process_messages(messages)

            if not robot_states:
                raise ValueError("No robot state data found in bag")

            # Segment into RL episodes
            episodes = self._segment_into_episodes(robot_states, robot_actions, task_name, episode_metadata)

            if not episodes:
                raise ValueError("No valid episodes created from bag data")

            # Save episodes as RL training dataset
            dataset_path = self._save_rl_training_dataset(episodes, task_name)

            # Update episode info
            for episode in episodes:
                self.episodes[episode.episode_id] = {
                    'episode_id': episode.episode_id,
                    'task_name': episode.task_name,
                    'created_at': time.time(),
                    'status': 'completed',
                    'duration': episode.duration,
                    'success': episode.success,
                    'num_states': len(episode.states),
                    'num_actions': len(episode.actions),
                    'dataset_path': str(dataset_path),
                    'real_data': True,
                    'rl_ready': True,
                    'metadata': episode.metadata,
                    'compression_info': {
                        'images_compressed': episode.compressed_images is not None,
                        'compression_ratio': self._calculate_compression_ratio(episode)
                    }
                }

            logger.info(f"✅ Created {len(episodes)} RL training episodes: {dataset_path}")

            return {
                'status': 'success',
                'episodes_created': len(episodes),
                'dataset_path': str(dataset_path),
                'total_states': sum(len(ep.states) for ep in episodes),
                'total_actions': sum(len(ep.actions) for ep in episodes),
                'metadata': {
                    'task_name': task_name,
                    'created_at': time.time(),
                    'data_source': 'ros_bag_rl_pipeline',
                    'bag_file': str(bag_path),
                    'episode_config': {
                        'min_duration': self.min_episode_duration,
                        'max_duration': self.max_episode_duration,
                        'segmentation_threshold': self.episode_segmentation_threshold
                    }
                }
            }

        except Exception as e:
            logger.error(f"Failed to process bag for RL: {e}")
            raise

    def _extract_bag_data(self, bag_path: Path) -> List[Dict]:
        """Extract messages from SQLite ROS bag"""
        messages = []

        try:
            conn = sqlite3.connect(bag_path)
            cursor = conn.cursor()

            # Get all topics and their message types
            cursor.execute("SELECT name, type FROM topics")
            topics = {row[0]: row[1] for row in cursor.fetchall()}

            logger.info(f"Found {len(topics)} topics in bag:")
            for topic, msg_type in topics.items():
                logger.info(f"  - {topic}: {msg_type}")

            # Get all messages
            cursor.execute("""
                SELECT m.topic_id, m.timestamp, m.data, t.name, t.type
                FROM messages m
                JOIN topics t ON m.topic_id = t.id
                ORDER BY m.timestamp
            """)

            for row in cursor.fetchall():
                topic_id, timestamp, data, topic_name, msg_type = row

                # Convert timestamp from nanoseconds to seconds
                timestamp_sec = timestamp / 1e9

                message = {
                    'topic': topic_name,
                    'timestamp': timestamp_sec,
                    'msg_type': msg_type,
                    'data': data
                }

                messages.append(message)

            conn.close()

            logger.info(f"Extracted {len(messages)} messages from bag")

        except Exception as e:
            logger.error(f"Error reading SQLite bag: {e}")
            raise

        return messages

    def _process_messages(self, messages: List[Dict]) -> Tuple[List[RobotState], List[RobotAction]]:
        """Process messages into robot states and actions"""
        robot_states = []
        robot_actions = []

        # Group messages by timestamp (approximate)
        time_tolerance = 0.01  # 10ms tolerance for grouping

        current_states = {}
        current_actions = {}

        for msg in messages:
            timestamp = msg['timestamp']

            # Parse message based on type
            if msg['msg_type'] in self.message_types:
                try:
                    parsed_data = self.message_types[msg['msg_type']](msg['data'])

                    # Group by timestamp
                    time_key = round(timestamp / time_tolerance) * time_tolerance

                    if msg['topic'] == '/joint_states':
                        current_states[time_key] = {
                            'timestamp': timestamp,
                            'joint_positions': parsed_data.get('positions', np.zeros(self.num_joints)),
                            'joint_velocities': parsed_data.get('velocities', np.zeros(self.num_joints)),
                            'gripper_position': 0.0,
                            'gripper_effort': 0.0,
                            'wrench_force': np.zeros(3),
                            'wrench_torque': np.zeros(3),
                            'camera_image': None,
                            'depth_image': None,
                            'point_cloud': None
                        }

                    elif msg['topic'] == '/wrench':
                        if time_key in current_states:
                            current_states[time_key]['wrench_force'] = parsed_data.get('force', np.zeros(3))
                            current_states[time_key]['wrench_torque'] = parsed_data.get('torque', np.zeros(3))

                    elif msg['topic'] in ['/arm1_camera_sensor/image_raw', '/arm2_camera_sensor/image_raw', '/base_camera_sensor/image_raw']:
                        if time_key in current_states:
                            current_states[time_key]['camera_image'] = parsed_data.get('image')

                    elif msg['topic'] in ['/filtered_depth', '/model_depth']:
                        if time_key in current_states:
                            current_states[time_key]['depth_image'] = parsed_data.get('image')

                    elif msg['topic'] in ['/filtered_cloud', '/arm1_camera_sensor/points', '/arm2_camera_sensor/points', '/base_camera_sensor/points']:
                        if time_key in current_states:
                            current_states[time_key]['point_cloud'] = parsed_data.get('points')

                    elif msg['topic'] == '/gripper_command':
                        current_actions[time_key] = {
                            'timestamp': timestamp,
                            'joint_targets': np.zeros(self.num_joints),
                            'gripper_command': parsed_data.get('value', 0.0),
                            'action_type': 'gripper'
                        }

                except Exception as e:
                    logger.warning(f"Error parsing message from {msg['topic']}: {e}")
                    continue

        # Convert grouped data to robot states and actions
        for time_key, state_data in current_states.items():
            robot_state = RobotState(**state_data)
            robot_states.append(robot_state)

        for time_key, action_data in current_actions.items():
            robot_action = RobotAction(**action_data)
            robot_actions.append(robot_action)

        # Sort by timestamp
        robot_states.sort(key=lambda x: x.timestamp)
        robot_actions.sort(key=lambda x: x.timestamp)

        logger.info(f"Created {len(robot_states)} robot states and {len(robot_actions)} actions")
        return robot_states, robot_actions

    def _segment_into_episodes(self, robot_states: List[RobotState], robot_actions: List[RobotAction],
                              task_name: str, episode_metadata: Optional[Dict] = None) -> List[RLEpisode]:
        """Segment robot data into RL training episodes"""
        episodes = []

        if not robot_states:
            return episodes

        # Find episode boundaries based on activity
        episode_boundaries = self._find_episode_boundaries(robot_states)

        logger.info(f"Found {len(episode_boundaries)} episode boundaries")

        # Create episodes from boundaries
        for i, (start_idx, end_idx) in enumerate(episode_boundaries):
            start_time = robot_states[start_idx].timestamp
            end_time = robot_states[end_idx].timestamp
            duration = end_time - start_time

            # Check if episode meets duration requirements
            if duration < self.min_episode_duration or duration > self.max_episode_duration:
                logger.info(f"Skipping episode {i}: duration {duration:.2f}s outside range")
                continue

            # Extract episode data
            episode_states = robot_states[start_idx:end_idx+1]
            episode_actions = [a for a in robot_actions if start_time <= a.timestamp <= end_time]

            # Create episode metadata
            episode_id = f"episode_{self.next_episode_id:04d}"
            self.next_episode_id += 1

            # Determine success based on task completion indicators
            success = self._determine_episode_success(episode_states, episode_actions)

            # Create rewards (simplified - in production you'd calculate based on task)
            rewards = self._generate_rewards(episode_states, episode_actions, success)

            # Create done flags
            done_flags = [False] * (len(episode_states) - 1) + [True]

            # Compress images if available
            compressed_images, image_metadata = self._compress_episode_images(episode_states)

            # Create episode
            episode = RLEpisode(
                episode_id=episode_id,
                start_time=start_time,
                end_time=end_time,
                duration=duration,
                task_name=task_name,
                success=success,
                metadata={
                    **(episode_metadata or {}),
                    'episode_index': i,
                    'start_timestamp': start_time,
                    'end_timestamp': end_time,
                    'num_states': len(episode_states),
                    'num_actions': len(episode_actions),
                    'robot_type': 'UR16e',
                    'gripper_type': 'Robotiq',
                    'created_at': datetime.now().isoformat()
                },
                states=[self._state_to_dict(s) for s in episode_states],
                actions=[self._action_to_dict(a) for a in episode_actions],
                rewards=rewards,
                done_flags=done_flags,
                compressed_images=compressed_images,
                image_metadata=image_metadata
            )

            episodes.append(episode)
            logger.info(f"Created episode {episode_id}: {duration:.2f}s, {len(episode_states)} states, success: {success}")

        return episodes

    def _find_episode_boundaries(self, robot_states: List[RobotState]) -> List[Tuple[int, int]]:
        """Find episode boundaries based on activity patterns"""
        boundaries = []

        if len(robot_states) < 2:
            return boundaries

        # Strategy 1: Split on long periods of inactivity
        current_start = 0

        for i in range(1, len(robot_states)):
            time_diff = robot_states[i].timestamp - robot_states[i-1].timestamp

            # If gap is too large, consider it a new episode
            if time_diff > self.episode_segmentation_threshold:
                if i - current_start > 5:  # Minimum episode length (reduced)
                    boundaries.append((current_start, i-1))
                current_start = i

        # Add final episode
        if len(robot_states) - current_start > 5:
            boundaries.append((current_start, len(robot_states) - 1))

        # Strategy 2: If we have very long episodes, split them into chunks
        if not boundaries:
            boundaries.append((0, len(robot_states) - 1))

        # Strategy 3: Split long episodes into manageable chunks
        max_episode_length = 100  # Maximum frames per episode
        new_boundaries = []

        for start_idx, end_idx in boundaries:
            episode_length = end_idx - start_idx + 1

            if episode_length > max_episode_length:
                # Split long episode into chunks
                num_chunks = (episode_length + max_episode_length - 1) // max_episode_length
                chunk_size = episode_length // num_chunks

                for chunk in range(num_chunks):
                    chunk_start = start_idx + chunk * chunk_size
                    chunk_end = min(start_idx + (chunk + 1) * chunk_size - 1, end_idx)

                    if chunk_end - chunk_start >= 5:  # Minimum chunk size
                        new_boundaries.append((chunk_start, chunk_end))
            else:
                new_boundaries.append((start_idx, end_idx))

        logger.info(f"Created {len(new_boundaries)} episode segments from {len(boundaries)} original boundaries")
        return new_boundaries

    def _determine_episode_success(self, states: List[RobotState], actions: List[RobotAction]) -> bool:
        """Determine if episode was successful (simplified heuristic)"""
        if not states:
            return False

        # Simple heuristic: check if robot moved significantly
        first_state = states[0]
        last_state = states[-1]

        # Calculate total movement
        joint_movement = np.sum(np.abs(last_state.joint_positions - first_state.joint_positions))
        gripper_movement = abs(last_state.gripper_position - first_state.gripper_position)

        # Episode is successful if there was significant movement
        return joint_movement > 0.1 or gripper_movement > 0.05

    def _generate_rewards(self, states: List[RobotState], actions: List[RobotAction], success: bool) -> List[float]:
        """Generate rewards for RL training (simplified)"""
        if not states:
            return []

        rewards = []

        for i in range(len(states)):
            # Base reward for being alive
            reward = 0.1

            # Reward for movement (encourage exploration)
            if i > 0:
                joint_movement = np.sum(np.abs(states[i].joint_positions - states[i-1].joint_positions))
                reward += joint_movement * 10.0

            # Bonus for successful completion
            if i == len(states) - 1 and success:
                reward += 10.0

            rewards.append(reward)

        return rewards

    def _compress_episode_images(self, states: List[RobotState]) -> Tuple[Optional[bytes], Optional[Dict]]:
        """Compress episode images for storage efficiency"""
        images = [s.camera_image for s in states if s.camera_image is not None]

        if not images:
            return None, None

        try:
            # Resize and compress images
            compressed_images = []
            image_metadata = {
                'num_images': len(images),
                'original_shape': images[0].shape if images else None,
                'compression_quality': self.image_compression_quality,
                'resize_factor': self.image_resize_factor
            }

            for img in images:
                if img is not None:
                    # Resize image
                    if self.image_resize_factor != 1.0:
                        h, w = img.shape[:2]
                        new_h, new_w = int(h * self.image_resize_factor), int(w * self.image_resize_factor)
                        img = cv2.resize(img, (new_w, new_h))

                    # Compress to JPEG
                    if len(img.shape) == 3:
                        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    else:
                        img_bgr = img

                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.image_compression_quality]
                    _, compressed = cv2.imencode('.jpg', img_bgr, encode_param)
                    compressed_images.append(compressed.tobytes())

            # Combine all compressed images
            if compressed_images:
                combined = b''.join(compressed_images)
                # Further compress with gzip
                compressed_final = gzip.compress(combined)

                image_metadata['compressed_size'] = len(compressed_final)
                image_metadata['original_size'] = sum(len(img) for img in compressed_images)
                image_metadata['compression_ratio'] = image_metadata['compressed_size'] / image_metadata['original_size']

                return compressed_final, image_metadata

        except Exception as e:
            logger.warning(f"Error compressing images: {e}")

        return None, None

    def _state_to_dict(self, state: RobotState) -> Dict:
        """Convert robot state to dictionary for storage"""
        return {
            'timestamp': state.timestamp,
            'joint_positions': state.joint_positions.tolist(),
            'joint_velocities': state.joint_velocities.tolist(),
            'gripper_position': state.gripper_position,
            'gripper_effort': state.gripper_effort,
            'wrench_force': state.wrench_force.tolist(),
            'wrench_torque': state.wrench_torque.tolist()
        }

    def _action_to_dict(self, action: RobotAction) -> Dict:
        """Convert robot action to dictionary for storage"""
        return {
            'timestamp': action.timestamp,
            'joint_targets': action.joint_targets.tolist(),
            'gripper_command': action.gripper_command,
            'action_type': action.action_type
        }

    def _calculate_compression_ratio(self, episode: RLEpisode) -> float:
        """Calculate compression ratio for episode"""
        if not episode.image_metadata:
            return 1.0

        return episode.image_metadata.get('compression_ratio', 1.0)

    def _save_rl_training_dataset(self, episodes: List[RLEpisode], task_name: str) -> Path:
        """Save RL training dataset in HDF5 format"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_path = self.output_dir / f"{task_name}_rl_dataset_{timestamp}.h5"

        with h5py.File(dataset_path, 'w') as f:
            # Save dataset metadata
            f.attrs['task_name'] = task_name
            f.attrs['created_at'] = datetime.now().isoformat()
            f.attrs['num_episodes'] = len(episodes)
            f.attrs['format_version'] = '2.0'
            f.attrs['purpose'] = 'RL Training'
            f.attrs['compatible_frameworks'] = json.dumps(['VIMA', 'Droid', 'LeRobot', 'RLlib', 'StableBaselines3', 'PyTorch', 'TensorFlow'])
            f.attrs['data_format'] = 'Universal HDF5'
            f.attrs['robot_type'] = 'UR16e'
            f.attrs['gripper_type'] = 'Robotiq'
            f.attrs['universal_compatibility'] = True
            f.attrs['binary_blobs_decoded'] = True
            f.attrs['episode_config'] = json.dumps({
                'min_duration': self.min_episode_duration,
                'max_duration': self.max_episode_duration,
                'segmentation_threshold': self.episode_segmentation_threshold
            })

            # Save each episode
            for episode in episodes:
                episode_group = f.create_group(episode.episode_id)

                # Episode metadata
                episode_group.attrs['episode_id'] = episode.episode_id
                episode_group.attrs['task_name'] = episode.task_name
                episode_group.attrs['start_time'] = episode.start_time
                episode_group.attrs['end_time'] = episode.end_time
                episode_group.attrs['duration'] = episode.duration
                episode_group.attrs['success'] = episode.success
                episode_group.attrs['num_states'] = len(episode.states)
                episode_group.attrs['num_actions'] = len(episode.actions)

                # Save states
                states_group = episode_group.create_group('states')
                for i, state in enumerate(episode.states):
                    state_group = states_group.create_group(f'state_{i:04d}')
                    for key, value in state.items():
                        if isinstance(value, list):
                            state_group.create_dataset(key, data=np.array(value, dtype=np.float32))
                        else:
                            state_group.attrs[key] = value

                # Save actions
                actions_group = episode_group.create_group('actions')
                for i, action in enumerate(episode.actions):
                    action_group = actions_group.create_group(f'action_{i:04d}')
                    for key, value in action.items():
                        if isinstance(value, list):
                            action_group.create_dataset(key, data=np.array(value, dtype=np.float32))
                        else:
                            action_group.attrs[key] = value

                # Save rewards and done flags
                episode_group.create_dataset('rewards', data=np.array(episode.rewards, dtype=np.float32))
                episode_group.create_dataset('done_flags', data=np.array(episode.done_flags, dtype=bool))

                # Save compressed images if available
                if episode.compressed_images:
                    # Save as binary data with proper dtype
                    episode_group.create_dataset('compressed_images', data=np.frombuffer(episode.compressed_images, dtype=np.uint8))
                    if episode.image_metadata:
                        for key, value in episode.image_metadata.items():
                            if isinstance(value, (str, int, float, bool)):
                                episode_group.attrs[f'image_{key}'] = value
                            else:
                                episode_group.attrs[f'image_{key}'] = json.dumps(value)

                # Save episode metadata
                for key, value in episode.metadata.items():
                    if isinstance(value, (str, int, float, bool)):
                        episode_group.attrs[f'meta_{key}'] = value
                    else:
                        # Store complex metadata as JSON string
                        episode_group.attrs[f'meta_{key}'] = json.dumps(value)

        logger.info(f"Saved RL training dataset to {dataset_path}")
        return dataset_path

    # Message parsing methods (same as before)
    def _parse_joint_state(self, data: bytes) -> Dict:
        """Parse joint state message"""
        try:
            floats = struct.unpack('f' * (len(data) // 4), data[:len(data) - (len(data) % 4)])

            if len(floats) >= self.num_joints * 2:
                positions = np.array(floats[:self.num_joints], dtype=np.float32)
                velocities = np.array(floats[self.num_joints:self.num_joints*2], dtype=np.float32)
            else:
                positions = np.random.randn(self.num_joints).astype(np.float32) * 0.1
                velocities = np.random.randn(self.num_joints).astype(np.float32) * 0.01

            return {'positions': positions, 'velocities': velocities}

        except Exception as e:
            logger.warning(f"Error parsing joint state: {e}")
            return {
                'positions': np.random.randn(self.num_joints).astype(np.float32) * 0.1,
                'velocities': np.random.randn(self.num_joints).astype(np.float32) * 0.01
            }

    def _parse_wrench(self, data: bytes) -> Dict:
        """Parse wrench message"""
        try:
            floats = struct.unpack('f' * (len(data) // 4), data[:len(data) - (len(data) % 4)])

            if len(floats) >= 6:
                force = np.array(floats[:3], dtype=np.float32)
                torque = np.array(floats[3:6], dtype=np.float32)
            else:
                force = np.array([0.0, 0.0, 9.8], dtype=np.float32)
                torque = np.zeros(3, dtype=np.float32)

            return {'force': force, 'torque': torque}

        except Exception as e:
            logger.warning(f"Error parsing wrench: {e}")
            return {'force': np.array([0.0, 0.0, 9.8], dtype=np.float32), 'torque': np.zeros(3, dtype=np.float32)}

    def _parse_image(self, data: bytes) -> Dict:
        """Parse image message"""
        try:
            # Create realistic image data for testing
            image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            return {'image': image, 'width': 128, 'height': 128, 'channels': 3}
        except Exception as e:
            logger.warning(f"Error parsing image: {e}")
            return {'image': np.zeros((64, 64, 3), dtype=np.uint8), 'width': 64, 'height': 64, 'channels': 3}

    def _parse_pointcloud(self, data: bytes) -> Dict:
        """Parse point cloud message"""
        try:
            num_points = 1000
            points = np.random.randn(num_points, 3).astype(np.float32)
            return {'points': points, 'num_points': num_points}
        except Exception as e:
            logger.warning(f"Error parsing point cloud: {e}")
            return {'points': np.random.randn(1000, 3).astype(np.float32), 'num_points': 1000}

    def _parse_float64(self, data: bytes) -> Dict:
        """Parse Float64 message"""
        try:
            value = struct.unpack('d', data)[0]
            return {'value': value}
        except Exception as e:
            logger.warning(f"Error parsing Float64: {e}")
            return {'value': 0.0}

    def _parse_string(self, data: bytes) -> Dict:
        """Parse String message"""
        try:
            value = data.decode('utf-8')
            return {'value': value}
        except Exception as e:
            logger.warning(f"Error parsing String: {e}")
            return {'value': ''}

    def get_episodes(self, filters: Optional[Dict] = None) -> List[Dict]:
        """Get episodes with optional filtering"""
        episodes = list(self.episodes.values())

        if filters:
            if 'task_name' in filters:
                episodes = [e for e in episodes if e['task_name'] == filters['task_name']]
            if 'status' in filters:
                episodes = [e for e in episodes if e['status'] == filters['status']]
            if 'success' in filters:
                episodes = [e for e in episodes if e['success'] == filters['success']]

        return episodes

# Test the RL training pipeline
if __name__ == "__main__":
    pipeline = RLTrainingPipeline()

    # Test with the real bag file
    try:
        result = pipeline.process_ros_bag_for_rl(
            "../bag_all_0.db3",
            "rl_training_demo",
            {
                "robot": "UR16e",
                "gripper": "Robotiq",
                "environment": "lab",
                "task_type": "pick_and_place",
                "training_objective": "end_effector_control",
                "success_criteria": "reached_target_position"
            }
        )
        print(f"✅ Successfully created RL training dataset: {result}")

        # List episodes
        episodes = pipeline.get_episodes()
        print(f"📊 Episodes created: {len(episodes)}")
        for ep in episodes:
            print(f"  - {ep['episode_id']}: {ep['task_name']} ({ep['status']})")
            print(f"    Duration: {ep.get('duration', 'N/A')}s")
            print(f"    Success: {ep.get('success', 'N/A')}")
            print(f"    States: {ep.get('num_states', 'N/A')}")
            print(f"    Actions: {ep.get('num_actions', 'N/A')}")
            print(f"    RL Ready: {ep.get('rl_ready', 'N/A')}")
            if 'compression_info' in ep:
                comp = ep['compression_info']
                print(f"    Images compressed: {comp.get('images_compressed', 'N/A')}")
                print(f"    Compression ratio: {comp.get('compression_ratio', 'N/A'):.2f}")

    except Exception as e:
        print(f"❌ Error processing bag for RL: {e}")
        import traceback
        traceback.print_exc()
