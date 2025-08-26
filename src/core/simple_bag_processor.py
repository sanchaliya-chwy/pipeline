#!/usr/bin/env python3
"""
🤖 SIMPLE BAG PROCESSOR FOR ROBOT LEARNING
==========================================
Processes bag_all_0.db3 into robot-understandable format WITHOUT cv_bridge dependency.

Creates ROBOT BINARY FORMATS:
- HDF5 for structured robot data
- JSON metadata for episode information
- Compatible with robot learning frameworks
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import h5py
from dataclasses import dataclass
from datetime import datetime

# ROS2 imports (minimal set)
try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import JointState
    from control_msgs.msg import JointTrajectoryControllerState
except ImportError as e:
    print(f"❌ ROS2 dependencies missing: {e}")
    print("📦 Install: pip install rosbag2-py rclpy")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class RobotDataPoint:
    """Single robot data point for ML training"""
    timestamp: float
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    action_positions: np.ndarray
    episode_id: str

class SimpleBagProcessor:
    """Simple bag processor focusing on robot state data"""
    
    def __init__(self, bag_path: str, output_dir: str = "robot_dataset_binary"):
        self.bag_path = Path(bag_path)
        self.output_dir = Path(output_dir)
        
        # Create output structure
        self.output_dir.mkdir(exist_ok=True)
        
        # Episode tracking
        self.robot_data: List[RobotDataPoint] = []
        self.episodes: List[Dict] = []
        
        # Robot learning parameters
        self.episode_duration = 10.0  # seconds
        
        logger.info(f"🤖 Simple Bag Processor initialized")
        logger.info(f"📁 Input bag: {self.bag_path}")
        logger.info(f"📦 Output: {self.output_dir}")
        
    def process_bag(self) -> None:
        """Process ROS bag into robot learning data"""
        logger.info("🔄 Processing ROS bag for robot data extraction...")
        
        # Open bag
        storage_options = rosbag2_py.StorageOptions(uri=str(self.bag_path), storage_id='sqlite3')
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format='cdr',
            output_serialization_format='cdr'
        )
        
        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)
        
        # Get topic metadata
        topic_types = reader.get_all_topics_and_types()
        type_map = {topic.name: topic.type for topic in topic_types}
        
        logger.info(f"📊 Found {len(topic_types)} topics in bag")
        
        # Focus on key robot topics
        key_topics = [topic for topic in type_map.keys() if 
                     '/joint_states' in topic or 
                     'controller/state' in topic or
                     'arm' in topic and 'state' in topic]
        
        logger.info(f"🎯 Processing {len(key_topics)} robot-relevant topics:")
        for topic in key_topics:
            logger.info(f"   📡 {topic}")
        
        # Process messages
        episode_start_time = None
        episode_count = 0
        current_episode_data = []
        
        total_messages = 0
        
        while reader.has_next():
            (topic, data, timestamp) = reader.read_next()
            total_messages += 1
            
            if total_messages % 10000 == 0:
                logger.info(f"📊 Processed {total_messages} messages...")
            
            # Convert timestamp to seconds
            time_sec = timestamp * 1e-9
            
            # Start new episode if needed
            if episode_start_time is None:
                episode_start_time = time_sec
                episode_count += 1
                logger.info(f"🎬 Starting episode {episode_count}")
            
            # Check if episode should end
            if time_sec - episode_start_time > self.episode_duration:
                if current_episode_data:
                    self._finalize_episode(episode_count, current_episode_data, episode_start_time)
                current_episode_data = []
                episode_start_time = time_sec
                episode_count += 1
                logger.info(f"🎬 Starting episode {episode_count}")
            
            # Process only robot-relevant messages
            if topic in key_topics:
                try:
                    msg_type = get_message(type_map[topic])
                    msg = deserialize_message(data, msg_type)
                    robot_data = self._process_robot_message(topic, msg, time_sec, f"episode_{episode_count:06d}")
                    if robot_data:
                        current_episode_data.append(robot_data)
                except Exception as e:
                    if total_messages % 1000 == 0:  # Only log occasionally
                        logger.warning(f"⚠️ Failed to process {topic}: {e}")
                    continue
        
        # Finalize last episode
        if current_episode_data:
            self._finalize_episode(episode_count, current_episode_data, episode_start_time)
        
        logger.info(f"✅ Processed {total_messages} messages from bag")
        logger.info(f"🎬 Created {len(self.episodes)} episodes")
        
    def _process_robot_message(self, topic: str, msg: Any, timestamp: float, episode_id: str) -> Optional[RobotDataPoint]:
        """Process robot-relevant ROS message"""
        
        # Joint States (primary robot observations)
        if topic == '/joint_states':
            try:
                if hasattr(msg, 'position'):
                    joint_pos = np.array(msg.position, dtype=np.float32)
                    joint_vel = np.array(msg.velocity, dtype=np.float32) if msg.velocity else np.zeros_like(joint_pos)
                    
                    return RobotDataPoint(
                        timestamp=timestamp,
                        joint_positions=joint_pos,
                        joint_velocities=joint_vel,
                        action_positions=joint_pos,  # Use current positions as basic actions
                        episode_id=episode_id
                    )
            except Exception as e:
                logger.warning(f"⚠️ Joint state processing error: {e}")
        
        # Controller states (robot actions)
        elif 'controller/state' in topic and 'arm' in topic:
            try:
                if hasattr(msg, 'desired') and hasattr(msg.desired, 'positions'):
                    desired_pos = np.array(msg.desired.positions, dtype=np.float32)
                    actual_pos = np.array(msg.actual.positions, dtype=np.float32) if hasattr(msg, 'actual') and hasattr(msg.actual, 'positions') else desired_pos
                    
                    return RobotDataPoint(
                        timestamp=timestamp,
                        joint_positions=actual_pos,
                        joint_velocities=np.zeros_like(actual_pos),
                        action_positions=desired_pos,
                        episode_id=episode_id
                    )
            except Exception as e:
                logger.warning(f"⚠️ Controller state processing error: {e}")
        
        return None
    
    def _finalize_episode(self, episode_id: int, episode_data: List[RobotDataPoint], start_time: float) -> None:
        """Finalize episode and add to dataset"""
        if len(episode_data) < 10:  # Need minimum data points
            logger.warning(f"⚠️ Episode {episode_id} too short ({len(episode_data)} points), skipping")
            return
        
        # Sort by timestamp
        episode_data.sort(key=lambda x: x.timestamp)
        
        # Create episode metadata
        episode_info = {
            'episode_id': f"episode_{episode_id:06d}",
            'start_time': start_time,
            'end_time': episode_data[-1].timestamp,
            'duration': episode_data[-1].timestamp - start_time,
            'num_datapoints': len(episode_data),
            'topics_used': ['joint_states', 'controller_states']
        }
        
        self.episodes.append(episode_info)
        self.robot_data.extend(episode_data)
        
        logger.info(f"✅ Episode {episode_id} finalized: {len(episode_data)} datapoints, {episode_info['duration']:.2f}s")
    
    def save_robot_binary_format(self) -> None:
        """Save data in robot-understandable binary HDF5 format"""
        logger.info("💾 Saving robot binary dataset...")
        
        if not self.robot_data:
            logger.warning("⚠️ No robot data to save")
            return
        
        # Create HDF5 file for robot learning
        hdf5_path = self.output_dir / "robot_learning_dataset.h5"
        
        with h5py.File(hdf5_path, 'w') as f:
            # Dataset-level metadata
            f.attrs['dataset_name'] = 'robot_learning_bag_all_0'
            f.attrs['source_bag'] = str(self.bag_path)
            f.attrs['created_at'] = datetime.now().isoformat()
            f.attrs['num_episodes'] = len(self.episodes)
            f.attrs['num_datapoints'] = len(self.robot_data)
            f.attrs['format_version'] = 'robot_binary_v1.0'
            f.attrs['compatible_frameworks'] = ['LeRobot', 'VIMA', 'DROID', 'PyTorch', 'JAX']
            
            # Organize data by episodes
            episodes_group = f.create_group('episodes')
            
            for episode_info in self.episodes:
                episode_id = episode_info['episode_id']
                episode_data = [dp for dp in self.robot_data if dp.episode_id == episode_id]
                
                if not episode_data:
                    continue
                
                # Create episode group
                ep_group = episodes_group.create_group(episode_id)
                
                # Episode metadata
                ep_group.attrs['start_time'] = episode_info['start_time']
                ep_group.attrs['duration'] = episode_info['duration']
                ep_group.attrs['num_frames'] = len(episode_data)
                
                # Collect arrays with padding for variable sizes
                timestamps = np.array([dp.timestamp for dp in episode_data], dtype=np.float64)
                
                # Find max dimensions
                max_joints = max(len(dp.joint_positions) for dp in episode_data)
                
                # Pad arrays to same size
                joint_positions = []
                joint_velocities = []
                action_positions = []
                
                for dp in episode_data:
                    # Pad joint positions
                    jp = dp.joint_positions
                    if len(jp) < max_joints:
                        jp = np.pad(jp, (0, max_joints - len(jp)), 'constant', constant_values=0)
                    joint_positions.append(jp[:max_joints])
                    
                    # Pad joint velocities
                    jv = dp.joint_velocities
                    if len(jv) < max_joints:
                        jv = np.pad(jv, (0, max_joints - len(jv)), 'constant', constant_values=0)
                    joint_velocities.append(jv[:max_joints])
                    
                    # Pad action positions
                    ap = dp.action_positions
                    if len(ap) < max_joints:
                        ap = np.pad(ap, (0, max_joints - len(ap)), 'constant', constant_values=0)
                    action_positions.append(ap[:max_joints])
                
                # Convert to numpy arrays
                joint_positions = np.array(joint_positions, dtype=np.float32)
                joint_velocities = np.array(joint_velocities, dtype=np.float32)
                action_positions = np.array(action_positions, dtype=np.float32)
                
                # Save robot observations
                obs_group = ep_group.create_group('observations')
                obs_group.create_dataset('timestamps', data=timestamps, compression='gzip')
                obs_group.create_dataset('joint_positions', data=joint_positions, compression='gzip')
                obs_group.create_dataset('joint_velocities', data=joint_velocities, compression='gzip')
                
                # Save robot actions
                actions_group = ep_group.create_group('actions')
                actions_group.create_dataset('timestamps', data=timestamps, compression='gzip')
                actions_group.create_dataset('positions', data=action_positions, compression='gzip')
                
                logger.info(f"   💾 Saved {episode_id}: {len(episode_data)} frames")
        
        logger.info(f"✅ Robot binary dataset saved: {hdf5_path}")
        
        # Also save Parquet format for compatibility
        self._save_parquet_format()
        
    def _save_parquet_format(self) -> None:
        """Save in Parquet format for compatibility with LeRobot"""
        logger.info("📋 Saving Parquet format...")
        
        try:
            # Prepare data for Parquet
            parquet_data = []
            
            for dp in self.robot_data:
                row = {
                    'episode_id': dp.episode_id,
                    'timestamp': dp.timestamp,
                    'joint_positions': dp.joint_positions.tolist(),
                    'joint_velocities': dp.joint_velocities.tolist(),
                    'action_positions': dp.action_positions.tolist(),
                }
                parquet_data.append(row)
            
            # Save observations
            df = pd.DataFrame(parquet_data)
            parquet_path = self.output_dir / "robot_observations.parquet"
            df.to_parquet(parquet_path, compression='snappy')
            
            logger.info(f"✅ Parquet format saved: {parquet_path}")
            
        except Exception as e:
            logger.warning(f"⚠️ Parquet save failed: {e}")
    
    def save_metadata(self) -> None:
        """Save dataset metadata"""
        logger.info("📝 Creating metadata...")
        
        # Dataset summary
        metadata = {
            "dataset_info": {
                "name": "robot_learning_bag_all_0",
                "description": "Robot learning dataset from bag_all_0.db3 - ROBOT BINARY FORMAT",
                "source_bag": str(self.bag_path),
                "created_at": datetime.now().isoformat(),
                "format_type": "robot_binary",
                "compatible_frameworks": ["LeRobot", "VIMA", "DROID", "PyTorch", "JAX", "TensorFlow"]
            },
            "episodes": self.episodes,
            "statistics": {
                "num_episodes": len(self.episodes),
                "total_datapoints": len(self.robot_data),
                "avg_episode_duration": np.mean([ep['duration'] for ep in self.episodes]) if self.episodes else 0,
                "total_duration": sum([ep['duration'] for ep in self.episodes])
            },
            "data_format": {
                "observations": {
                    "joint_positions": {"shape": "variable", "dtype": "float32", "description": "Robot joint positions"},
                    "joint_velocities": {"shape": "variable", "dtype": "float32", "description": "Robot joint velocities"},
                    "timestamps": {"dtype": "float64", "description": "UNIX timestamps"}
                },
                "actions": {
                    "positions": {"shape": "variable", "dtype": "float32", "description": "Target joint positions"}
                }
            }
        }
        
        metadata_path = self.output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"✅ Metadata saved: {metadata_path}")
    
    def create_dataset(self) -> None:
        """Main method to create robot learning dataset"""
        start_time = time.time()
        
        logger.info("🤖 CREATING ROBOT BINARY DATASET")
        logger.info("=" * 50)
        
        # Process bag
        self.process_bag()
        
        # Save in robot binary formats
        self.save_robot_binary_format()
        
        # Create metadata
        self.save_metadata()
        
        end_time = time.time()
        
        # Summary
        logger.info("🎉 ROBOT BINARY DATASET CREATED!")
        logger.info("=" * 50)
        logger.info(f"📊 Episodes: {len(self.episodes)}")
        logger.info(f"🤖 Datapoints: {len(self.robot_data)}")
        logger.info(f"📦 HDF5 Binary: robot_learning_dataset.h5")
        logger.info(f"📋 Parquet: robot_observations.parquet")
        logger.info(f"⏱️  Processing time: {end_time - start_time:.1f}s")
        logger.info(f"📁 Output: {self.output_dir}")
        logger.info("")
        logger.info("🤖 READY FOR ROBOT LEARNING!")
        logger.info("🔗 Compatible with: LeRobot, VIMA, DROID, PyTorch, JAX")
        logger.info("📈 Use for: Imitation Learning, Behavior Cloning")
        logger.info("🚀 Binary format optimized for robot training!")

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Create robot binary dataset from ROS bag')
    parser.add_argument('--bag', type=str, default='bag_all_0.db3', help='ROS bag file path')
    parser.add_argument('--output', type=str, default='robot_dataset_binary', help='Output directory')
    parser.add_argument('--episode-duration', type=float, default=10.0, help='Episode duration in seconds')
    
    args = parser.parse_args()
    
    # Create dataset
    processor = SimpleBagProcessor(args.bag, args.output)
    processor.episode_duration = args.episode_duration
    processor.create_dataset()

if __name__ == "__main__":
    main()
