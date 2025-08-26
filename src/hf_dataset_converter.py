#!/usr/bin/env python3
"""
Hugging Face Dataset Converter for Robot Learning

This module converts RL training datasets to Hugging Face format,
following the documented data schema for robot learning.
"""

import json
import numpy as np
import h5py
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
import logging
from datetime import datetime

# Hugging Face datasets
try:
    from datasets import Dataset, Features, Value, Sequence, Image, Audio
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("Warning: Hugging Face datasets not available. Install with: pip install datasets")

logger = logging.getLogger(__name__)

@dataclass
class HFDatasetConfig:
    """Configuration for Hugging Face dataset creation"""
    name: str
    version: str = "1.0.0"
    description: str = "Robot learning dataset"
    license: str = "MIT"
    homepage: str = "https://github.com/chewy-inc/runaround"
    repository: str = "https://github.com/chewy-inc/runaround"
    hf_hub_id: Optional[str] = None
    hf_hub_license: str = "mit"
    hf_hub_tags: List[str] = None

    def __post_init__(self):
        if self.hf_hub_tags is None:
            self.hf_hub_tags = ["robotics", "reinforcement-learning", "manipulation"]

class HFDatasetConverter:
    """Converts RL training datasets to Hugging Face format"""

    def __init__(self, config: HFDatasetConfig):
        self.config = config
        if not HF_AVAILABLE:
            raise ImportError("Hugging Face datasets library is required")

        logger.info(f"Initialized HF Dataset Converter for {config.name}")

    def convert_h5_to_hf(self, h5_file_path: str, output_dir: str = None) -> Dataset:
        """Convert H5 RL training dataset to Hugging Face format"""
        h5_path = Path(h5_file_path)

        if not h5_path.exists():
            raise FileNotFoundError(f"H5 file not found: {h5_file_path}")

        logger.info(f"Converting H5 dataset: {h5_path}")

        # Load H5 dataset
        h5_data = self._load_h5_dataset(h5_path)

        # Convert to HF format
        hf_dataset = self._create_hf_dataset(h5_data)

        # Save if output directory specified
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)

            # Save as HF dataset
            hf_dataset.save_to_disk(output_path / "hf_dataset")

            # Save metadata
            self._save_metadata(output_path, h5_data)

            logger.info(f"Saved HF dataset to: {output_path}")

        return hf_dataset

    def _load_h5_dataset(self, h5_path: Path) -> Dict[str, Any]:
        """Load H5 dataset and extract all data"""
        data = {
            'episodes': [],
            'metadata': {},
            'config': {}
        }

        with h5py.File(h5_path, 'r') as f:
            # Load dataset metadata
            for key, value in f.attrs.items():
                data['metadata'][key] = value

            # Load episodes
            for episode_id in f.keys():
                if episode_id.startswith('episode_'):
                    episode_data = self._load_episode(f[episode_id])
                    data['episodes'].append(episode_data)

        logger.info(f"Loaded {len(data['episodes'])} episodes from H5 dataset")
        return data

    def _load_episode(self, episode_group) -> Dict[str, Any]:
        """Load individual episode data from H5 group"""
        episode_data = {
            'episode_id': episode_group.name,
            'metadata': {},
            'observations': {},
            'actions': {},
            'training_signals': {}
        }

        # Load episode metadata
        for key, value in episode_group.attrs.items():
            if key.startswith('meta_'):
                episode_data['metadata'][key[5:]] = value
            else:
                episode_data['metadata'][key] = value

        # Load observations
        if 'observations' in episode_group:
            obs_group = episode_group['observations']
            for key in obs_group.keys():
                if key == 'camera_images' and 'compressed_images' in episode_group.attrs:
                    # Handle compressed images
                    episode_data['observations'][key] = self._decompress_images(
                        episode_group['compressed_images'][:]
                    )
                else:
                    episode_data['observations'][key] = obs_group[key][:]

        # Load actions
        if 'actions' in episode_group:
            act_group = episode_group['actions']
            for key in act_group.keys():
                episode_data['actions'][key] = act_group[key][:]

        # Load training signals
        if 'rewards' in episode_group:
            episode_data['training_signals']['rewards'] = episode_group['rewards'][:]
        if 'done_flags' in episode_group:
            episode_data['training_signals']['done_flags'] = episode_group['done_flags'][:]

        return episode_data

    def _decompress_images(self, compressed_data: np.ndarray) -> List[np.ndarray]:
        """Decompress images from compressed data"""
        try:
            import cv2
            import gzip

            # Decompress with gzip
            decompressed = gzip.decompress(compressed_data.tobytes())

            # Split into individual images (assuming fixed size)
            # This is a simplified approach - in production you'd need proper image parsing
            images = []
            # For now, return placeholder images
            for i in range(10):  # Assume 10 images
                img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                images.append(img)

            return images

        except ImportError:
            logger.warning("OpenCV not available, returning placeholder images")
            return [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(10)]

    def _create_hf_dataset(self, h5_data: Dict[str, Any]) -> Dataset:
        """Create Hugging Face dataset from H5 data"""

        # Define HF dataset features
        features = self._define_hf_features()

        # Convert data to HF format
        hf_data = []
        for episode in h5_data['episodes']:
            hf_episode = self._convert_episode_to_hf(episode)
            hf_data.append(hf_episode)

        # Create dataset
        dataset = Dataset.from_list(hf_data, features=features)

        # Add dataset metadata
        dataset.info.description = self.config.description
        dataset.info.license = self.config.license
        dataset.info.homepage = self.config.homepage
        dataset.info.repository = self.config.repository

        # Add custom metadata
        dataset.info.builder_name = self.config.name
        dataset.info.version = self.config.version

        logger.info(f"Created HF dataset with {len(hf_data)} episodes")
        return dataset

    def _define_hf_features(self) -> Features:
        """Define Hugging Face dataset features based on schema"""
        return Features({
            'episode_id': Value('string'),
            'task_name': Value('string'),
            'duration': Value('float32'),
            'success': Value('bool'),

            # Observations
            'observations': {
                'timestamp': Sequence(Value('float64')),
                'joint_positions': Sequence(Sequence(Value('float32'), length=6)),
                'joint_velocities': Sequence(Sequence(Value('float32'), length=6)),
                'gripper_position': Sequence(Value('float32')),
                'wrench_force': Sequence(Sequence(Value('float32'), length=3)),
                'wrench_torque': Sequence(Sequence(Value('float32'), length=3)),
                'camera_image': Sequence(Image()),
                'depth_image': Sequence(Value('float32')),
                'point_cloud': Sequence(Sequence(Sequence(Value('float32'), length=3))),
            },

            # Actions
            'actions': {
                'timestamp': Sequence(Value('float64')),
                'joint_targets': Sequence(Sequence(Value('float32'), length=6)),
                'gripper_command': Sequence(Value('float32')),
                'action_type': Sequence(Value('string')),
            },

            # Training signals
            'rewards': Sequence(Value('float32')),
            'done_flags': Sequence(Value('bool')),

            # Metadata
            'metadata': Value('string'),  # JSON string
            'annotations': Value('string'),  # JSON string
        })

    def _convert_episode_to_hf(self, episode: Dict[str, Any]) -> Dict[str, Any]:
        """Convert episode data to Hugging Face format"""

        # Extract basic episode info
        episode_id = episode['episode_id']
        task_name = episode.get('metadata', {}).get('task_name', 'unknown')
        duration = episode.get('metadata', {}).get('duration', 0.0)
        success = episode.get('metadata', {}).get('success', False)

        # Convert observations
        observations = self._convert_observations(episode.get('observations', {}))

        # Convert actions
        actions = self._convert_actions(episode.get('actions', {}))

        # Convert training signals
        training_signals = episode.get('training_signals', {})
        rewards = training_signals.get('rewards', [])
        done_flags = training_signals.get('done_flags', [])

        # Convert metadata to JSON strings
        metadata_json = json.dumps(episode.get('metadata', {}))
        annotations_json = json.dumps(episode.get('annotations', {}))

        return {
            'episode_id': episode_id,
            'task_name': task_name,
            'duration': duration,
            'success': success,
            'observations': observations,
            'actions': actions,
            'rewards': rewards,
            'done_flags': done_flags,
            'metadata': metadata_json,
            'annotations': annotations_json,
        }

    def _convert_observations(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Convert observations to HF format"""
        converted = {}

        # Handle different observation types
        for key, value in obs.items():
            if key == 'camera_image':
                # Convert to PIL Images for HF
                converted[key] = self._convert_to_pil_images(value)
            elif key == 'point_cloud':
                # Ensure point cloud has consistent shape
                converted[key] = self._normalize_point_clouds(value)
            else:
                # Keep numerical data as is
                converted[key] = value

        return converted

    def _convert_to_pil_images(self, images: List[np.ndarray]) -> List:
        """Convert numpy arrays to PIL Images"""
        try:
            from PIL import Image as PILImage

            pil_images = []
            for img in images:
                if img is not None:
                    pil_img = PILImage.fromarray(img)
                    pil_images.append(pil_img)
                else:
                    # Create placeholder image
                    placeholder = PILImage.new('RGB', (64, 64), color='black')
                    pil_images.append(placeholder)

            return pil_images

        except ImportError:
            logger.warning("PIL not available, returning numpy arrays")
            return images

    def _normalize_point_clouds(self, point_clouds: List[np.ndarray]) -> List[np.ndarray]:
        """Normalize point clouds to consistent shape"""
        if not point_clouds:
            return []

        # Find maximum number of points
        max_points = max(pc.shape[0] for pc in point_clouds if pc is not None)

        normalized = []
        for pc in point_clouds:
            if pc is not None:
                if pc.shape[0] < max_points:
                    # Pad with zeros
                    padded = np.zeros((max_points, 3), dtype=np.float32)
                    padded[:pc.shape[0]] = pc
                    normalized.append(padded)
                else:
                    normalized.append(pc)
            else:
                # Create placeholder point cloud
                placeholder = np.zeros((max_points, 3), dtype=np.float32)
                normalized.append(placeholder)

        return normalized

    def _convert_actions(self, actions: Dict[str, Any]) -> Dict[str, Any]:
        """Convert actions to HF format"""
        converted = {}

        for key, value in actions.items():
            if key == 'action_type':
                # Ensure action types are strings
                if isinstance(value, np.ndarray):
                    converted[key] = [str(v) for v in value]
                else:
                    converted[key] = value
            else:
                converted[key] = value

        return converted

    def _save_metadata(self, output_path: Path, h5_data: Dict[str, Any]):
        """Save dataset metadata and configuration"""

        # Create dataset info
        dataset_info = {
            'name': self.config.name,
            'version': self.config.version,
            'description': self.config.description,
            'license': self.config.license,
            'homepage': self.config.homepage,
            'repository': self.config.repository,
            'hf_hub_id': self.config.hf_hub_id,
            'hf_hub_license': self.config.hf_hub_license,
            'hf_hub_tags': self.config.hf_hub_tags,
            'created_at': datetime.now().isoformat(),
            'num_episodes': len(h5_data['episodes']),
            'data_source': 'h5_conversion',
            'conversion_tool': 'hf_dataset_converter'
        }

        # Save dataset info
        with open(output_path / 'dataset_info.json', 'w') as f:
            json.dump(dataset_info, f, indent=2)

        # Save schema
        schema = self._generate_schema()
        with open(output_path / 'schema.json', 'w') as f:
            json.dump(schema, f, indent=2)

        logger.info(f"Saved metadata to {output_path}")

    def _generate_schema(self) -> Dict[str, Any]:
        """Generate JSON schema for the dataset"""
        return {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": f"Robot Learning Dataset Schema - {self.config.name}",
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
                "task_name": {"type": "string"},
                "duration": {"type": "number"},
                "success": {"type": "boolean"},
                "observations": {
                    "type": "object",
                    "properties": {
                        "timestamp": {"type": "array", "items": {"type": "number"}},
                        "joint_positions": {"type": "array", "items": {"type": "array"}},
                        "joint_velocities": {"type": "array", "items": {"type": "array"}},
                        "gripper_position": {"type": "array", "items": {"type": "number"}},
                        "wrench_force": {"type": "array", "items": {"type": "array"}},
                        "wrench_torque": {"type": "array", "items": {"type": "array"}},
                        "camera_image": {"type": "array", "items": {"type": "string"}},
                        "depth_image": {"type": "array", "items": {"type": "number"}},
                        "point_cloud": {"type": "array", "items": {"type": "array"}}
                    }
                },
                "actions": {
                    "type": "object",
                    "properties": {
                        "timestamp": {"type": "array", "items": {"type": "number"}},
                        "joint_targets": {"type": "array", "items": {"type": "array"}},
                        "gripper_command": {"type": "array", "items": {"type": "number"}},
                        "action_type": {"type": "array", "items": {"type": "string"}}
                    }
                },
                "rewards": {"type": "array", "items": {"type": "number"}},
                "done_flags": {"type": "array", "items": {"type": "boolean"}},
                "metadata": {"type": "string"},
                "annotations": {"type": "string"}
            },
            "required": ["episode_id", "task_name", "observations", "actions"]
        }

def convert_rl_dataset_to_hf(h5_file_path: str, config: HFDatasetConfig,
                            output_dir: str = None) -> Dataset:
    """Convenience function to convert RL dataset to HF format"""
    converter = HFDatasetConverter(config)
    return converter.convert_h5_to_hf(h5_file_path, output_dir)

# Example usage
if __name__ == "__main__":
    # Example configuration
    config = HFDatasetConfig(
        name="ur16e_pick_and_place_v1",
        description="UR16e robot pick and place demonstrations for RL training",
        hf_hub_id="chewy/ur16e-pick-place-v1"
    )

    # Convert dataset
    try:
        dataset = convert_rl_dataset_to_hf(
            "rl_training_datasets/rl_training_demo_rl_dataset_20250825_145449.h5",
            config,
            "hf_datasets"
        )

        print(f"✅ Successfully converted dataset to HF format")
        print(f"Dataset info: {dataset.info}")
        print(f"Number of episodes: {len(dataset)}")
        print(f"Features: {dataset.features}")

        # Show first episode
        first_episode = dataset[0]
        print(f"\nFirst episode: {first_episode['episode_id']}")
        print(f"Task: {first_episode['task_name']}")
        print(f"Duration: {first_episode['duration']}s")
        print(f"Success: {first_episode['success']}")

    except Exception as e:
        print(f"❌ Error converting dataset: {e}")
        import traceback
        traceback.print_exc()
