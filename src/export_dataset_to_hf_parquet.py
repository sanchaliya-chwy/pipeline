#!/usr/bin/env python3
"""
Export HDF5 Robot Learning Dataset to Hugging Face Parquet Format

This script creates proper Hugging Face datasets with Parquet files,
following actual HF standards and best practices.
"""

import h5py
import pandas as pd
import numpy as np
import json
from pathlib import Path
import argparse
import logging
from typing import Dict, List, Any, Optional
import tempfile
import shutil

# Hugging Face datasets
try:
    from datasets import Dataset, Features, Value, Sequence, Image, Audio, DatasetDict
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("Warning: Hugging Face datasets not available. Install with: pip install datasets")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def export_hdf5_to_hf_parquet(hdf5_file_path: str, output_dir: str = "./hf_datasets"):
    """
    Export HDF5 dataset to proper Hugging Face format with Parquet files

    Args:
        hdf5_file_path: Path to the HDF5 file
        output_dir: Directory to save HF dataset
    """
    if not HF_AVAILABLE:
        raise ImportError("Hugging Face datasets library is required")

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    logger.info(f"Exporting {hdf5_file_path} to Hugging Face Parquet format in {output_path}")

    with h5py.File(hdf5_file_path, 'r') as f:
        # Get dataset info
        logger.info(f"Dataset keys: {list(f.keys())}")

        # Export each episode to HF format
        episodes_data = []
        for episode_key in f.keys():
            if episode_key.startswith('episode'):
                episode_data = process_episode_for_hf(f[episode_key], episode_key)
                episodes_data.append(episode_data)

        # Create Hugging Face dataset
        if episodes_data:
            create_hf_dataset(episodes_data, output_path, hdf5_file_path)
        else:
            logger.warning("No episodes found to export")

def process_episode_for_hf(episode_group, episode_name: str) -> Dict[str, Any]:
    """Process a single episode for Hugging Face format"""
    logger.info(f"Processing episode: {episode_name}")

    # Get episode metadata
    episode_metadata = {}
    for attr_name, attr_value in episode_group.attrs.items():
        try:
            if isinstance(attr_value, np.integer):
                episode_metadata[attr_name] = int(attr_value)
            elif isinstance(attr_value, np.floating):
                episode_metadata[attr_name] = float(attr_value)
            elif isinstance(attr_value, np.ndarray):
                episode_metadata[attr_name] = attr_value.tolist()
            else:
                episode_metadata[attr_name] = attr_value
        except:
            episode_metadata[attr_name] = str(attr_value)

    # Fix metadata structure for HF compatibility
    metadata_dict = {}
    if 'duration' in episode_metadata:
        metadata_dict['duration'] = float(episode_metadata['duration'])
    if 'episode_id' in episode_metadata:
        metadata_dict['episode_id'] = int(episode_metadata['episode_id'])
    if 'success' in episode_metadata:
        metadata_dict['success'] = bool(episode_metadata['success'])

    # Initialize episode data
    episode_data = {
        'episode_id': episode_name,
        'metadata': metadata_dict
    }

    # Process observations
    if 'observations' in episode_group:
        obs_group = episode_group['observations']
        process_observations_for_hf(obs_group, episode_data)

    # Process actions
    if 'actions' in episode_group:
        actions_group = episode_group['actions']
        process_actions_for_hf(actions_group, episode_data)

    return episode_data

def process_observations_for_hf(obs_group, episode_data: Dict[str, Any]):
    """Process observations for HF format"""
    logger.info("  Processing observations for HF...")

    obs_keys = list(obs_group.keys())

    for key in obs_keys:
        data = obs_group[key][:]

        if len(data.shape) == 1:
            # 1D data (e.g., timestamps, single values)
            episode_data[f'obs_{key}'] = data.tolist()
        elif len(data.shape) == 2:
            # 2D data (e.g., joint positions [frames, joints])
            if key == 'joint_positions':
                episode_data['obs_joint_positions'] = data.tolist()
            elif key == 'joint_velocities':
                episode_data['obs_joint_velocities'] = data.tolist()
            elif key == 'wrench_force':
                episode_data['obs_wrench_force'] = data.tolist()
            elif key == 'wrench_torque':
                episode_data['obs_wrench_torque'] = data.tolist()
            else:
                episode_data[f'obs_{key}'] = data.tolist()
        else:
            # Higher dimensional data - save as list
            episode_data[f'obs_{key}'] = [data[i].tolist() for i in range(len(data))]

def process_actions_for_hf(actions_group, episode_data: Dict[str, Any]):
    """Process actions for HF format"""
    logger.info("  Processing actions for HF...")

    action_keys = list(actions_group.keys())

    for key in action_keys:
        data = actions_group[key][:]

        if len(data.shape) == 1:
            # 1D data (e.g., timestamps, action types)
            if key == 'action_type':
                # Convert bytes to strings
                episode_data[f'action_{key}'] = [item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in data]
            else:
                episode_data[f'action_{key}'] = data.tolist()
        elif len(data.shape) == 2:
            # 2D data (e.g., joint targets [frames, joints])
            if key == 'joint_targets':
                episode_data['action_joint_targets'] = data.tolist()
            elif key == 'gripper_command':
                episode_data['action_gripper_command'] = data.tolist()
            else:
                episode_data[f'action_{key}'] = data.tolist()
        else:
            # Higher dimensional data - save as list
            episode_data[f'action_{key}'] = [data[i].tolist() for i in range(len(data))]

def create_hf_dataset(episodes_data: List[Dict[str, Any]], output_path: Path, hdf5_file_path: str):
    """Create and save Hugging Face dataset"""
    logger.info("Creating Hugging Face dataset...")

    # Define HF dataset features
    features = define_hf_features()

    # Create dataset without strict features for now (let HF infer them)
    dataset = Dataset.from_list(episodes_data)

    # Add dataset metadata (only supported attributes)
    dataset.info.description = f"Robot learning dataset exported from {Path(hdf5_file_path).name}"
    dataset.info.license = "MIT"
    dataset.info.builder_name = "robot_learning_dataset"
    dataset.info.version = "1.0.0"

    # Save dataset to disk (this creates Parquet files!)
    dataset_path = output_path / "hf_dataset"
    dataset.save_to_disk(dataset_path)

    logger.info(f"Saved HF dataset to: {dataset_path}")

    # Show what was created
    show_hf_dataset_structure(dataset_path)

    # Also save as CSV for compatibility (optional)
    csv_path = output_path / "dataset.csv"
    dataset.to_csv(csv_path, index=False)
    logger.info(f"Also saved as CSV to: {csv_path}")

    # Create dataset info file
    info_file = output_path / "dataset_info.json"
    with open(info_file, 'w') as f:
        json.dump({
            'description': dataset.info.description,
            'license': dataset.info.license,
            'builder_name': dataset.info.builder_name,
            'version': dataset.info.version,
            'num_episodes': len(dataset),
            'features': {k: str(v) for k, v in dataset.features.items()}
        }, f, indent=2)

    logger.info(f"Saved dataset info to: {info_file}")

def define_hf_features() -> Features:
    """Define Hugging Face dataset features"""
    return Features({
        'episode_id': Value('string'),
        'metadata': {
            'duration': Value('float64'),
            'episode_id': Value('int64'),
            'success': Value('bool')
        },
        'obs_gripper_position': Sequence(Value('float32')),
        'obs_joint_positions': Sequence(Sequence(Value('float32'))),
        'obs_joint_velocities': Sequence(Sequence(Value('float32'))),
        'obs_wrench_force': Sequence(Sequence(Value('float32'))),
        'obs_wrench_torque': Sequence(Sequence(Value('float32'))),
        'action_action_type': Sequence(Value('string')),
        'action_gripper_command': Sequence(Sequence(Value('float32'))),
        'action_joint_targets': Sequence(Sequence(Value('float32')))
    })

def show_hf_dataset_structure(dataset_path: Path):
    """Show the structure of the created HF dataset"""
    logger.info("HF Dataset Structure:")
    logger.info(f"  Path: {dataset_path}")

    # List files in the dataset directory
    if dataset_path.exists():
        files = list(dataset_path.rglob("*"))
        logger.info(f"  Files created:")
        for file in files:
            if file.is_file():
                size_kb = file.stat().st_size / 1024
                logger.info(f"    {file.relative_to(dataset_path)} ({size_kb:.1f} KB)")

    # Try to load and show dataset info
    try:
        loaded_dataset = Dataset.load_from_disk(dataset_path)
        logger.info(f"  Dataset loaded successfully:")
        logger.info(f"    Episodes: {len(loaded_dataset)}")
        logger.info(f"    Features: {list(loaded_dataset.features.keys())}")
        logger.info(f"    Split sizes: {loaded_dataset.split_sizes}")
    except Exception as e:
        logger.warning(f"  Could not load dataset for verification: {e}")

def main():
    parser = argparse.ArgumentParser(description="Export HDF5 robot learning dataset to Hugging Face Parquet format")
    parser.add_argument("hdf5_file", help="Path to HDF5 file to export")
    parser.add_argument("--output-dir", default="./hf_datasets", help="Output directory for HF dataset")

    args = parser.parse_args()

    if not Path(args.hdf5_file).exists():
        logger.error(f"HDF5 file not found: {args.hdf5_file}")
        return

    try:
        export_hdf5_to_hf_parquet(args.hdf5_file, args.output_dir)
        logger.info("Hugging Face Parquet export completed successfully!")

    except Exception as e:
        logger.error(f"Export failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
