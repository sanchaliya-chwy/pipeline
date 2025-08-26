#!/usr/bin/env python3
"""
Export HDF5 Robot Learning Dataset to Single CSV

This script exports the HDF5 dataset to a single CSV file with all data in columns,
making it much easier to analyze relationships between observations and actions.
"""

import h5py
import pandas as pd
import numpy as np
import json
from pathlib import Path
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def export_hdf5_to_single_csv(hdf5_file_path: str, output_dir: str = "./single_csv_exports"):
    """
    Export HDF5 dataset to a single comprehensive CSV file

    Args:
        hdf5_file_path: Path to the HDF5 file
        output_dir: Directory to save CSV files
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    logger.info(f"Exporting {hdf5_file_path} to single CSV in {output_path}")

    with h5py.File(hdf5_file_path, 'r') as f:
        # Get dataset info
        logger.info(f"Dataset keys: {list(f.keys())}")

        # Export each episode to a single CSV
        for episode_key in f.keys():
            if episode_key.startswith('episode'):
                export_episode_to_single_csv(f[episode_key], episode_key, output_path)

        # Export dataset metadata if available
        if 'metadata' in f.attrs:
            metadata = dict(f.attrs)
            metadata_file = output_path / f"{Path(hdf5_file_path).stem}_metadata.json"
            with open(metadata_file, 'w') as mf:
                json.dump(metadata, mf, indent=2, default=str)
            logger.info(f"Exported metadata to {metadata_file}")

def export_episode_to_single_csv(episode_group, episode_name: str, output_path: Path):
    """Export a single episode to one comprehensive CSV file"""
    logger.info(f"Exporting episode: {episode_name}")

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

    # Initialize data dictionary for the episode
    episode_data = {}

    # Process observations
    if 'observations' in episode_group:
        obs_group = episode_group['observations']
        process_observations(obs_group, episode_data)

    # Process actions
    if 'actions' in episode_group:
        actions_group = episode_group['actions']
        process_actions(actions_group, episode_data)

    # Create DataFrame
    df = pd.DataFrame(episode_data)

    # Add episode metadata as columns
    for key, value in episode_metadata.items():
        df[f'metadata_{key}'] = value

    # Save to single CSV
    csv_file = output_path / f"{episode_name}_complete.csv"
    df.to_csv(csv_file, index=False)

    logger.info(f"  Saved complete episode data to {csv_file}")
    logger.info(f"  DataFrame shape: {df.shape}")
    logger.info(f"  Columns: {list(df.columns)}")

    # Also save a summary of the data structure
    summary_file = output_path / f"{episode_name}_structure.txt"
    with open(summary_file, 'w') as sf:
        sf.write(f"EPISODE DATA STRUCTURE: {episode_name}\n")
        sf.write("=" * 50 + "\n\n")
        sf.write(f"Total frames: {len(df)}\n")
        sf.write(f"Total columns: {len(df.columns)}\n\n")

        sf.write("COLUMNS BY CATEGORY:\n")
        sf.write("-" * 30 + "\n")

        # Group columns by category
        obs_cols = [col for col in df.columns if col.startswith('obs_')]
        action_cols = [col for col in df.columns if col.startswith('action_')]
        metadata_cols = [col for col in df.columns if col.startswith('metadata_')]

        sf.write(f"Observations ({len(obs_cols)}): {obs_cols}\n")
        sf.write(f"Actions ({len(action_cols)}): {action_cols}\n")
        sf.write(f"Metadata ({len(metadata_cols)}): {metadata_cols}\n")

        # Show data types
        sf.write(f"\nDATA TYPES:\n")
        sf.write("-" * 20 + "\n")
        for col in df.columns:
            sf.write(f"  {col}: {df[col].dtype}\n")

    logger.info(f"  Saved structure summary to {summary_file}")

def process_observations(obs_group, episode_data: dict):
    """Process observations and add to episode data dictionary"""
    logger.info("  Processing observations...")

    obs_keys = list(obs_group.keys())
    logger.info(f"    Observation keys: {obs_keys}")

    for key in obs_keys:
        data = obs_group[key][:]

        if len(data.shape) == 1:
            # 1D data (e.g., timestamps, single values)
            episode_data[f'obs_{key}'] = data
        elif len(data.shape) == 2:
            # 2D data (e.g., joint positions [frames, joints])
            if key == 'joint_positions':
                for i in range(data.shape[1]):
                    episode_data[f'obs_joint_{i}_position'] = data[:, i]
            elif key == 'joint_velocities':
                for i in range(data.shape[1]):
                    episode_data[f'obs_joint_{i}_velocity'] = data[:, i]
            elif key == 'wrench_force':
                episode_data['obs_force_x'] = data[:, 0]
                episode_data['obs_force_y'] = data[:, 1]
                episode_data['obs_force_z'] = data[:, 2]
            elif key == 'wrench_torque':
                episode_data['obs_torque_x'] = data[:, 0]
                episode_data['obs_torque_y'] = data[:, 1]
                episode_data['obs_torque_z'] = data[:, 2]
            else:
                # Generic 2D data
                for i in range(data.shape[1]):
                    episode_data[f'obs_{key}_{i}'] = data[:, i]
        else:
            # Higher dimensional data - just save first element or shape info
            episode_data[f'obs_{key}_shape'] = [str(data[i].shape) for i in range(len(data))]
            episode_data[f'obs_{key}_type'] = str(data.dtype)

def process_actions(actions_group, episode_data: dict):
    """Process actions and add to episode data dictionary"""
    logger.info("  Processing actions...")

    action_keys = list(actions_group.keys())
    logger.info(f"    Action keys: {action_keys}")

    for key in action_keys:
        data = actions_group[key][:]

        if len(data.shape) == 1:
            # 1D data (e.g., timestamps, action types)
            episode_data[f'action_{key}'] = data
        elif len(data.shape) == 2:
            # 2D data (e.g., joint targets [frames, joints])
            if key == 'joint_targets':
                for i in range(data.shape[1]):
                    episode_data[f'action_joint_{i}_target'] = data[:, i]
            elif key == 'gripper_command':
                episode_data['action_gripper_target'] = data[:, 0]
            else:
                # Generic 2D data
                for i in range(data.shape[1]):
                    episode_data[f'action_{key}_{i}'] = data[:, i]
        else:
            # Higher dimensional data - just save shape info
            episode_data[f'action_{key}_shape'] = [str(data[i].shape) for i in range(len(data))]
            episode_data[f'action_{key}_type'] = str(data.dtype)

def create_comprehensive_summary(hdf5_file_path: str, output_dir: str):
    """Create a comprehensive summary of the dataset"""
    logger.info("Creating comprehensive summary...")

    output_path = Path(output_dir)
    summary_file = output_path / "comprehensive_dataset_summary.txt"

    with h5py.File(hdf5_file_path, 'r') as f:
        with open(summary_file, 'w') as sf:
            sf.write("COMPREHENSIVE ROBOT LEARNING DATASET SUMMARY\n")
            sf.write("=" * 60 + "\n\n")

            sf.write(f"File: {hdf5_file_path}\n")
            sf.write(f"Size: {Path(hdf5_file_path).stat().st_size / 1024 / 1024:.2f} MB\n\n")

            sf.write("EPISODES:\n")
            sf.write("-" * 20 + "\n")

            for episode_key in f.keys():
                if episode_key.startswith('episode'):
                    episode = f[episode_key]
                    sf.write(f"\n{episode_key}:\n")

                    # Episode metadata
                    for attr_name, attr_value in episode.attrs.items():
                        sf.write(f"  {attr_name}: {attr_value}\n")

                    # Episode structure
                    if 'observations' in episode:
                        obs_keys = list(episode['observations'].keys())
                        sf.write(f"  Observations: {obs_keys}\n")

                        for obs_key in obs_keys:
                            data = episode['observations'][obs_key]
                            sf.write(f"    {obs_key}: {data.shape} ({data.dtype})\n")

                    if 'actions' in episode:
                        action_keys = list(episode['actions'].keys())
                        sf.write(f"  Actions: {action_keys}\n")

                        for action_key in action_keys:
                            data = episode['actions'][action_key]
                            sf.write(f"    {action_key}: {data.shape} ({data.dtype})\n")

            # Dataset metadata
            if 'metadata' in f.attrs:
                sf.write(f"\nDATASET METADATA:\n")
                sf.write("-" * 20 + "\n")
                for attr_name, attr_value in f.attrs.items():
                    sf.write(f"  {attr_name}: {attr_value}\n")

    logger.info(f"Comprehensive summary saved to {summary_file}")

def main():
    parser = argparse.ArgumentParser(description="Export HDF5 robot learning dataset to single comprehensive CSV")
    parser.add_argument("hdf5_file", help="Path to HDF5 file to export")
    parser.add_argument("--output-dir", default="./single_csv_exports", help="Output directory for CSV files")
    parser.add_argument("--summary-only", action="store_true", help="Only create summary report")

    args = parser.parse_args()

    if not Path(args.hdf5_file).exists():
        logger.error(f"HDF5 file not found: {args.hdf5_file}")
        return

    try:
        if args.summary_only:
            create_comprehensive_summary(args.hdf5_file, args.output_dir)
        else:
            export_hdf5_to_single_csv(args.hdf5_file, args.output_dir)
            create_comprehensive_summary(args.hdf5_file, args.output_dir)

        logger.info("Single CSV export completed successfully!")

    except Exception as e:
        logger.error(f"Export failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
