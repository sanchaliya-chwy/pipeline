#!/usr/bin/env python3
"""
Export HDF5 Robot Learning Dataset to CSV

This script exports the existing HDF5 dataset data to CSV format for easy analysis
without needing to run the full pipeline.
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

def export_hdf5_to_csv(hdf5_file_path: str, output_dir: str = "./csv_exports"):
    """
    Export HDF5 dataset to multiple CSV files for easy analysis

    Args:
        hdf5_file_path: Path to the HDF5 file
        output_dir: Directory to save CSV files
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    logger.info(f"Exporting {hdf5_file_path} to {output_path}")

    with h5py.File(hdf5_file_path, 'r') as f:
        # Get dataset info
        logger.info(f"Dataset keys: {list(f.keys())}")

        # Export each episode
        for episode_key in f.keys():
            if episode_key.startswith('episode'):
                export_episode_to_csv(f[episode_key], episode_key, output_path)

        # Export dataset metadata if available
        if 'metadata' in f.attrs:
            metadata = dict(f.attrs)
            metadata_file = output_path / f"{Path(hdf5_file_path).stem}_metadata.json"
            with open(metadata_file, 'w') as mf:
                json.dump(metadata, mf, indent=2, default=str)
            logger.info(f"Exported metadata to {metadata_file}")

def export_episode_to_csv(episode_group, episode_name: str, output_path: Path):
    """Export a single episode to CSV files"""
    logger.info(f"Exporting episode: {episode_name}")

    episode_dir = output_path / episode_name
    episode_dir.mkdir(exist_ok=True)

    # Export observations
    if 'observations' in episode_group:
        obs_group = episode_group['observations']
        export_observations_to_csv(obs_group, episode_dir)

    # Export actions
    if 'actions' in episode_group:
        actions_group = episode_group['actions']
        export_actions_to_csv(actions_group, episode_dir)

    # Export episode metadata
    export_episode_metadata(episode_group, episode_dir)

def export_observations_to_csv(obs_group, episode_dir: Path):
    """Export observations data to CSV"""
    logger.info("  Exporting observations...")

    # Get all observation keys
    obs_keys = list(obs_group.keys())
    logger.info(f"    Observation keys: {obs_keys}")

    for key in obs_keys:
        data = obs_group[key][:]

        if len(data.shape) == 1:
            # 1D data (e.g., timestamps, single values)
            df = pd.DataFrame({
                'frame': range(len(data)),
                'value': data
            })
        elif len(data.shape) == 2:
            # 2D data (e.g., joint positions [frames, joints])
            if key == 'joint_positions':
                df = pd.DataFrame(data, columns=[f'joint_{i}' for i in range(data.shape[1])])
                df.insert(0, 'frame', range(len(data)))
            elif key == 'joint_velocities':
                df = pd.DataFrame(data, columns=[f'joint_{i}_vel' for i in range(data.shape[1])])
                df.insert(0, 'frame', range(len(data)))
            elif key == 'wrench_force':
                df = pd.DataFrame(data, columns=['force_x', 'force_y', 'force_z'])
                df.insert(0, 'frame', range(len(data)))
            elif key == 'wrench_torque':
                df = pd.DataFrame(data, columns=['torque_x', 'torque_y', 'torque_z'])
                df.insert(0, 'frame', range(len(data)))
            else:
                df = pd.DataFrame(data)
                df.insert(0, 'frame', range(len(data)))
        else:
            # Higher dimensional data (e.g., images) - just save shape info
            df = pd.DataFrame({
                'frame': range(len(data)),
                'data_shape': [str(data[i].shape) for i in range(len(data))],
                'data_type': str(data.dtype)
            })

        # Save to CSV
        csv_file = episode_dir / f"observations_{key}.csv"
        df.to_csv(csv_file, index=False)
        logger.info(f"    Saved {key} to {csv_file}")

def export_actions_to_csv(actions_group, episode_dir: Path):
    """Export actions data to CSV"""
    logger.info("  Exporting actions...")

    # Get all action keys
    action_keys = list(actions_group.keys())
    logger.info(f"    Action keys: {action_keys}")

    for key in action_keys:
        data = actions_group[key][:]

        if len(data.shape) == 1:
            # 1D data (e.g., timestamps, action types)
            df = pd.DataFrame({
                'frame': range(len(data)),
                'value': data
            })
        elif len(data.shape) == 2:
            # 2D data (e.g., joint targets [frames, joints])
            if key == 'joint_targets':
                df = pd.DataFrame(data, columns=[f'joint_{i}_target' for i in range(data.shape[1])])
                df.insert(0, 'frame', range(len(data)))
            elif key == 'gripper_command':
                df = pd.DataFrame(data, columns=['gripper_target'])
                df.insert(0, 'frame', range(len(data)))
            else:
                df = pd.DataFrame(data)
                df.insert(0, 'frame', range(len(data)))
        else:
            # Higher dimensional data - just save shape info
            df = pd.DataFrame({
                'frame': range(len(data)),
                'data_shape': [str(data[i].shape) for i in range(len(data))],
                'data_type': str(data.dtype)
            })

        # Save to CSV
        csv_file = episode_dir / f"actions_{key}.csv"
        df.to_csv(csv_file, index=False)
        logger.info(f"    Saved {key} to {csv_file}")

def export_episode_metadata(episode_group, episode_dir: Path):
    """Export episode metadata to JSON"""
    logger.info("  Exporting episode metadata...")

    metadata = {}

    # Get all attributes
    for attr_name, attr_value in episode_group.attrs.items():
        try:
            # Convert numpy types to Python types for JSON serialization
            if isinstance(attr_value, np.integer):
                metadata[attr_name] = int(attr_value)
            elif isinstance(attr_value, np.floating):
                metadata[attr_name] = float(attr_value)
            elif isinstance(attr_value, np.ndarray):
                metadata[attr_name] = attr_value.tolist()
            else:
                metadata[attr_name] = attr_value
        except:
            metadata[attr_name] = str(attr_value)

    # Save metadata
    metadata_file = episode_dir / "episode_metadata.json"
    with open(metadata_file, 'w') as mf:
        json.dump(metadata, mf, indent=2, default=str)

    logger.info(f"    Saved metadata to {metadata_file}")

def create_summary_report(hdf5_file_path: str, output_dir: str):
    """Create a summary report of the dataset"""
    logger.info("Creating summary report...")

    output_path = Path(output_dir)
    summary_file = output_path / "dataset_summary.txt"

    with h5py.File(hdf5_file_path, 'r') as f:
        with open(summary_file, 'w') as sf:
            sf.write("ROBOT LEARNING DATASET SUMMARY\n")
            sf.write("=" * 50 + "\n\n")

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

    logger.info(f"Summary report saved to {summary_file}")

def main():
    parser = argparse.ArgumentParser(description="Export HDF5 robot learning dataset to CSV")
    parser.add_argument("hdf5_file", help="Path to HDF5 file to export")
    parser.add_argument("--output-dir", default="./csv_exports", help="Output directory for CSV files")
    parser.add_argument("--summary-only", action="store_true", help="Only create summary report")

    args = parser.parse_args()

    if not Path(args.hdf5_file).exists():
        logger.error(f"HDF5 file not found: {args.hdf5_file}")
        return

    try:
        if args.summary_only:
            create_summary_report(args.hdf5_file, args.output_dir)
        else:
            export_hdf5_to_csv(args.hdf5_file, args.output_dir)
            create_summary_report(args.hdf5_file, args.output_dir)

        logger.info("Export completed successfully!")

    except Exception as e:
        logger.error(f"Export failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
