# Robot Learning Data Schema

## Overview

This document defines the data schema for robot learning datasets that integrate with Hugging Face datasets, VIMA, Droid, LeRobot, and other modern RL frameworks. The schema is designed to be universal, extensible, and production-ready.

## Design Principles

1. **Hugging Face Compatible**: Follows HF datasets format and conventions
2. **Multi-Modal Support**: Handles joint states, images, point clouds, text
3. **Episode-Based Structure**: Organized for RL training workflows
4. **Metadata Rich**: Comprehensive annotations and task descriptions
5. **Compression Optimized**: Efficient storage for large-scale datasets
6. **Framework Agnostic**: Works with VIMA, Droid, LeRobot, RLlib, etc.

## Core Data Structure

### Dataset Level

```yaml
dataset_metadata:
  name: "ur16e_pick_and_place_v1"
  version: "1.0.0"
  description: "UR16e robot pick and place demonstrations"
  license: "MIT"
  homepage: "https://github.com/chewy-inc/runaround"
  repository: "https://github.com/chewy-inc/runaround"

  # Hugging Face integration
  hf_hub_id: "chewy/ur16e-pick-place-v1"
  hf_hub_license: "mit"
  hf_hub_tags: ["robotics", "reinforcement-learning", "manipulation"]

  # Robot configuration
  robot_config:
    type: "UR16e"
    joints: 6
    gripper: "Robotiq 2F-140"
    workspace: "lab_environment"

  # Task definition
  task_config:
    type: "pick_and_place"
    success_criteria: "object_reached_target_position"
    failure_modes: ["collision", "timeout", "unreachable"]
    difficulty: "medium"

  # Data collection
  collection_config:
    sensors: ["joint_states", "camera", "depth", "force_torque"]
    frequency: 100  # Hz
    duration_range: [1.0, 300.0]  # seconds
    compression: "jpeg+gzip"
```

### Episode Level

```yaml
episode_structure:
  episode_id: "episode_0001"
  task_name: "pick_and_place"
  duration: 15.2  # seconds
  success: true
  metadata:
    start_time: "2025-08-25T14:30:00Z"
    end_time: "2025-08-25T14:30:15Z"
    operator: "expert_demonstrator"
    environment: "lab_clean"
    objects: ["red_cube", "blue_sphere"]
    target_position: [0.5, 0.3, 0.1]

  # Episode-level annotations
  annotations:
    task_completion: 0.95  # 0-1 score
    difficulty_rating: 3   # 1-5 scale
    safety_score: 0.98    # 0-1 score
    notes: "Clean pick, slight hesitation at approach"
    tags: ["successful", "clean", "demonstration"]
```

## Data Fields Schema

### Observations (Robot States)

```yaml
observations:
  # Temporal information
  timestamp:
    type: "float64"
    description: "Unix timestamp in seconds"
    shape: [num_frames]

  # Joint information
  joint_positions:
    type: "float32"
    description: "Joint angles in radians"
    shape: [num_frames, 6]
    units: "radians"
    range: [-2π, 2π]

  joint_velocities:
    type: "float32"
    description: "Joint angular velocities"
    shape: [num_frames, 6]
    units: "radians/second"

  joint_efforts:
    type: "float32"
    description: "Joint torques/efforts"
    shape: [num_frames, 6]
    units: "Nm"

  # End-effector information
  end_effector_pose:
    type: "float32"
    description: "6D pose [x, y, z, qx, qy, qz, qw]"
    shape: [num_frames, 7]
    units: ["meters", "quaternions"]

  end_effector_velocity:
    type: "float32"
    description: "6D velocity [vx, vy, vz, ωx, ωy, ωz]"
    shape: [num_frames, 6]
    units: ["m/s", "rad/s"]

  # Gripper information
  gripper_position:
    type: "float32"
    description: "Gripper finger position"
    shape: [num_frames, 1]
    units: "meters"
    range: [0.0, 0.085]  # 2F-140 specs

  gripper_effort:
    type: "float32"
    description: "Gripper closing force"
    shape: [num_frames, 1]
    units: "N"

  # Force-torque sensor
  wrench_force:
    type: "float32"
    description: "3D force vector [Fx, Fy, Fz]"
    shape: [num_frames, 3]
    units: "N"

  wrench_torque:
    type: "float32"
    description: "3D torque vector [τx, τy, τz]"
    shape: [num_frames, 3]
    units: "Nm"

  # Visual information
  camera_image:
    type: "uint8"
    description: "RGB camera feed"
    shape: [num_frames, height, width, 3]
    compression: "jpeg"
    quality: 85

  depth_image:
    type: "float32"
    description: "Depth map"
    shape: [num_frames, height, width]
    units: "meters"
    compression: "gzip"

  # Point cloud data
  point_cloud:
    type: "float32"
    description: "3D point cloud"
    shape: [num_frames, max_points, 3]
    units: "meters"
    compression: "gzip"
    max_points: 10000
```

### Actions (Robot Commands)

```yaml
actions:
  # Temporal information
  timestamp:
    type: "float64"
    description: "Action execution timestamp"
    shape: [num_actions]

  # Joint control
  joint_targets:
    type: "float32"
    description: "Target joint positions"
    shape: [num_actions, 6]
    units: "radians"

  joint_velocities:
    type: "float32"
    description: "Target joint velocities"
    shape: [num_actions, 6]
    units: "radians/second"

  # End-effector control
  end_effector_target:
    type: "float32"
    description: "Target 6D pose"
    shape: [num_actions, 7]
    units: ["meters", "quaternions"]

  # Gripper control
  gripper_command:
    type: "float32"
    description: "Gripper position command"
    shape: [num_actions, 1]
    units: "meters"

  # Action metadata
  action_type:
    type: "string"
    description: "Action classification"
    shape: [num_actions]
    values: ["joint_move", "linear_move", "gripper", "wait"]

  action_duration:
    type: "float32"
    description: "Expected execution time"
    shape: [num_actions]
    units: "seconds"
```

### Rewards and Training Signals

```yaml
training_signals:
  # Reward function
  rewards:
    type: "float32"
    description: "Reward at each timestep"
    shape: [num_frames]
    range: [-∞, +∞]

  # Episode termination
  done_flags:
    type: "bool"
    description: "Episode termination flag"
    shape: [num_frames]

  # Success indicators
  success_metrics:
    task_completion:
      type: "float32"
      description: "Task completion percentage"
      shape: [num_frames]
      range: [0.0, 1.0]

    distance_to_goal:
      type: "float32"
      description: "Distance to target position"
      shape: [num_frames]
      units: "meters"

    object_grasped:
      type: "bool"
      description: "Object successfully grasped"
      shape: [num_frames]
```

## Hugging Face Dataset Format

### Dataset Configuration

```python
from datasets import Dataset, Features, Value, Sequence, Image, Audio

# Define the dataset features
features = Features({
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

# Create dataset
dataset = Dataset.from_dict(data, features=features)
```

### Dataset Loading

```python
from datasets import load_dataset

# Load from Hugging Face Hub
dataset = load_dataset("chewy/ur16e-pick-place-v1")

# Load local dataset
dataset = load_dataset("json", data_files="local_dataset.json")

# Access episode data
episode = dataset[0]
joint_positions = episode['observations']['joint_positions']
camera_images = episode['observations']['camera_image']
```

## Compression and Storage

### Image Compression

```yaml
image_compression:
  format: "JPEG"
  quality: 85
  resize_factor: 0.5  # 50% size reduction
  color_space: "RGB"

  # Progressive compression
  levels: [0.25, 0.5, 0.75, 1.0]
  target_size: "128x128"  # pixels
```

### Data Compression

```yaml
compression_strategy:
  # Lossless compression
  numerical_data: "gzip"
  text_data: "gzip"
  metadata: "gzip"

  # Lossy compression
  images: "jpeg"
  audio: "mp3"
  point_clouds: "octree_compression"

  # Expected compression ratios
  joint_data: "5:1"
  image_data: "10:1"
  point_cloud_data: "8:1"
  overall: "6:1"
```

## Quality Metrics

### Data Quality Indicators

```yaml
quality_metrics:
  # Completeness
  data_completeness: 0.98  # 98% of expected data present

  # Accuracy
  sensor_accuracy: 0.95    # 95% sensor reading accuracy
  timestamp_sync: 0.99     # 99% timestamp synchronization

  # Consistency
  frame_rate_stability: 0.97  # 97% stable frame rate
  coordinate_frame_consistency: 1.0  # 100% consistent frames

  # Validity
  joint_limit_violations: 0.0  # 0% limit violations
  collision_detection: 0.0     # 0% collisions
```

### Validation Rules

```yaml
validation_rules:
  # Joint limits
  joint_positions:
    - min: -2π
    - max: 2π
    - units: "radians"

  # Gripper limits
  gripper_position:
    - min: 0.0
    - max: 0.085
    - units: "meters"

  # Image dimensions
  camera_image:
    - min_width: 64
    - min_height: 64
    - max_width: 1920
    - max_height: 1080

  # Timestamp consistency
  timestamps:
    - monotonic_increasing: true
    - max_gap: 0.1  # seconds
```

## Integration Examples

### VIMA Integration

```python
# VIMA expects multi-modal data
vima_dataset = {
    'observations': {
        'image': camera_images,      # [B, T, H, W, C]
        'text': task_descriptions,   # [B, T, max_text_len]
        'joint_states': joint_data,  # [B, T, 6]
    },
    'actions': joint_targets,        # [B, T, 6]
    'rewards': rewards,              # [B, T]
}
```

### Droid Integration

```python
# Droid expects episode-based structure
droid_dataset = {
    'episodes': [{
        'observations': episode_obs,
        'actions': episode_actions,
        'rewards': episode_rewards,
        'terminals': done_flags,
        'metadata': episode_metadata,
    } for episode in episodes]
}
```

### LeRobot Integration

```python
# LeRobot expects HDF5 format
lerobot_dataset = {
    'episode_0': {
        'observations': observations,
        'actions': actions,
        'rewards': rewards,
        'metadata': metadata,
    }
}
```

## Future Extensions

### Planned Schema Additions

```yaml
future_features:
  # Multi-robot support
  multi_robot:
    robot_ids: ["ur16e_01", "ur16e_02"]
    coordination: "leader_follower"

  # Human demonstration
  human_demo:
    motion_capture: "optitrack"
    hand_tracking: "leap_motion"
    voice_commands: "audio_transcription"

  # Environment modeling
  environment:
    scene_graph: "3d_scene_reconstruction"
    object_detection: "yolo_v8"
    physics_simulation: "bullet_engine"

  # Task decomposition
  task_hierarchy:
    subtasks: ["approach", "grasp", "lift", "place"]
    dependencies: "task_graph"
    success_criteria: "subtask_validation"
```

## Implementation Notes

### Performance Considerations

- **Memory efficiency**: Use lazy loading for large datasets
- **I/O optimization**: Batch read/write operations
- **Compression**: Balance quality vs. storage size
- **Caching**: Implement LRU cache for frequently accessed data

### Scalability

- **Sharding**: Split large datasets across multiple files
- **Streaming**: Support streaming access for very large datasets
- **Distributed**: Enable distributed processing across nodes
- **Versioning**: Support dataset versioning and updates

### Monitoring

- **Data drift**: Track dataset statistics over time
- **Quality metrics**: Monitor data quality indicators
- **Usage patterns**: Analyze dataset access patterns
- **Performance**: Track loading and processing times

---

*This schema is designed to be a living document that evolves with the needs of the robot learning community. Feedback and contributions are welcome.*
