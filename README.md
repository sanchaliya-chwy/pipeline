# 🤖 Robot Learning Pipeline

A comprehensive pipeline for capturing, processing, and organizing robot learning data using the **runaround** C++ capture library and **Skynet** orchestration system.

## 🚀 Overview

This pipeline transforms raw ROS bags into robot-optimized learning datasets (HDF5, Parquet, MP4) that are:
- **ML-ready**: Optimized for robot learning algorithms
- **Efficient**: Binary formats for fast loading
- **Scalable**: Handles large datasets with episode segmentation
- **Integrated**: Works with Skynet orchestration

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   C++ Capture  │    │  Python Pipeline │    │   Skynet UI     │
│   (runaround)  │───▶│  (Processing)    │───▶│   (Dashboard)   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
   ROS Bags (.db3)      Robot Datasets         Web Interface
                     (HDF5, Parquet, MP4)    (Management)
```

## 📁 Project Structure

```
├── ROBOT_LEARNING_DATA_SCHEMA.md      # Complete data schema specification
├── README_ROBOT_LEARNING_SCHEMA.md    # Schema overview and examples
├── src/
│   ├── capture/
│   │   └── realtime_capture_manager.py    # C++ capture integration
│   ├── processing/
│   │   └── batch_processing_pipeline.py   # ROS bag → robot dataset
│   ├── core/
│   │   ├── simple_bag_processor.py        # Core bag processing
│   │   └── robot_binary_browser.py        # Dataset browser
│   └── skynet_integration/
│       └── integrated_skynet_dashboard.py # Unified web UI
```

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- ROS2 Humble
- Docker (optional)
- Skynet server running on port 8080

### Dependencies

```bash
pip install -r requirements.txt
```

### Core Requirements

```bash
pip install h5py numpy pandas flask requests
```

## 🚀 Quick Start

### 1. Start Skynet Server

```bash
cd src/orchestration/skynet
./gradlew bootRun
```

### 2. Launch Integrated Dashboard

```bash
python3 src/skynet_integration/integrated_skynet_dashboard.py
```

Open: http://localhost:8098

### 3. Process a ROS Bag

```bash
python3 src/processing/batch_processing_pipeline.py
```

## 📖 Usage

### Real-time Capture

The `RealtimeCaptureManager` integrates with the C++ `runaround` package:

```python
from src.capture.realtime_capture_manager import RealtimeCaptureManager

# Start capture session
capture = RealtimeCaptureManager()
result = capture.start_capture("my_session")

# Stop capture
capture.stop_capture()
```

### Batch Processing

Convert ROS bags to robot learning datasets:

```python
from src.processing.batch_processing_pipeline import BatchProcessingPipeline

# Process ROS bag
pipeline = BatchProcessingPipeline()
result = pipeline.process_ros_bag(
    bag_path="./my_robot_data.db3",
    task_name="robot_manipulation"
)
```

### Dataset Browsing

Browse and explore generated datasets:

```python
from src.core.robot_binary_browser import RobotBinaryBrowser

# Browse dataset
browser = RobotBinaryBrowser("./robot_dataset_binary/robot_learning_dataset.h5")
episodes = browser.get_episode_list()
```

## 🌐 Web Interface

The integrated dashboard provides:

- **Dashboard**: Overview of pipeline status
- **Capture**: Real-time capture management
- **Processing**: ROS bag processing
- **Datasets**: Dataset browsing and exploration

### API Endpoints

- `GET /api/pipeline/status` - Overall pipeline status
- `POST /api/capture/start` - Start capture session
- `POST /api/capture/stop` - Stop capture session
- `POST /api/processing/process` - Process ROS bag
- `GET /api/datasets` - List available datasets

## 📊 Data Formats

### Input
- **ROS Bags**: `.db3` files with sensor data
- **Topics**: Joint states, images, wrenches, transforms

### Output
- **HDF5**: Hierarchical binary data
- **Parquet**: Columnar data for analytics
- **MP4**: Video data (if applicable)
- **Metadata**: JSON configuration and statistics

### Episode Structure

```
episodes/
├── episode_001/
│   ├── observations/
│   │   ├── joint_positions.h5
│   │   ├── joint_velocities.h5
│   │   └── wrench_force.h5
│   ├── actions/
│   │   ├── joint_targets.h5
│   │   └── gripper_command.h5
│   └── metadata.json
└── episode_002/
    └── ...
```

## 🔧 Configuration

### Capture Settings

```python
capture_config = {
    "output_dir": "/tmp/ros_bags",
    "max_duration": 3600,  # 1 hour
    "compression": True,
    "topics": [
        "/camera/color/image_raw",
        "/joint_states", 
        "/wrench"
    ]
}
```

### Processing Settings

```python
processing_config = {
    "target_fps": 30,           # Target frequency
    "image_size": (224, 224),   # Standard image size
    "compression": "gzip",       # HDF5 compression
    "compression_opts": 9        # Compression level
}
```

## 🐳 Docker Support

### Build Image

```bash
docker build -f Dockerfile.pipeline -t robot-learning-pipeline .
```

### Run Container

```bash
docker run -p 8098:8098 -v /path/to/ros/bags:/data robot-learning-pipeline
```

## 🔍 Monitoring

### Health Checks

- **Skynet**: `/actuator/health`
- **Capture**: Session status and disk usage
- **Processing**: Job status and completion
- **Dashboard**: Real-time status updates

### Logging

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## 🧪 Testing

### Unit Tests

```bash
python3 -m pytest tests/
```

### Integration Tests

```bash
python3 tests/test_pipeline_integration.py
```

### Manual Testing

```bash
# Test capture
python3 src/capture/realtime_capture_manager.py

# Test processing
python3 src/processing/batch_processing_pipeline.py

# Test dashboard
python3 src/skynet_integration/integrated_skynet_dashboard.py
```

## 📈 Performance

### Benchmarks

- **Processing Speed**: ~100MB/s for typical ROS bags
- **Memory Usage**: ~2GB for 1GB ROS bag
- **Output Size**: 60-80% compression ratio
- **Loading Speed**: 10-50x faster than raw ROS bags

### Optimization Tips

1. **Use HDF5 compression** for large datasets
2. **Segment episodes** for better memory management
3. **Parallel processing** for multiple bags
4. **SSD storage** for faster I/O

## 🚨 Troubleshooting

### Common Issues

1. **Import Errors**: Check Python path and dependencies
2. **Skynet Connection**: Verify server is running on port 8080
3. **Permission Errors**: Check file/directory permissions
4. **Memory Issues**: Reduce batch size or enable compression

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Run with debug flags
python3 -u src/skynet_integration/integrated_skynet_dashboard.py --debug
```

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Make changes and test
4. Submit pull request

### Code Style

- Follow PEP 8
- Use type hints
- Add docstrings
- Include tests

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **runaround**: C++ ROS capture library
- **Skynet**: Orchestration framework
- **VIMA/DROID**: Research inspiration for data formats
- **LeRobot**: Robot learning dataset standards

## 📞 Support

- **Issues**: GitHub Issues
- **Documentation**: This README
- **Examples**: `examples/` directory
- **Community**: Skynet Discord/Slack

## 📚 Additional Documentation

- **Data Schema**: [ROBOT_LEARNING_DATA_SCHEMA.md](ROBOT_LEARNING_DATA_SCHEMA.md) - Complete data structure specification
- **Robot Learning Schema**: [README_ROBOT_LEARNING_SCHEMA.md](README_ROBOT_LEARNING_SCHEMA.md) - Schema overview and examples

---

**Made with ❤️ for robot learning**