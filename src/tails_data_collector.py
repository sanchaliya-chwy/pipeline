#!/usr/bin/env python3
"""
TAILS Data Collector Module
Collects data from all relevant sensors and digital inputs with full fidelity.
Implements Data Filter for 70-90% data reduction for ML training.
"""

import json
import logging
import time
import threading
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
from pathlib import Path
import asyncio
from datetime import datetime
import queue
import sqlite3
import h5py
import numpy as np
from collections import defaultdict

logger = logging.getLogger(__name__)

@dataclass
class SensorConfig:
    """Sensor configuration for data collection"""
    sensor_id: str
    sensor_type: str
    interface: str  # ROS2, Modbus, HTTP, etc.
    topic_name: str = ""
    sample_rate: float = 10.0  # Hz
    data_format: str = "json"
    compression: bool = True
    critical: bool = False  # Safety-critical sensor

@dataclass
class DataRecord:
    """Individual data record from sensor"""
    sensor_id: str
    timestamp: float
    data: Any
    quality: float = 1.0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class TAILSDataCollector:
    """TAILS Data Collector for multi-sensor data capture"""
    
    def __init__(self, config_path: str = None, output_dir: str = "./tails_data"):
        self.config_path = Path(config_path) if config_path else Path("config/tails_sensors.json")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Configuration
        self.config = self._load_config()
        self.sensors: Dict[str, SensorConfig] = {}
        self.active_collectors: Dict[str, Any] = {}
        
        # Data storage
        self.data_queue = queue.Queue(maxsize=10000)
        self.ros_bag_writer = None
        self.h5_writer = None
        self.sqlite_writer = None
        
        # Collection state
        self.is_collecting = False
        self.collection_thread = None
        self.start_time = None
        
        # Statistics
        self.stats = {
            "records_collected": 0,
            "bytes_stored": 0,
            "sensors_active": 0,
            "errors": 0,
            "last_record_time": 0
        }
        
        # Initialize components
        self._init_sensors()
        self._init_storage()
        
        logger.info("TAILS Data Collector initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load sensor configuration"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                logger.info(f"Loaded sensor config from {self.config_path}")
                return config
            else:
                logger.warning(f"Config file not found: {self.config_path}")
                return self._get_default_config()
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default sensor configuration for BOS3 lab"""
        return {
            "sensors": {
                "camera_01": {
                    "sensor_type": "RGB_Camera",
                    "interface": "ROS2",
                    "topic_name": "/camera/color/image_raw",
                    "sample_rate": 30.0,
                    "data_format": "sensor_msgs/Image",
                    "compression": True,
                    "critical": False
                },
                "depth_01": {
                    "sensor_type": "Depth_Camera",
                    "interface": "ROS2",
                    "topic_name": "/camera/depth/image_raw",
                    "sample_rate": 30.0,
                    "data_format": "sensor_msgs/Image",
                    "compression": True,
                    "critical": False
                },
                "joint_states": {
                    "sensor_type": "Joint_States",
                    "interface": "ROS2",
                    "topic_name": "/joint_states",
                    "sample_rate": 100.0,
                    "data_format": "sensor_msgs/JointState",
                    "compression": False,
                    "critical": True
                },
                "wrench": {
                    "sensor_type": "Force_Torque",
                    "interface": "ROS2",
                    "topic_name": "/wrench",
                    "sample_rate": 100.0,
                    "data_format": "geometry_msgs/WrenchStamped",
                    "compression": False,
                    "critical": True
                },
                "conveyor_encoder": {
                    "sensor_type": "Encoder",
                    "interface": "Modbus",
                    "topic_name": "conveyor_1_speed",
                    "sample_rate": 10.0,
                    "data_format": "float32",
                    "compression": False,
                    "critical": True
                },
                "light_curtain": {
                    "sensor_type": "Safety_Sensor",
                    "interface": "Digital_IO",
                    "topic_name": "light_curtain_status",
                    "sample_rate": 100.0,
                    "data_format": "bool",
                    "compression": False,
                    "critical": True
                }
            },
            "storage": {
                "primary_format": "rosbag",
                "backup_format": "hdf5",
                "compression": True,
                "max_file_size": "1GB",
                "retention_days": 30
            },
            "filtering": {
                "enable_data_filter": True,
                "reduction_target": 0.8,  # 80% reduction
                "ml_focus": True,
                "quality_threshold": 0.7
            }
        }
    
    def _init_sensors(self):
        """Initialize sensor configurations"""
        for sensor_id, sensor_config in self.config["sensors"].items():
            sensor = SensorConfig(
                sensor_id=sensor_id,
                **sensor_config
            )
            self.sensors[sensor_id] = sensor
        logger.info(f"Initialized {len(self.sensors)} sensors")
    
    def _init_storage(self):
        """Initialize data storage systems"""
        try:
            # Initialize ROS bag writer
            self._init_ros_bag_writer()
            
            # Initialize HDF5 writer
            self._init_h5_writer()
            
            # Initialize SQLite writer for metadata
            self._init_sqlite_writer()
            
        except Exception as e:
            logger.error(f"Failed to initialize storage: {e}")
    
    def _init_ros_bag_writer(self):
        """Initialize ROS bag writer"""
        try:
            from rosbags.rosbag2 import Writer
            bag_path = self.output_dir / f"tails_data_{int(time.time())}.db3"
            self.ros_bag_writer = Writer(bag_path)
            self.ros_bag_writer.open()
            logger.info(f"ROS bag writer initialized: {bag_path}")
        except ImportError:
            logger.warning("ROS bags library not available, using mock writer")
            self.ros_bag_writer = MockROSBagWriter()
    
    def _init_h5_writer(self):
        """Initialize HDF5 writer for structured data"""
        try:
            h5_path = self.output_dir / f"tails_data_{int(time.time())}.h5"
            self.h5_writer = h5py.File(h5_path, 'w')
            
            # Create groups for different data types
            self.h5_writer.create_group('sensors')
            self.h5_writer.create_group('events')
            self.h5_writer.create_group('metadata')
            
            logger.info(f"HDF5 writer initialized: {h5_path}")
        except Exception as e:
            logger.error(f"Failed to initialize HDF5 writer: {e}")
            self.h5_writer = None
    
    def _init_sqlite_writer(self):
        """Initialize SQLite writer for metadata and indexing"""
        try:
            db_path = self.output_dir / "tails_metadata.db"
            self.sqlite_writer = sqlite3.connect(db_path)
            
            # Create tables
            self.sqlite_writer.execute("""
                CREATE TABLE IF NOT EXISTS sensor_records (
                    id INTEGER PRIMARY KEY,
                    sensor_id TEXT,
                    timestamp REAL,
                    data_size INTEGER,
                    quality REAL,
                    metadata TEXT
                )
            """)
            
            self.sqlite_writer.execute("""
                CREATE TABLE IF NOT EXISTS collection_sessions (
                    id INTEGER PRIMARY KEY,
                    start_time REAL,
                    end_time REAL,
                    total_records INTEGER,
                    total_bytes INTEGER,
                    status TEXT
                )
            """)
            
            self.sqlite_writer.commit()
            logger.info(f"SQLite writer initialized: {db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize SQLite writer: {e}")
            self.sqlite_writer = None
    
    def start_collection(self):
        """Start data collection from all sensors"""
        if self.is_collecting:
            logger.warning("Data collection already active")
            return False
        
        self.is_collecting = True
        self.start_time = time.time()
        
        # Start collection thread
        self.collection_thread = threading.Thread(target=self._collection_worker)
        self.collection_thread.daemon = True
        self.collection_thread.start()
        
        # Start individual sensor collectors
        for sensor_id, sensor in self.sensors.items():
            self._start_sensor_collector(sensor)
        
        logger.info("Data collection started")
        return True
    
    def stop_collection(self):
        """Stop data collection"""
        if not self.is_collecting:
            logger.warning("Data collection not active")
            return
        
        self.is_collecting = False
        
        # Stop sensor collectors
        for collector in self.active_collectors.values():
            if hasattr(collector, 'stop'):
                collector.stop()
        
        # Wait for collection thread
        if self.collection_thread and self.collection_thread.is_alive():
            self.collection_thread.join(timeout=5.0)
        
        # Close storage writers
        self._close_storage()
        
        # Record session
        self._record_collection_session()
        
        logger.info("Data collection stopped")
    
    def _start_sensor_collector(self, sensor: SensorConfig):
        """Start collecting data from a specific sensor"""
        try:
            if sensor.interface == "ROS2":
                collector = self._create_ros2_collector(sensor)
            elif sensor.interface == "Modbus":
                collector = self._create_modbus_collector(sensor)
            elif sensor.interface == "Digital_IO":
                collector = self._create_digital_io_collector(sensor)
            else:
                logger.warning(f"Unknown interface type: {sensor.interface}")
                return
            
            self.active_collectors[sensor.sensor_id] = collector
            collector.start()
            self.stats["sensors_active"] += 1
            
        except Exception as e:
            logger.error(f"Failed to start collector for {sensor.sensor_id}: {e}")
            self.stats["errors"] += 1
    
    def _create_ros2_collector(self, sensor: SensorConfig):
        """Create ROS2-based data collector"""
        try:
            from .tails_ros2_collector import TAILSROS2Collector
            return TAILSROS2Collector(sensor, self.data_queue)
        except ImportError:
            logger.warning("ROS2 collector not available, using mock")
            return MockSensorCollector(sensor, self.data_queue)
    
    def _create_modbus_collector(self, sensor: SensorConfig):
        """Create Modbus-based data collector"""
        try:
            from .tails_modbus_collector import TAILSModbusCollector
            return TAILSModbusCollector(sensor, self.data_queue)
        except ImportError:
            logger.warning("Modbus collector not available, using mock")
            return MockSensorCollector(sensor, self.data_queue)
    
    def _create_digital_io_collector(self, sensor: SensorConfig):
        """Create Digital I/O-based data collector"""
        try:
            from .tails_digital_io_collector import TAILSDigitalIOCollector
            return TAILSDigitalIOCollector(sensor, self.data_queue)
        except ImportError:
            logger.warning("Digital I/O collector not available, using mock")
            return MockSensorCollector(sensor, self.data_queue)
    
    def _collection_worker(self):
        """Main collection worker thread"""
        logger.info("Collection worker started")
        
        while self.is_collecting:
            try:
                # Process data records
                try:
                    record = self.data_queue.get(timeout=1.0)
                    self._process_data_record(record)
                    self.data_queue.task_done()
                except queue.Empty:
                    continue
                
            except Exception as e:
                logger.error(f"Error in collection worker: {e}")
                self.stats["errors"] += 1
        
        logger.info("Collection worker stopped")
    
    def _process_data_record(self, record: DataRecord):
        """Process individual data record"""
        try:
            # Store in ROS bag
            if self.ros_bag_writer:
                self._store_in_rosbag(record)
            
            # Store in HDF5
            if self.h5_writer:
                self._store_in_h5(record)
            
            # Store metadata in SQLite
            if self.sqlite_writer:
                self._store_metadata(record)
            
            # Update statistics
            self.stats["records_collected"] += 1
            self.stats["last_record_time"] = time.time()
            
            # Apply data filtering if enabled
            if self.config["filtering"]["enable_data_filter"]:
                self._apply_data_filter(record)
            
        except Exception as e:
            logger.error(f"Failed to process data record: {e}")
            self.stats["errors"] += 1
    
    def _store_in_rosbag(self, record: DataRecord):
        """Store data in ROS bag"""
        try:
            if hasattr(self.ros_bag_writer, 'write'):
                # Real ROS bag writer
                self.ros_bag_writer.write(record.topic_name, record.data, record.timestamp)
            else:
                # Mock writer
                self.ros_bag_writer.write_record(record)
        except Exception as e:
            logger.error(f"Failed to store in ROS bag: {e}")
    
    def _store_in_h5(self, record: DataRecord):
        """Store data in HDF5 file"""
        try:
            sensor_group = self.h5_writer['sensors']
            
            # Create sensor group if doesn't exist
            if record.sensor_id not in sensor_group:
                sensor_group.create_group(record.sensor_id)
            
            sensor_data = sensor_group[record.sensor_id]
            
            # Store data with timestamp
            timestamp_key = f"timestamp_{int(record.timestamp)}"
            if isinstance(record.data, np.ndarray):
                sensor_data.create_dataset(timestamp_key, data=record.data, compression="gzip")
            else:
                sensor_data.create_dataset(timestamp_key, data=str(record.data))
            
        except Exception as e:
            logger.error(f"Failed to store in HDF5: {e}")
    
    def _store_metadata(self, record: DataRecord):
        """Store metadata in SQLite"""
        try:
            metadata_json = json.dumps(record.metadata) if record.metadata else "{}"
            
            self.sqlite_writer.execute("""
                INSERT INTO sensor_records 
                (sensor_id, timestamp, data_size, quality, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (
                record.sensor_id,
                record.timestamp,
                len(str(record.data)),
                record.quality,
                metadata_json
            ))
            
            self.sqlite_writer.commit()
            
        except Exception as e:
            logger.error(f"Failed to store metadata: {e}")
    
    def _apply_data_filter(self, record: DataRecord):
        """Apply data filtering for ML training"""
        try:
            # Quality-based filtering
            if record.quality < self.config["filtering"]["quality_threshold"]:
                return  # Skip low-quality data
            
            # ML-focused filtering
            if self.config["filtering"]["ml_focus"]:
                if self._is_ml_relevant(record):
                    self._store_filtered_data(record)
            
        except Exception as e:
            logger.error(f"Data filtering failed: {e}")
    
    def _is_ml_relevant(self, record: DataRecord) -> bool:
        """Determine if data is relevant for ML training"""
        # Focus on manipulation-relevant data
        ml_relevant_types = [
            "Joint_States", "Force_Torque", "RGB_Camera", 
            "Depth_Camera", "Safety_Sensor"
        ]
        
        sensor = self.sensors.get(record.sensor_id)
        if sensor and sensor.sensor_type in ml_relevant_types:
            return True
        
        return False
    
    def _store_filtered_data(self, record: DataRecord):
        """Store filtered data for ML training"""
        try:
            # Create filtered data directory
            filtered_dir = self.output_dir / "ml_filtered"
            filtered_dir.mkdir(exist_ok=True)
            
            # Store in ML-optimized format
            ml_file = filtered_dir / f"ml_data_{int(time.time())}.h5"
            
            with h5py.File(ml_file, 'a') as f:
                # Create episode structure
                episode_group = f.create_group(f"episode_{int(record.timestamp)}")
                episode_group.attrs['sensor_id'] = record.sensor_id
                episode_group.attrs['timestamp'] = record.timestamp
                episode_group.attrs['quality'] = record.quality
                
                # Store data
                if isinstance(record.data, np.ndarray):
                    episode_group.create_dataset('data', data=record.data, compression="gzip")
                else:
                    episode_group.create_dataset('data', data=str(record.data))
                
                # Store metadata
                if record.metadata:
                    metadata_group = episode_group.create_group('metadata')
                    for key, value in record.metadata.items():
                        metadata_group.attrs[key] = str(value)
            
        except Exception as e:
            logger.error(f"Failed to store filtered data: {e}")
    
    def _close_storage(self):
        """Close all storage writers"""
        try:
            if self.ros_bag_writer:
                if hasattr(self.ros_bag_writer, 'close'):
                    self.ros_bag_writer.close()
                else:
                    self.ros_bag_writer.close_writer()
            
            if self.h5_writer:
                self.h5_writer.close()
            
            if self.sqlite_writer:
                self.sqlite_writer.close()
                
        except Exception as e:
            logger.error(f"Error closing storage: {e}")
    
    def _record_collection_session(self):
        """Record collection session statistics"""
        try:
            if self.sqlite_writer:
                end_time = time.time()
                duration = end_time - self.start_time if self.start_time else 0
                
                self.sqlite_writer.execute("""
                    INSERT INTO collection_sessions 
                    (start_time, end_time, total_records, total_bytes, status)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    self.start_time,
                    end_time,
                    self.stats["records_collected"],
                    self.stats["bytes_stored"],
                    "completed"
                ))
                
                self.sqlite_writer.commit()
                
        except Exception as e:
            logger.error(f"Failed to record session: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current collector status"""
        return {
            "is_collecting": self.is_collecting,
            "sensors_active": self.stats["sensors_active"],
            "total_sensors": len(self.sensors),
            "records_collected": self.stats["records_collected"],
            "queue_size": self.data_queue.qsize(),
            "errors": self.stats["errors"],
            "last_record_time": self.stats["last_record_time"],
            "output_directory": str(self.output_dir)
        }
    
    def get_sensor_status(self) -> Dict[str, Dict]:
        """Get status of individual sensors"""
        status = {}
        for sensor_id, sensor in self.sensors.items():
            collector = self.active_collectors.get(sensor_id)
            status[sensor_id] = {
                "type": sensor.sensor_type,
                "interface": sensor.interface,
                "sample_rate": sensor.sample_rate,
                "active": collector is not None,
                "critical": sensor.critical
            }
        return status

class MockROSBagWriter:
    """Mock ROS bag writer for testing"""
    def write_record(self, record: DataRecord):
        logger.debug(f"Mock ROS bag: {record.sensor_id} at {record.timestamp}")

class MockSensorCollector:
    """Mock sensor collector for testing"""
    def __init__(self, sensor: SensorConfig, data_queue: queue.Queue):
        self.sensor = sensor
        self.data_queue = data_queue
        self.is_running = False
        self.collection_thread = None
    
    def start(self):
        """Start mock data collection"""
        self.is_running = True
        self.collection_thread = threading.Thread(target=self._mock_collector)
        self.collection_thread.daemon = True
        self.collection_thread.start()
    
    def stop(self):
        """Stop mock data collection"""
        self.is_running = False
        if self.collection_thread:
            self.collection_thread.join(timeout=1.0)
    
    def _mock_collector(self):
        """Generate mock sensor data"""
        while self.is_running:
            try:
                # Generate mock data based on sensor type
                if self.sensor.sensor_type == "RGB_Camera":
                    data = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                elif self.sensor.sensor_type == "Joint_States":
                    data = np.random.uniform(-3.14, 3.14, 6)
                elif self.sensor.sensor_type == "Force_Torque":
                    data = np.random.uniform(-100, 100, 6)
                else:
                    data = f"mock_data_{int(time.time())}"
                
                record = DataRecord(
                    sensor_id=self.sensor.sensor_id,
                    timestamp=time.time(),
                    data=data,
                    quality=0.9,
                    metadata={"source": "mock"}
                )
                
                self.data_queue.put(record)
                time.sleep(1.0 / self.sensor.sample_rate)
                
            except Exception as e:
                logger.error(f"Mock collector error: {e}")
                time.sleep(1.0)

# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Create data collector
    collector = TAILSDataCollector()
    
    # Start collection
    collector.start_collection()
    
    try:
        # Let it run for a while
        time.sleep(10)
        
        # Check status
        status = collector.get_status()
        print(f"Collector status: {status}")
        
        sensor_status = collector.get_sensor_status()
        print(f"Sensor status: {sensor_status}")
        
    except KeyboardInterrupt:
        print("\nStopping collection...")
    
    finally:
        collector.stop_collection()
        print("Collection stopped")
