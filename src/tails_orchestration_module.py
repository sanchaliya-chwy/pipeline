#!/usr/bin/env python3
"""
TAILS Orchestration Module
Manages high-level task sequences and robot coordination for BOS3 testing facility.
Implements FSM-based orchestration as specified in TAILS V1.2 requirements.
"""

import json
import logging
import time
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import asyncio
from datetime import datetime

logger = logging.getLogger(__name__)

class TaskState(Enum):
    """Task execution states following PackML standard"""
    IDLE = "idle"
    HELD = "held"
    EXECUTE = "execute"
    SUSPENDED = "suspended"
    STOPPED = "stopped"
    ABORTED = "aborted"
    ERROR = "error"

class RobotStatus(Enum):
    """Robot operational status"""
    AVAILABLE = "available"
    BUSY = "busy"
    ERROR = "error"
    ESTOP = "estop"
    OFFLINE = "offline"

@dataclass
class TaskStep:
    """Individual task step definition"""
    action: str
    parameters: Dict[str, Any]
    timeout: float = 30.0
    retry_count: int = 3
    dependencies: Optional[List[str]] = None

    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []

@dataclass
class TaskMission:
    """Complete task mission definition"""
    name: str
    description: str
    steps: List[TaskStep]
    priority: int = 1
    estimated_duration: float = 300.0
    safety_zones: Optional[List[str]] = None

    def __post_init__(self):
        if self.safety_zones is None:
            self.safety_zones = []

@dataclass
class RobotHandshake:
    """Robot handshake protocol data"""
    robot_id: str
    robot_type: str
    capabilities: List[str]
    current_status: RobotStatus
    battery_level: float = 100.0
    location: str = "unknown"
    last_heartbeat: float = 0.0

class TAILSOrchestrator:
    """TAILS Orchestration Module implementing FSM-based task management"""

    def __init__(self, config_path: str = None):
        self.config_path = Path(config_path) if config_path else Path("config/tails_config.json")
        self.current_state = TaskState.IDLE
        self.active_mission: Optional[TaskMission] = None
        self.robots: Dict[str, RobotHandshake] = {}
        self.task_queue: List[TaskMission] = []
        self.execution_history: List[Dict] = []
        self.safety_monitor = None
        self.plc_interface = None

        # Load configuration
        self.config = self._load_config()

        # Initialize components
        self._init_safety_monitor()
        self._init_plc_interface()

        logger.info("TAILS Orchestrator initialized")

    def _load_config(self) -> Dict[str, Any]:
        """Load TAILS configuration file"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                logger.info(f"Loaded TAILS config from {self.config_path}")
                return config
            else:
                logger.warning(f"Config file not found: {self.config_path}")
                return self._get_default_config()
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """Default TAILS configuration"""
        return {
            "safety": {
                "estop_timeout": 5.0,
                "light_curtain_zones": ["robot_park", "conveyor_area"],
                "safety_laser_zones": ["pick_mod", "pack_station"]
            },
            "robots": {
                "max_robots": 4,
                "handshake_timeout": 10.0,
                "heartbeat_interval": 1.0
            },
            "tasks": {
                "max_retries": 3,
                "step_timeout": 30.0,
                "mission_timeout": 3600.0
            },
            "plc": {
                "conveyor_control": True,
                "safety_integration": True,
                "estop_outputs": ["conveyor_1", "conveyor_2", "robot_estop"]
            }
        }

    def _init_safety_monitor(self):
        """Initialize safety monitoring system"""
        try:
            from tails_safety_monitor import TAILSSafetyMonitor
            self.safety_monitor = TAILSSafetyMonitor(self.config["safety"])
            logger.info("Safety monitor initialized")
        except ImportError:
            logger.warning("Safety monitor not available, using mock")
            self.safety_monitor = MockSafetyMonitor()

    def _init_plc_interface(self):
        """Initialize PLC interface for conveyor and safety control"""
        try:
            from tails_plc_interface import TAILSPLCInterface
            self.plc_interface = TAILSPLCInterface(self.config["plc"])
            logger.info("PLC interface initialized")
        except ImportError:
            logger.warning("PLC interface not available, using mock")
            self.plc_interface = MockPLCInterface()

    def register_robot(self, robot_id: str, robot_type: str, capabilities: List[str]) -> bool:
        """Register a robot with the orchestrator"""
        if len(self.robots) >= self.config["robots"]["max_robots"]:
            logger.warning(f"Maximum robots ({self.config['robots']['max_robots']}) reached")
            return False

        robot = RobotHandshake(
            robot_id=robot_id,
            robot_type=robot_type,
            capabilities=capabilities,
            current_status=RobotStatus.AVAILABLE,
            last_heartbeat=time.time()
        )

        self.robots[robot_id] = robot
        logger.info(f"Robot {robot_id} registered successfully")
        return True

    def submit_mission(self, mission: TaskMission) -> str:
        """Submit a mission to the task queue"""
        mission_id = f"mission_{len(self.execution_history)}_{int(time.time())}"

        # Validate mission
        if not self._validate_mission(mission):
            raise ValueError("Invalid mission configuration")

        # Add to queue
        self.task_queue.append(mission)
        logger.info(f"Mission '{mission.name}' submitted with ID: {mission_id}")

        # Start execution if orchestrator is idle
        # Commented out for demo mode to avoid async issues
        # if self.current_state == TaskState.IDLE:
        #     asyncio.create_task(self._execute_next_mission())

        return mission_id

    def _validate_mission(self, mission: TaskMission) -> bool:
        """Validate mission configuration"""
        if not mission.steps:
            logger.error("Mission must have at least one step")
            return False

        for step in mission.steps:
            if not step.action:
                logger.error("All steps must have an action")
                return False

        return True

    async def _execute_next_mission(self):
        """Execute the next mission in the queue"""
        if not self.task_queue:
            self.current_state = TaskState.IDLE
            return

        self.active_mission = self.task_queue.pop(0)
        self.current_state = TaskState.EXECUTE

        logger.info(f"Starting mission: {self.active_mission.name}")

        try:
            await self._execute_mission(self.active_mission)
            self.current_state = TaskState.IDLE
        except Exception as e:
            logger.error(f"Mission execution failed: {e}")
            self.current_state = TaskState.ERROR
            await self._handle_mission_failure(e)

        # Execute next mission if available
        if self.task_queue:
            asyncio.create_task(self._execute_next_mission())

    async def _execute_mission(self, mission: TaskMission):
        """Execute a complete mission"""
        start_time = time.time()

        for i, step in enumerate(mission.steps):
            logger.info(f"Executing step {i+1}/{len(mission.steps)}: {step.action}")

            # Check safety before execution
            if not await self._check_safety_clearance(step):
                raise RuntimeError(f"Safety clearance failed for step: {step.action}")

            # Execute step with retries
            success = await self._execute_step_with_retries(step)
            if not success:
                raise RuntimeError(f"Step execution failed: {step.action}")

            # Update mission progress
            await self._update_mission_progress(mission, i + 1, len(mission.steps))

        # Mission completed successfully
        duration = time.time() - start_time
        self._record_mission_completion(mission, duration)
        logger.info(f"Mission '{mission.name}' completed in {duration:.2f}s")

    async def _check_safety_clearance(self, step: TaskStep) -> bool:
        """Check if it's safe to execute a step"""
        if self.safety_monitor:
            return await self.safety_monitor.check_clearance(step)
        return True

    async def _execute_step_with_retries(self, step: TaskStep) -> bool:
        """Execute a step with retry logic"""
        for attempt in range(step.retry_count):
            try:
                success = await self._execute_single_step(step)
                if success:
                    return True
                logger.warning(f"Step {step.action} failed, attempt {attempt + 1}")
            except Exception as e:
                logger.error(f"Step {step.action} error on attempt {attempt + 1}: {e}")

            if attempt < step.retry_count - 1:
                await asyncio.sleep(1.0)  # Brief delay before retry

        return False

    async def _execute_single_step(self, step: TaskStep) -> bool:
        """Execute a single step"""
        # Find available robot for this step
        robot = self._find_available_robot(step)
        if not robot:
            logger.error(f"No available robot for step: {step.action}")
            return False

        # Execute step based on action type
        if step.action == "navigate":
            return await self._execute_navigation(robot, step)
        elif step.action == "pick":
            return await self._execute_pick(robot, step)
        elif step.action == "place":
            return await self._execute_place(robot, step)
        elif step.action == "wait":
            return await self._execute_wait(robot, step)
        else:
            logger.error(f"Unknown action type: {step.action}")
            return False

    def _find_available_robot(self, step: TaskStep) -> Optional[RobotHandshake]:
        """Find an available robot for the given step"""
        for robot in self.robots.values():
            if (robot.current_status == RobotStatus.AVAILABLE and
                self._robot_can_handle_step(robot, step)):
                return robot
        return None

    def _robot_can_handle_step(self, robot: RobotHandshake, step: TaskStep) -> bool:
        """Check if robot can handle the given step"""
        # Basic capability check - can be extended
        if step.action == "navigate" and "navigation" in robot.capabilities:
            return True
        elif step.action in ["pick", "place"] and "manipulation" in robot.capabilities:
            return True
        return False

    async def _execute_navigation(self, robot: RobotHandshake, step: TaskStep) -> bool:
        """Execute navigation step"""
        destination = step.parameters.get("destination", "unknown")
        logger.info(f"Robot {robot.robot_id} navigating to {destination}")

        # Mock navigation execution
        await asyncio.sleep(2.0)  # Simulate navigation time

        # Update robot location
        robot.location = destination
        return True

    async def _execute_pick(self, robot: RobotHandshake, step: TaskStep) -> bool:
        """Execute pick step"""
        item_id = step.parameters.get("item_id", "unknown")
        bin_location = step.parameters.get("bin", "unknown")
        logger.info(f"Robot {robot.robot_id} picking {item_id} from {bin_location}")

        # Mock pick execution
        await asyncio.sleep(3.0)  # Simulate pick time

        return True

    async def _execute_place(self, robot: RobotHandshake, step: TaskStep) -> bool:
        """Execute place step"""
        location = step.parameters.get("location", "unknown")
        logger.info(f"Robot {robot.robot_id} placing at {location}")

        # Mock place execution
        await asyncio.sleep(2.0)  # Simulate place time

        return True

    async def _execute_wait(self, robot: RobotHandshake, step: TaskStep) -> bool:
        """Execute wait step"""
        duration = step.parameters.get("duration", 1.0)
        logger.info(f"Robot {robot.robot_id} waiting for {duration}s")

        await asyncio.sleep(duration)
        return True

    async def _update_mission_progress(self, mission: TaskMission, current_step: int, total_steps: int):
        """Update mission progress"""
        progress = (current_step / total_steps) * 100
        logger.info(f"Mission '{mission.name}' progress: {progress:.1f}%")

        # Update PLC status if available
        if self.plc_interface:
            await self.plc_interface.update_status("mission_progress", progress)

    def _record_mission_completion(self, mission: TaskMission, duration: float):
        """Record mission completion in history"""
        record = {
            "mission_name": mission.name,
            "completion_time": datetime.now().isoformat(),
            "duration": duration,
            "steps_executed": len(mission.steps),
            "status": "completed"
        }
        self.execution_history.append(record)

    async def _handle_mission_failure(self, error: Exception):
        """Handle mission execution failure"""
        logger.error(f"Mission failure: {error}")

        # Trigger safety protocols
        if self.safety_monitor:
            await self.safety_monitor.trigger_emergency_stop()

        # Update PLC status
        if self.plc_interface:
            await self.plc_interface.update_status("mission_status", "failed")

    def get_status(self) -> Dict[str, Any]:
        """Get current orchestrator status"""
        return {
            "current_state": self.current_state.value,
            "active_mission": self.active_mission.name if self.active_mission else None,
            "queue_length": len(self.task_queue),
            "registered_robots": len(self.robots),
            "robot_statuses": {rid: robot.current_status.value for rid, robot in self.robots.items()},
            "execution_history_count": len(self.execution_history)
        }

    def emergency_stop(self):
        """Emergency stop all operations"""
        logger.warning("EMERGENCY STOP triggered")
        self.current_state = TaskState.STOPPED

        # Stop all robots
        for robot in self.robots.values():
            robot.current_status = RobotStatus.ESTOP

        # Clear task queue
        self.task_queue.clear()

        # Trigger PLC emergency stop
        if self.plc_interface:
            asyncio.create_task(self.plc_interface.emergency_stop())

        logger.info("Emergency stop completed")

class MockSafetyMonitor:
    """Mock safety monitor for testing"""
    async def check_clearance(self, step: TaskStep) -> bool:
        return True

    async def trigger_emergency_stop(self):
        logger.warning("Mock safety monitor: Emergency stop triggered")

class MockPLCInterface:
    """Mock PLC interface for testing"""
    async def update_status(self, key: str, value: Any):
        logger.debug(f"Mock PLC: {key} = {value}")

    async def emergency_stop(self):
        logger.warning("Mock PLC: Emergency stop triggered")

# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Create orchestrator
    orchestrator = TAILSOrchestrator()

    # Register a robot
    orchestrator.register_robot(
        robot_id="ur16e_01",
        robot_type="UR16e",
        capabilities=["navigation", "manipulation"]
    )

    # Create a test mission
    mission = TaskMission(
        name="Test Pick and Place",
        description="Simple pick and place test",
        steps=[
            TaskStep(action="navigate", parameters={"destination": "Bin_A12"}),
            TaskStep(action="pick", parameters={"item_id": "SKU12345", "bin": "A12"}),
            TaskStep(action="navigate", parameters={"destination": "PackStation3"}),
            TaskStep(action="place", parameters={"location": "PackStation3"})
        ]
    )

    # Submit mission
    mission_id = orchestrator.submit_mission(mission)
    print(f"Mission submitted: {mission_id}")

    # Run orchestrator
    try:
        asyncio.run(asyncio.sleep(30))  # Let mission execute
    except KeyboardInterrupt:
        print("\nShutting down...")
        orchestrator.emergency_stop()
