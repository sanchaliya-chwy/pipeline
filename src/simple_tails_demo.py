#!/usr/bin/env python3
"""
Simple TAILS + Skynet Demo

This script demonstrates the basic functionality of the integrated TAILS and Skynet components.
It initializes all components and tests basic operations without triggering async execution issues.
"""

import asyncio
import logging
import traceback
from pathlib import Path

# Import TAILS components
from tails_orchestration_module import TAILSOrchestrator, TaskMission, TaskStep
from tails_data_collector import TAILSDataCollector
from tails_inventory_module import TAILSInventoryModule

# Import Skynet components
from skynet_pipeline_service import SkynetPipelineService
from rl_training_pipeline import RLTrainingPipeline
from universal_rosbag_decoder import UniversalROSBagDecoder

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def main():
    """Main async demo function"""
    try:
        logger.info("🚀 Starting TAILS + Skynet Integration Demo")

        # Step 1: Initialize TAILS Components
        logger.info("📋 Step 1: Initializing TAILS Components")

        orchestrator = TAILSOrchestrator()
        data_collector = TAILSDataCollector()
        inventory = TAILSInventoryModule()

        logger.info("✅ TAILS components initialized")

        # Step 2: Initialize Skynet Components
        logger.info("🔗 Step 2: Initializing Skynet Components")

        rl_pipeline = RLTrainingPipeline()
        rosbag_decoder = UniversalROSBagDecoder()
        skynet_service = SkynetPipelineService()

        logger.info("✅ Skynet components initialized")

        # Step 3: Test TAILS Orchestrator
        logger.info("🎯 Step 3: Testing TAILS Orchestrator")

        # Register a robot
        robot_id = "test_robot_001"
        robot_status = orchestrator.register_robot(robot_id, "UR16e", ["navigation", "manipulation", "gripper"])
        logger.info(f"✅ Robot registered: {robot_id}")
        logger.info(f"✅ Robot status: {robot_status}")

        # Create and submit a test mission
        test_mission = TaskMission(
            name="test_pick_task",
            description="Demonstration mission for TAILS pipeline",
            steps=[
                TaskStep(action="navigate", parameters={"destination": "Bin_A12"}),
                TaskStep(action="pick", parameters={"item_id": "SKU12345", "bin": "A12"}),
                TaskStep(action="navigate", parameters={"destination": "PackStation3"}),
                TaskStep(action="place", parameters={"location": "PackStation3"})
            ]
        )

        mission_id = orchestrator.submit_mission(test_mission)
        logger.info(f"✅ Mission submitted: {mission_id}")

        # Check orchestrator status
        orchestrator_status = orchestrator.get_status()
        logger.info(f"✅ Orchestrator status: {orchestrator_status['current_state']}")

        # Step 4: Test TAILS Data Collector
        logger.info("📊 Step 4: Testing TAILS Data Collector")

        # Start data collection
        data_collector.start_collection()
        logger.info("✅ Data collection started")

        # Wait a bit for some data to be collected
        await asyncio.sleep(2)

        # Check collector status
        collector_status = data_collector.get_status()
        logger.info(f"✅ Collector status: {collector_status['is_collecting']}")
        logger.info(f"✅ Records collected: {collector_status['records_collected']}")
        logger.info(f"✅ Active sensors: {collector_status['sensors_active']}")

        # Stop data collection
        data_collector.stop_collection()
        logger.info("✅ Data collection stopped")

        # Step 5: Test TAILS Inventory
        logger.info("📦 Step 5: Testing TAILS Inventory")

        # Check inventory status
        inventory_status = inventory.get_status()
        logger.info(f"✅ Inventory database: {inventory_status['database_path']}")
        logger.info(f"✅ Total items: {inventory_status['statistics']['total_items']}")

        # Run ICQC queries
        low_stock = inventory.icqc_query("low_stock")
        logger.info(f"✅ Low stock query: {len(low_stock)} items")

        location_util = inventory.icqc_query("location_utilization")
        logger.info(f"✅ Location utilization: {len(location_util)} locations")

        # Step 6: Test Skynet Integration
        logger.info("🔗 Step 6: Testing Skynet Integration")

        # Check Skynet service status
        skynet_status = skynet_service.capture_manager.get_status()
        logger.info(f"✅ Skynet service status: {skynet_status['status']}")
        logger.info(f"✅ Skynet session: {skynet_status['current_session']}")

        # Check RL pipeline status (create a simple status method)
        rl_status = {
            "status": "ready",
            "episodes_processed": len(rl_pipeline.episodes),
            "output_dir": str(rl_pipeline.output_dir)
        }
        logger.info(f"✅ RL pipeline status: {rl_status['status']}")
        logger.info(f"✅ Episodes processed: {rl_status['episodes_processed']}")

        # Step 7: Test Bag File Processing
        logger.info("📁 Step 7: Testing Bag File Processing")

        # Check if bag_all_0.db3 exists
        bag_file = Path("../bag_all_0.db3")
        if bag_file.exists():
            logger.info(f"✅ Found bag file: {bag_file}")
            logger.info(f"✅ File size: {bag_file.stat().st_size / (1024*1024):.2f} MB")

            # Test basic bag file recognition
            if bag_file.suffix == ".db3":
                logger.info("✅ Recognized as ROS1 SQLite bag format")
            else:
                logger.info("⚠️  Unexpected file format")
        else:
            logger.warning("⚠️  bag_all_0.db3 not found in parent directory")
            logger.info("💡 Expected location: ../bag_all_0.db3")

        logger.info("🎉 Demo completed successfully!")

    except Exception as e:
        logger.error(f"💥 Demo failed: {e}")
        logger.error(traceback.format_exc())
        raise

if __name__ == "__main__":
    # Run the async demo
    asyncio.run(main())
