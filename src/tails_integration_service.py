#!/usr/bin/env python3
"""
TAILS Integration Service
Main service that integrates Orchestration, Data Collection, and Inventory modules.
Provides RESTful API for managing the complete TAILS system for BOS3 testing facility.
"""

import json
import logging
import time
import asyncio
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import threading

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

# Import TAILS modules
from tails_orchestration_module import TAILSOrchestrator, TaskMission, TaskStep
from tails_data_collector import TAILSDataCollector
from tails_inventory_module import TAILSInventoryModule

logger = logging.getLogger(__name__)

class TAILSIntegrationService:
    """Main TAILS integration service"""

    def __init__(self, config_path: str = None):
        self.config_path = Path(config_path) if config_path else Path("config/tails_config.json")

        # Initialize TAILS modules
        self.orchestrator = TAILSOrchestrator()
        self.data_collector = TAILSDataCollector()
        self.inventory = TAILSInventoryModule()

        # Service state
        self.is_running = False
        self.start_time = None

        # Statistics
        self.stats = {
            "service_uptime": 0,
            "missions_executed": 0,
            "data_records_collected": 0,
            "inventory_transactions": 0
        }

        # Initialize Flask app
        self.app = Flask(__name__)
        CORS(self.app)
        self._setup_routes()

        logger.info("TAILS Integration Service initialized")

    def _setup_routes(self):
        """Setup Flask API routes"""

        @self.app.route('/api/status', methods=['GET'])
        def get_status():
            """Get overall TAILS service status"""
            return jsonify(self.get_status())

        @self.app.route('/api/orchestrator/status', methods=['GET'])
        def get_orchestrator_status():
            """Get orchestrator status"""
            return jsonify(self.orchestrator.get_status())

        @self.app.route('/api/orchestrator/robots', methods=['GET'])
        def get_robots():
            """Get registered robots"""
            return jsonify({
                "robots": list(self.orchestrator.robots.keys()),
                "total": len(self.orchestrator.robots)
            })

        @self.app.route('/api/orchestrator/robots', methods=['POST'])
        def register_robot():
            """Register a new robot"""
            try:
                data = request.get_json()
                robot_id = data.get('robot_id')
                robot_type = data.get('robot_type')
                capabilities = data.get('capabilities', [])

                if not all([robot_id, robot_type]):
                    return jsonify({"error": "Missing required fields"}), 400

                success = self.orchestrator.register_robot(robot_id, robot_type, capabilities)

                if success:
                    return jsonify({"message": f"Robot {robot_id} registered successfully"})
                else:
                    return jsonify({"error": "Failed to register robot"}), 400

            except Exception as e:
                logger.error(f"Robot registration failed: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/orchestrator/missions', methods=['GET'])
        def get_missions():
            """Get mission status and history"""
            return jsonify({
                "active_mission": self.orchestrator.active_mission.name if self.orchestrator.active_mission else None,
                "queue_length": len(self.orchestrator.task_queue),
                "execution_history": self.orchestrator.execution_history[-10:]  # Last 10 missions
            })

        @self.app.route('/api/orchestrator/missions', methods=['POST'])
        def submit_mission():
            """Submit a new mission"""
            try:
                data = request.get_json()

                # Validate mission data
                if not all(k in data for k in ['name', 'description', 'steps']):
                    return jsonify({"error": "Missing required mission fields"}), 400

                # Create mission steps
                steps = []
                for step_data in data['steps']:
                    step = TaskStep(
                        action=step_data['action'],
                        parameters=step_data.get('parameters', {}),
                        timeout=step_data.get('timeout', 30.0),
                        retry_count=step_data.get('retry_count', 3)
                    )
                    steps.append(step)

                # Create mission
                mission = TaskMission(
                    name=data['name'],
                    description=data['description'],
                    steps=steps,
                    priority=data.get('priority', 1),
                    estimated_duration=data.get('estimated_duration', 300.0)
                )

                # Submit mission
                mission_id = self.orchestrator.submit_mission(mission)

                return jsonify({
                    "message": "Mission submitted successfully",
                    "mission_id": mission_id
                })

            except Exception as e:
                logger.error(f"Mission submission failed: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/orchestrator/emergency_stop', methods=['POST'])
        def emergency_stop():
            """Trigger emergency stop"""
            try:
                self.orchestrator.emergency_stop()
                return jsonify({"message": "Emergency stop triggered"})
            except Exception as e:
                logger.error(f"Emergency stop failed: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/data_collector/status', methods=['GET'])
        def get_collector_status():
            """Get data collector status"""
            return jsonify(self.data_collector.get_status())

        @self.app.route('/api/data_collector/start', methods=['POST'])
        def start_data_collection():
            """Start data collection"""
            try:
                success = self.data_collector.start_collection()
                if success:
                    return jsonify({"message": "Data collection started"})
                else:
                    return jsonify({"error": "Data collection already active"}), 400
            except Exception as e:
                logger.error(f"Failed to start data collection: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/data_collector/stop', methods=['POST'])
        def stop_data_collection():
            """Stop data collection"""
            try:
                self.data_collector.stop_collection()
                return jsonify({"message": "Data collection stopped"})
            except Exception as e:
                logger.error(f"Failed to stop data collection: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/data_collector/sensors', methods=['GET'])
        def get_sensor_status():
            """Get sensor status"""
            return jsonify(self.data_collector.get_sensor_status())

        @self.app.route('/api/inventory/status', methods=['GET'])
        def get_inventory_status():
            """Get inventory status"""
            return jsonify(self.inventory.get_status())

        @self.app.route('/api/inventory/items', methods=['GET'])
        def get_inventory_items():
            """Get inventory items"""
            try:
                location = request.args.get('location')
                if location:
                    items = self.inventory.get_items_by_location(location)
                else:
                    # Get all items (limit for performance)
                    cursor = self.inventory.db_connection.cursor()
                    cursor.execute("SELECT * FROM inventory_items WHERE status != 'deleted' LIMIT 100")
                    items = [dict(row) for row in cursor.fetchall()]

                return jsonify({"items": items, "total": len(items)})

            except Exception as e:
                logger.error(f"Failed to get inventory items: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/inventory/items/<sku>', methods=['GET'])
        def get_inventory_item(sku):
            """Get specific inventory item by SKU"""
            try:
                item = self.inventory.get_item_by_sku(sku)
                if item:
                    return jsonify(item)
                else:
                    return jsonify({"error": "Item not found"}), 404
            except Exception as e:
                logger.error(f"Failed to get item: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/inventory/items/<sku>/adjust', methods=['POST'])
        def adjust_inventory_item(sku):
            """Adjust inventory item"""
            try:
                data = request.get_json()
                adjustment_type = data.get('type')
                quantity = data.get('quantity', 0)
                new_location = data.get('new_location')
                user_id = data.get('user_id', 'api_user')
                notes = data.get('notes', '')

                if not adjustment_type:
                    return jsonify({"error": "Adjustment type required"}), 400

                # Get item by SKU first
                item = self.inventory.get_item_by_sku(sku)
                if not item:
                    return jsonify({"error": "Item not found"}), 404

                success = self.inventory.adjust_item_record(
                    item['item_id'], adjustment_type, quantity, new_location, user_id, notes
                )

                if success:
                    return jsonify({"message": f"Item {sku} adjusted successfully"})
                else:
                    return jsonify({"error": "Failed to adjust item"}), 400

            except Exception as e:
                logger.error(f"Failed to adjust item: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/inventory/icqc/<query_type>', methods=['GET'])
        def icqc_query(query_type):
            """Execute ICQC query"""
            try:
                # Get query parameters
                params = {}
                for key, value in request.args.items():
                    if key in ['threshold', 'days', 'location']:
                        if key in ['threshold', 'days']:
                            params[key] = int(value)
                        else:
                            params[key] = value

                results = self.inventory.icqc_query(query_type, **params)
                return jsonify({"results": results, "count": len(results)})

            except Exception as e:
                logger.error(f"ICQC query failed: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/inventory/audit/start', methods=['POST'])
        def start_audit():
            """Start inventory audit"""
            try:
                data = request.get_json()
                audit_type = data.get('audit_type')
                auditor_id = data.get('auditor_id')
                notes = data.get('notes', '')

                if not all([audit_type, auditor_id]):
                    return jsonify({"error": "Missing required fields"}), 400

                audit_id = self.inventory.start_audit(audit_type, auditor_id, notes)

                if audit_id:
                    return jsonify({
                        "message": "Audit started successfully",
                        "audit_id": audit_id
                    })
                else:
                    return jsonify({"error": "Failed to start audit"}), 500

            except Exception as e:
                logger.error(f"Failed to start audit: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/inventory/audit/<audit_id>/complete', methods=['POST'])
        def complete_audit(audit_id):
            """Complete inventory audit"""
            try:
                data = request.get_json()
                items_checked = data.get('items_checked', 0)
                discrepancies = data.get('discrepancies', 0)
                notes = data.get('notes', '')

                success = self.inventory.complete_audit(
                    audit_id, items_checked, discrepancies, notes
                )

                if success:
                    return jsonify({"message": "Audit completed successfully"})
                else:
                    return jsonify({"error": "Failed to complete audit"}), 500

            except Exception as e:
                logger.error(f"Failed to complete audit: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/system/start', methods=['POST'])
        def start_system():
            """Start the complete TAILS system"""
            try:
                if self.is_running:
                    return jsonify({"error": "System already running"}), 400

                # Start data collection
                self.data_collector.start_collection()

                # Start orchestrator (if not already running)
                if self.orchestrator.current_state.value == "idle":
                    # Start background orchestrator thread
                    threading.Thread(target=self._orchestrator_worker, daemon=True).start()

                self.is_running = True
                self.start_time = time.time()

                return jsonify({"message": "TAILS system started successfully"})

            except Exception as e:
                logger.error(f"Failed to start system: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/system/stop', methods=['POST'])
        def stop_system():
            """Stop the complete TAILS system"""
            try:
                if not self.is_running:
                    return jsonify({"error": "System not running"}), 400

                # Stop data collection
                self.data_collector.stop_collection()

                # Emergency stop orchestrator
                self.orchestrator.emergency_stop()

                self.is_running = False

                return jsonify({"message": "TAILS system stopped successfully"})

            except Exception as e:
                logger.error(f"Failed to stop system: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route('/api/system/health', methods=['GET'])
        def health_check():
            """System health check"""
            try:
                health_status = {
                    "status": "healthy",
                    "timestamp": datetime.now().isoformat(),
                    "orchestrator": self.orchestrator.current_state.value,
                    "data_collector": "active" if self.data_collector.is_collecting else "inactive",
                    "inventory": "connected" if self.inventory.db_connection else "disconnected"
                }

                # Check for critical issues
                if (self.orchestrator.current_state.value == "error" or
                    not self.inventory.db_connection):
                    health_status["status"] = "degraded"

                return jsonify(health_status)

            except Exception as e:
                logger.error(f"Health check failed: {e}")
                return jsonify({"status": "unhealthy", "error": str(e)}), 500

        # Dashboard route
        @self.app.route('/')
        def dashboard():
            """Main TAILS dashboard"""
            html_template = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>TAILS Integration Service</title>
                <style>
                    body { font-family: Arial, sans-serif; margin: 20px; }
                    .container { max-width: 1200px; margin: 0 auto; }
                    .header { background: #2c3e50; color: white; padding: 20px; border-radius: 5px; }
                    .section { margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }
                    .status { padding: 10px; margin: 10px 0; border-radius: 3px; }
                    .status.healthy { background: #d4edda; border: 1px solid #c3e6cb; }
                    .status.degraded { background: #fff3cd; border: 1px solid #ffeaa7; }
                    .status.unhealthy { background: #f8d7da; border: 1px solid #f5c6cb; }
                    .button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 3px; cursor: pointer; margin: 5px; }
                    .button:hover { background: #0056b3; }
                    .button.danger { background: #dc3545; }
                    .button.danger:hover { background: #c82333; }
                    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
                    .metric { text-align: center; padding: 20px; background: #f8f9fa; border-radius: 5px; }
                    .metric-value { font-size: 2em; font-weight: bold; color: #007bff; }
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="header">
                        <h1>🤖 TAILS Integration Service</h1>
                        <p>Testing & Automation Integration Layer System - BOS3 Lab</p>
                    </div>

                    <div class="section">
                        <h2>System Control</h2>
                        <button class="button" onclick="startSystem()">Start System</button>
                        <button class="button danger" onclick="stopSystem()">Stop System</button>
                        <button class="button danger" onclick="emergencyStop()">Emergency Stop</button>
                    </div>

                    <div class="section">
                        <h2>System Status</h2>
                        <div id="health-status">Loading...</div>
                    </div>

                    <div class="grid">
                        <div class="section">
                            <h3>Orchestrator</h3>
                            <div id="orchestrator-status">Loading...</div>
                        </div>

                        <div class="section">
                            <h3>Data Collector</h3>
                            <div id="collector-status">Loading...</div>
                        </div>
                    </div>

                    <div class="section">
                        <h3>Quick Actions</h3>
                        <button class="button" onclick="startDataCollection()">Start Data Collection</button>
                        <button class="button" onclick="stopDataCollection()">Stop Data Collection</button>
                        <button class="button" onclick="getInventoryStatus()">Check Inventory</button>
                    </div>

                    <div class="section">
                        <h3>API Endpoints</h3>
                        <ul>
                            <li><strong>GET</strong> /api/status - Overall system status</li>
                            <li><strong>GET</strong> /api/orchestrator/status - Orchestrator status</li>
                            <li><strong>POST</strong> /api/orchestrator/missions - Submit mission</li>
                            <li><strong>GET</strong> /api/data_collector/status - Data collector status</li>
                            <li><strong>GET</strong> /api/inventory/status - Inventory status</li>
                            <li><strong>GET</strong> /api/system/health - Health check</li>
                        </ul>
                    </div>
                </div>

                <script>
                    // Update status every 5 seconds
                    setInterval(updateStatus, 5000);
                    updateStatus();

                    async function updateStatus() {
                        try {
                            const [health, orchestrator, collector] = await Promise.all([
                                fetch('/api/system/health').then(r => r.json()),
                                fetch('/api/orchestrator/status').then(r => r.json()),
                                fetch('/api/data_collector/status').then(r => r.json())
                            ]);

                            // Update health status
                            const healthDiv = document.getElementById('health-status');
                            healthDiv.className = `status ${health.status}`;
                            healthDiv.innerHTML = `
                                <strong>Status:</strong> ${health.status.toUpperCase()}<br>
                                <strong>Timestamp:</strong> ${health.timestamp}<br>
                                <strong>Orchestrator:</strong> ${health.orchestrator}<br>
                                <strong>Data Collector:</strong> ${health.data_collector}<br>
                                <strong>Inventory:</strong> ${health.inventory}
                            `;

                            // Update orchestrator status
                            document.getElementById('orchestrator-status').innerHTML = `
                                <strong>State:</strong> ${orchestrator.current_state}<br>
                                <strong>Active Mission:</strong> ${orchestrator.active_mission || 'None'}<br>
                                <strong>Queue Length:</strong> ${orchestrator.queue_length}<br>
                                <strong>Robots:</strong> ${orchestrator.registered_robots}
                            `;

                            // Update collector status
                            document.getElementById('collector-status').innerHTML = `
                                <strong>Status:</strong> ${collector.is_collecting ? 'Active' : 'Inactive'}<br>
                                <strong>Sensors Active:</strong> ${collector.sensors_active}<br>
                                <strong>Records Collected:</strong> ${collector.records_collected}<br>
                                <strong>Queue Size:</strong> ${collector.queue_size}
                            `;

                        } catch (error) {
                            console.error('Failed to update status:', error);
                        }
                    }

                    async function startSystem() {
                        try {
                            const response = await fetch('/api/system/start', { method: 'POST' });
                            const result = await response.json();
                            alert(result.message || result.error);
                            updateStatus();
                        } catch (error) {
                            alert('Failed to start system: ' + error);
                        }
                    }

                    async function stopSystem() {
                        try {
                            const response = await fetch('/api/system/stop', { method: 'POST' });
                            const result = await response.json();
                            alert(result.message || result.error);
                            updateStatus();
                        } catch (error) {
                            alert('Failed to stop system: ' + error);
                        }
                    }

                    async function emergencyStop() {
                        try {
                            const response = await fetch('/api/orchestrator/emergency_stop', { method: 'POST' });
                            const result = await response.json();
                            alert(result.message || result.error);
                            updateStatus();
                        } catch (error) {
                            alert('Failed to emergency stop: ' + error);
                        }
                    }

                    async function startDataCollection() {
                        try {
                            const response = await fetch('/api/data_collector/start', { method: 'POST' });
                            const result = await response.json();
                            alert(result.message || result.error);
                            updateStatus();
                        } catch (error) {
                            alert('Failed to start data collection: ' + error);
                        }
                    }

                    async function stopDataCollection() {
                        try {
                            const response = await fetch('/api/data_collector/stop', { method: 'POST' });
                            const result = await response.json();
                            alert(result.message || result.error);
                            updateStatus();
                        } catch (error) {
                            alert('Failed to stop data collection: ' + error);
                        }
                    }

                    async function getInventoryStatus() {
                        try {
                            const response = await fetch('/api/inventory/status');
                            const result = await response.json();
                            alert('Inventory Status: ' + JSON.stringify(result, null, 2));
                        } catch (error) {
                            alert('Failed to get inventory status: ' + error);
                        }
                    }
                </script>
            </body>
            </html>
            """
            return html_template

    def _orchestrator_worker(self):
        """Background worker for orchestrator operations"""
        logger.info("Orchestrator worker started")

        while self.is_running:
            try:
                # Check for new missions
                if self.orchestrator.task_queue and self.orchestrator.current_state.value == "idle":
                    asyncio.run(self.orchestrator._execute_next_mission())

                time.sleep(1.0)  # Check every second

            except Exception as e:
                logger.error(f"Orchestrator worker error: {e}")
                time.sleep(5.0)  # Wait before retrying

        logger.info("Orchestrator worker stopped")

    def get_status(self) -> Dict[str, Any]:
        """Get overall TAILS service status"""
        uptime = time.time() - self.start_time if self.start_time else 0

        return {
            "service": {
                "is_running": self.is_running,
                "uptime": uptime,
                "start_time": self.start_time
            },
            "orchestrator": self.orchestrator.get_status(),
            "data_collector": self.data_collector.get_status(),
            "inventory": self.inventory.get_status(),
            "statistics": self.stats
        }

    def run(self, host: str = "0.0.0.0", port: int = 8097, debug: bool = False):
        """Run the TAILS integration service"""
        logger.info(f"Starting TAILS Integration Service on {host}:{port}")

        try:
            self.app.run(host=host, port=port, debug=debug, threaded=True)
        except Exception as e:
            logger.error(f"Failed to start service: {e}")
            raise

    def shutdown(self):
        """Shutdown the TAILS service gracefully"""
        logger.info("Shutting down TAILS Integration Service")

        try:
            # Stop data collection
            if self.data_collector.is_collecting:
                self.data_collector.stop_collection()

            # Emergency stop orchestrator
            self.orchestrator.emergency_stop()

            # Close inventory database
            self.inventory.close()

            logger.info("TAILS service shutdown completed")

        except Exception as e:
            logger.error(f"Error during shutdown: {e}")

# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Create and run TAILS service
    service = TAILSIntegrationService()

    try:
        service.run(host="0.0.0.0", port=8097, debug=True)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        service.shutdown()
