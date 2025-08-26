#!/usr/bin/env python3
"""
Integrated Skynet Dashboard for Robot Learning Pipeline

This component provides a unified web interface for managing the entire robot learning pipeline,
including real-time capture, batch processing, and dataset browsing.
"""

import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from flask import Flask, render_template, request, jsonify, redirect, url_for
import threading

# Import pipeline components
try:
    from capture.realtime_capture_manager import RealtimeCaptureManager
    from processing.batch_processing_pipeline import BatchProcessingPipeline
    from core.robot_binary_browser import RobotBinaryBrowser
except ImportError:
    # Mock components for development
    class RealtimeCaptureManager:
        def __init__(self):
            self.status = {"status": "idle"}
        def get_status(self): return self.status
        def start_capture(self, *args): return {"status": "success"}
        def stop_capture(self): return {"status": "success"}
        def list_sessions(self): return ["mock_session"]
    
    class BatchProcessingPipeline:
        def __init__(self):
            self.output_dir = Path("./robot_dataset_binary")
        def list_datasets(self): return ["mock_dataset.h5"]
        def get_dataset_info(self, name): return {"status": "success", "info": {"name": name}}
    
    class RobotBinaryBrowser:
        def __init__(self, dataset_path):
            self.dataset_path = dataset_path
        def get_episode_list(self): return ["episode_001", "episode_002"]
        def get_episode_data(self, episode_id): return {"id": episode_id, "data": "mock"}

class IntegratedSkynetDashboard:
    """Unified dashboard for robot learning pipeline management"""
    
    def __init__(self, skynet_url: str = "http://localhost:8080", port: int = 8098):
        self.skynet_url = skynet_url
        self.port = port
        self.logger = logging.getLogger(__name__)
        
        # Initialize pipeline components
        self.capture_manager = RealtimeCaptureManager()
        self.processing_pipeline = BatchProcessingPipeline()
        self.dataset_browser = None  # Will be initialized when dataset is selected
        
        # Flask app
        self.app = Flask(__name__)
        self.setup_routes()
        
        # Status tracking
        self.pipeline_status = {
            "capture": "idle",
            "processing": "idle",
            "skynet": "disconnected",
            "last_update": time.time()
        }
        
        # Start status monitoring
        self.monitor_thread = threading.Thread(target=self._status_monitor, daemon=True)
        self.monitor_thread.start()
    
    def setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def dashboard():
            """Main dashboard"""
            return render_template('dashboard.html', 
                                pipeline_status=self.pipeline_status,
                                skynet_url=self.skynet_url)
        
        @self.app.route('/capture')
        def capture_page():
            """Capture management page"""
            capture_status = self.capture_manager.get_status()
            sessions = self.capture_manager.list_sessions()
            return render_template('capture.html', 
                                status=capture_status,
                                sessions=sessions)
        
        @self.app.route('/processing')
        def processing_page():
            """Processing pipeline page"""
            datasets = self.processing_pipeline.list_datasets()
            return render_template('processing.html', datasets=datasets)
        
        @self.app.route('/datasets')
        def datasets_page():
            """Dataset browser page"""
            datasets = self.processing_pipeline.list_datasets()
            return render_template('datasets.html', datasets=datasets)
        
        @self.app.route('/api/capture/start', methods=['POST'])
        def start_capture():
            """Start capture session"""
            try:
                data = request.get_json()
                session_name = data.get('session_name', f"capture_{int(time.time())}")
                
                result = self.capture_manager.start_capture(session_name)
                self.pipeline_status["capture"] = "active"
                
                return jsonify(result)
            except Exception as e:
                return jsonify({"status": "error", "message": str(e)}), 500
        
        @self.app.route('/api/capture/stop', methods=['POST'])
        def stop_capture():
            """Stop capture session"""
            try:
                result = self.capture_manager.stop_capture()
                self.pipeline_status["capture"] = "idle"
                
                return jsonify(result)
            except Exception as e:
                return jsonify({"status": "error", "message": str(e)}), 500
        
        @self.app.route('/api/capture/status')
        def get_capture_status():
            """Get capture status"""
            return jsonify(self.capture_manager.get_status())
        
        @self.app.route('/api/processing/process', methods=['POST'])
        def process_bag():
            """Process ROS bag"""
            try:
                data = request.get_json()
                bag_path = data.get('bag_path')
                task_name = data.get('task_name', 'robot_manipulation')
                
                if not bag_path:
                    return jsonify({"status": "error", "message": "Bag path required"}), 400
                
                result = self.processing_pipeline.process_ros_bag(bag_path, task_name)
                self.pipeline_status["processing"] = "active"
                
                return jsonify(result)
            except Exception as e:
                return jsonify({"status": "error", "message": str(e)}), 500
        
        @self.app.route('/api/datasets')
        def list_datasets():
            """List available datasets"""
            datasets = self.processing_pipeline.list_datasets()
            return jsonify({"datasets": datasets})
        
        @self.app.route('/api/datasets/<dataset_name>')
        def get_dataset_info(dataset_name):
            """Get dataset information"""
            info = self.processing_pipeline.get_dataset_info(dataset_name)
            return jsonify(info)
        
        @self.app.route('/api/skynet/status')
        def get_skynet_status():
            """Get Skynet connection status"""
            try:
                # Check Skynet health
                import requests
                response = requests.get(f"{self.skynet_url}/actuator/health", timeout=5)
                if response.status_code == 200:
                    self.pipeline_status["skynet"] = "connected"
                    return jsonify({"status": "connected", "health": response.json()})
                else:
                    self.pipeline_status["skynet"] = "error"
                    return jsonify({"status": "error", "code": response.status_code})
            except Exception as e:
                self.pipeline_status["skynet"] = "disconnected"
                return jsonify({"status": "disconnected", "error": str(e)})
        
        @self.app.route('/api/pipeline/status')
        def get_pipeline_status():
            """Get overall pipeline status"""
            self.pipeline_status["last_update"] = time.time()
            return jsonify(self.pipeline_status)
    
    def _status_monitor(self):
        """Background thread for monitoring pipeline status"""
        while True:
            try:
                # Update capture status
                capture_status = self.capture_manager.get_status()
                if capture_status.get("current_session"):
                    self.pipeline_status["capture"] = "active"
                else:
                    self.pipeline_status["capture"] = "idle"
                
                # Update processing status (simplified)
                if self.pipeline_status["processing"] == "active":
                    # Reset after some time
                    if time.time() - self.pipeline_status["last_update"] > 30:
                        self.pipeline_status["processing"] = "idle"
                
                time.sleep(5)  # Update every 5 seconds
                
            except Exception as e:
                self.logger.error(f"Status monitor error: {e}")
                time.sleep(10)
    
    def run(self, debug: bool = False):
        """Run the dashboard"""
        self.logger.info(f"Starting Integrated Skynet Dashboard on port {self.port}")
        self.app.run(host='0.0.0.0', port=self.port, debug=debug)

def create_templates():
    """Create HTML templates for the dashboard"""
    templates_dir = Path("src/skynet_integration/templates")
    templates_dir.mkdir(parents=True, exist_ok=True)
    
    # Dashboard template
    dashboard_html = """<!DOCTYPE html>
<html>
<head>
    <title>Robot Learning Pipeline Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .status { padding: 10px; margin: 10px 0; border-radius: 5px; }
        .status.connected { background-color: #d4edda; color: #155724; }
        .status.disconnected { background-color: #f8d7da; color: #721c24; }
        .status.active { background-color: #d1ecf1; color: #0c5460; }
        .status.idle { background-color: #fff3cd; color: #856404; }
        .card { border: 1px solid #ddd; padding: 20px; margin: 10px 0; border-radius: 5px; }
        .button { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
        .button:hover { background-color: #0056b3; }
        .nav { background-color: #f8f9fa; padding: 10px; margin-bottom: 20px; }
        .nav a { margin-right: 20px; text-decoration: none; color: #007bff; }
    </style>
</head>
<body>
    <h1>🤖 Robot Learning Pipeline Dashboard</h1>
    
    <div class="nav">
        <a href="/">Dashboard</a>
        <a href="/capture">Capture</a>
        <a href="/processing">Processing</a>
        <a href="/datasets">Datasets</a>
    </div>
    
    <div class="card">
        <h2>Pipeline Status</h2>
        <div id="pipeline-status">
            <div class="status idle">Loading...</div>
        </div>
    </div>
    
    <div class="card">
        <h2>Quick Actions</h2>
        <button class="button" onclick="startCapture()">Start Capture</button>
        <button class="button" onclick="stopCapture()">Stop Capture</button>
        <button class="button" onclick="checkSkynet()">Check Skynet</button>
    </div>
    
    <script>
        function updateStatus() {
            fetch('/api/pipeline/status')
                .then(response => response.json())
                .then(data => {
                    const statusDiv = document.getElementById('pipeline-status');
                    statusDiv.innerHTML = `
                        <div class="status ${data.capture === 'active' ? 'active' : 'idle'}">
                            Capture: ${data.capture}
                        </div>
                        <div class="status ${data.processing === 'active' ? 'active' : 'idle'}">
                            Processing: ${data.processing}
                        </div>
                        <div class="status ${data.skynet === 'connected' ? 'connected' : 'disconnected'}">
                            Skynet: ${data.skynet}
                        </div>
                        <div>Last Update: ${new Date(data.last_update * 1000).toLocaleString()}</div>
                    `;
                });
        }
        
        function startCapture() {
            fetch('/api/capture/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({session_name: 'dashboard_capture'})
            })
            .then(response => response.json())
            .then(data => {
                alert('Capture started: ' + data.message);
                updateStatus();
            });
        }
        
        function stopCapture() {
            fetch('/api/capture/stop', {method: 'POST'})
            .then(response => response.json())
            .then(data => {
                alert('Capture stopped: ' + data.message);
                updateStatus();
            });
        }
        
        function checkSkynet() {
            fetch('/api/skynet/status')
            .then(response => response.json())
            .then(data => {
                alert('Skynet status: ' + data.status);
                updateStatus();
            });
        }
        
        // Update status every 5 seconds
        setInterval(updateStatus, 5000);
        updateStatus();
    </script>
</body>
</html>"""
    
    with open(templates_dir / "dashboard.html", "w") as f:
        f.write(dashboard_html)
    
    # Capture template
    capture_html = """<!DOCTYPE html>
<html>
<head>
    <title>Capture Management</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .card { border: 1px solid #ddd; padding: 20px; margin: 10px 0; border-radius: 5px; }
        .button { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; margin: 5px; }
        .button:hover { background-color: #0056b3; }
        .button.danger { background-color: #dc3545; }
        .button.danger:hover { background-color: #c82333; }
        .nav { background-color: #f8f9fa; padding: 10px; margin-bottom: 20px; }
        .nav a { margin-right: 20px; text-decoration: none; color: #007bff; }
    </style>
</head>
<body>
    <h1>🎥 Capture Management</h1>
    
    <div class="nav">
        <a href="/">Dashboard</a>
        <a href="/capture">Capture</a>
        <a href="/processing">Processing</a>
        <a href="/datasets">Datasets</a>
    </div>
    
    <div class="card">
        <h2>Capture Control</h2>
        <input type="text" id="session-name" placeholder="Session name (optional)" style="padding: 10px; margin: 5px; width: 200px;">
        <button class="button" onclick="startCapture()">Start Capture</button>
        <button class="button danger" onclick="stopCapture()">Stop Capture</button>
    </div>
    
    <div class="card">
        <h2>Current Status</h2>
        <div id="capture-status">Loading...</div>
    </div>
    
    <div class="card">
        <h2>Capture Sessions</h2>
        <div id="sessions-list">Loading...</div>
    </div>
    
    <script>
        function updateCaptureStatus() {
            fetch('/api/capture/status')
                .then(response => response.json())
                .then(data => {
                    const statusDiv = document.getElementById('capture-status');
                    statusDiv.innerHTML = `
                        <p><strong>Status:</strong> ${data.status}</p>
                        <p><strong>Current Session:</strong> ${data.current_session || 'None'}</p>
                        <p><strong>Topics:</strong> ${data.config?.topics?.join(', ') || 'None'}</p>
                    `;
                });
        }
        
        function updateSessions() {
            fetch('/api/capture/sessions')
                .then(response => response.json())
                .then(data => {
                    const sessionsDiv = document.getElementById('sessions-list');
                    if (data.sessions && data.sessions.length > 0) {
                        sessionsDiv.innerHTML = '<ul>' + data.sessions.map(s => '<li>' + s + '</li>').join('') + '</ul>';
                    } else {
                        sessionsDiv.innerHTML = '<p>No capture sessions found</p>';
                    }
                });
        }
        
        function startCapture() {
            const sessionName = document.getElementById('session-name').value;
            fetch('/api/capture/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({session_name: sessionName || undefined})
            })
            .then(response => response.json())
            .then(data => {
                alert('Capture started: ' + data.message);
                updateCaptureStatus();
            });
        }
        
        function stopCapture() {
            fetch('/api/capture/stop', {method: 'POST'})
            .then(response => response.json())
            .then(data => {
                alert('Capture stopped: ' + data.message);
                updateCaptureStatus();
            });
        }
        
        // Update status every 3 seconds
        setInterval(updateCaptureStatus, 3000);
        setInterval(updateSessions, 5000);
        updateCaptureStatus();
        updateSessions();
    </script>
</body>
</html>"""
    
    with open(templates_dir / "capture.html", "w") as f:
        f.write(capture_html)
    
    # Processing template
    processing_html = """<!DOCTYPE html>
<html>
<head>
    <title>Processing Pipeline</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .card { border: 1px solid #ddd; padding: 20px; margin: 10px 0; border-radius: 5px; }
        .button { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; margin: 5px; }
        .button:hover { background-color: #0056b3; }
        .nav { background-color: #f8f9fa; padding: 10px; margin-bottom: 20px; }
        .nav a { margin-right: 20px; text-decoration: none; color: #007bff; }
        input, select { padding: 10px; margin: 5px; width: 300px; }
    </style>
</head>
<body>
    <h1>⚙️ Processing Pipeline</h1>
    
    <div class="nav">
        <a href="/">Dashboard</a>
        <a href="/capture">Capture</a>
        <a href="/processing">Processing</a>
        <a href="/datasets">Datasets</a>
    </div>
    
    <div class="card">
        <h2>Process ROS Bag</h2>
        <input type="text" id="bag-path" placeholder="Path to ROS bag (.db3 file)" />
        <select id="task-name">
            <option value="robot_manipulation">Robot Manipulation</option>
            <option value="grasping">Grasping</option>
            <option value="navigation">Navigation</option>
            <option value="custom">Custom</option>
        </select>
        <button class="button" onclick="processBag()">Process Bag</button>
    </div>
    
    <div class="card">
        <h2>Available Datasets</h2>
        <div id="datasets-list">Loading...</div>
    </div>
    
    <script>
        function updateDatasets() {
            fetch('/api/datasets')
                .then(response => response.json())
                .then(data => {
                    const datasetsDiv = document.getElementById('datasets-list');
                    if (data.datasets && data.datasets.length > 0) {
                        datasetsDiv.innerHTML = '<ul>' + data.datasets.map(d => '<li>' + d + '</li>').join('') + '</ul>';
                    } else {
                        datasetsDiv.innerHTML = '<p>No datasets found</p>';
                    }
                });
        }
        
        function processBag() {
            const bagPath = document.getElementById('bag-path').value;
            const taskName = document.getElementById('task-name').value;
            
            if (!bagPath) {
                alert('Please enter a bag path');
                return;
            }
            
            fetch('/api/processing/process', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({bag_path: bagPath, task_name: taskName})
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    alert('Processing started successfully! Dataset: ' + data.dataset_path);
                } else {
                    alert('Processing failed: ' + data.message);
                }
                updateDatasets();
            });
        }
        
        // Update datasets every 10 seconds
        setInterval(updateDatasets, 10000);
        updateDatasets();
    </script>
</body>
</html>"""
    
    with open(templates_dir / "processing.html", "w") as f:
        f.write(processing_html)
    
    # Datasets template
    datasets_html = """<!DOCTYPE html>
<html>
<head>
    <title>Dataset Browser</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .card { border: 1px solid #ddd; padding: 20px; margin: 10px 0; border-radius: 5px; }
        .button { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; margin: 5px; }
        .button:hover { background-color: #0056b3; }
        .nav { background-color: #f8f9fa; padding: 10px; margin-bottom: 20px; }
        .nav a { margin-right: 20px; text-decoration: none; color: #007bff; }
        .dataset-item { border: 1px solid #eee; padding: 15px; margin: 10px 0; border-radius: 5px; }
    </style>
</head>
<body>
    <h1>📊 Dataset Browser</h1>
    
    <div class="nav">
        <a href="/">Dashboard</a>
        <a href="/capture">Capture</a>
        <a href="/processing">Processing</a>
        <a href="/datasets">Datasets</a>
    </div>
    
    <div class="card">
        <h2>Available Datasets</h2>
        <div id="datasets-list">Loading...</div>
    </div>
    
    <div class="card">
        <h2>Dataset Details</h2>
        <div id="dataset-details">Select a dataset to view details</div>
    </div>
    
    <script>
        function updateDatasets() {
            fetch('/api/datasets')
                .then(response => response.json())
                .then(data => {
                    const datasetsDiv = document.getElementById('datasets-list');
                    if (data.datasets && data.datasets.length > 0) {
                        datasetsDiv.innerHTML = data.datasets.map(dataset => `
                            <div class="dataset-item">
                                <h3>${dataset}</h3>
                                <button class="button" onclick="viewDataset('${dataset}')">View Details</button>
                            </div>
                        `).join('');
                    } else {
                        datasetsDiv.innerHTML = '<p>No datasets found</p>';
                    }
                });
        }
        
        function viewDataset(datasetName) {
            fetch('/api/datasets/' + datasetName)
                .then(response => response.json())
                .then(data => {
                    const detailsDiv = document.getElementById('dataset-details');
                    if (data.status === 'success') {
                        const info = data.info;
                        detailsDiv.innerHTML = `
                            <h3>${info.name}</h3>
                            <p><strong>Attributes:</strong></p>
                            <ul>
                                ${Object.entries(info.attributes || {}).map(([k, v]) => `<li>${k}: ${v}</li>`).join('')}
                            </ul>
                            <p><strong>Structure:</strong></p>
                            <ul>
                                ${Object.entries(info.structure || {}).map(([k, v]) => `<li>${k}: ${v}</li>`).join('')}
                            </ul>
                        `;
                    } else {
                        detailsDiv.innerHTML = '<p>Error loading dataset: ' + data.message + '</p>';
                    }
                });
        }
        
        // Update datasets every 10 seconds
        setInterval(updateDatasets, 10000);
        updateDatasets();
    </script>
</body>
</html>"""
    
    with open(templates_dir / "datasets.html", "w") as f:
        f.write(datasets_html)

def main():
    """Main function for standalone testing"""
    logging.basicConfig(level=logging.INFO)
    
    # Create templates
    create_templates()
    
    # Create and run dashboard
    dashboard = IntegratedSkynetDashboard(port=8098)
    
    print("🚀 Integrated Skynet Dashboard")
    print("==============================")
    print(f"Dashboard URL: http://localhost:8098")
    print(f"Skynet URL: {dashboard.skynet_url}")
    print("Available pages:")
    print("- / : Main dashboard")
    print("- /capture : Capture management")
    print("- /processing : Processing pipeline")
    print("- /datasets : Dataset browser")
    
    dashboard.run(debug=True)

if __name__ == "__main__":
    main()
