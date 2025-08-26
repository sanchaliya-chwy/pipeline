#!/usr/bin/env python3
"""
🤖 ROBOT BINARY DATASET BROWSER
===============================
Interactive web interface for exploring robot-understandable binary datasets.

Features:
- Browse HDF5 robot learning datasets
- Visualize joint trajectories
- Inspect episode metadata
- Export data for robot training frameworks
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import h5py
from flask import Flask, render_template_string, jsonify, request, send_file
import plotly.graph_objs as go
import plotly.utils

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RobotBinaryBrowser:
    """Web browser for robot binary datasets"""
    
    def __init__(self, dataset_path: str, port: int = 8095):
        self.dataset_path = Path(dataset_path)
        self.port = port
        self.app = Flask(__name__)
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        self.episodes = self._get_episodes_list()
        
        # Setup routes
        self._setup_routes()
        
        logger.info(f"🤖 Robot Binary Browser initialized")
        logger.info(f"📊 Dataset: {self.dataset_path}")
        logger.info(f"📈 Episodes: {len(self.episodes)}")
        
    def _load_metadata(self) -> Dict:
        """Load dataset metadata"""
        metadata_path = self.dataset_path.parent / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _get_episodes_list(self) -> List[Dict]:
        """Get list of episodes from HDF5 file"""
        episodes = []
        try:
            with h5py.File(self.dataset_path, 'r') as f:
                episodes_group = f['episodes']
                for episode_id in episodes_group.keys():
                    ep_group = episodes_group[episode_id]
                    episodes.append({
                        'id': episode_id,
                        'start_time': ep_group.attrs.get('start_time', 0),
                        'duration': ep_group.attrs.get('duration', 0),
                        'num_frames': ep_group.attrs.get('num_frames', 0)
                    })
        except Exception as e:
            logger.error(f"Failed to load episodes: {e}")
        
        return sorted(episodes, key=lambda x: x['id'])
    
    def _setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def index():
            return render_template_string(MAIN_TEMPLATE, 
                                        metadata=self.metadata,
                                        episodes=self.episodes,
                                        dataset_name=self.dataset_path.name)
        
        @self.app.route('/episode/<episode_id>')
        def episode_detail(episode_id):
            episode_data = self._load_episode_data(episode_id)
            if episode_data is None:
                return jsonify({'error': 'Episode not found'}), 404
            
            return render_template_string(EPISODE_TEMPLATE,
                                        episode_id=episode_id,
                                        episode_data=episode_data)
        
        @self.app.route('/api/episode/<episode_id>/data')
        def api_episode_data(episode_id):
            episode_data = self._load_episode_data(episode_id)
            if episode_data is None:
                return jsonify({'error': 'Episode not found'}), 404
            
            return jsonify(episode_data)
        
        @self.app.route('/api/episode/<episode_id>/plot')
        def api_episode_plot(episode_id):
            plot_data = self._create_episode_plot(episode_id)
            if plot_data is None:
                return jsonify({'error': 'Failed to create plot'}), 500
            
            return jsonify(plot_data)
        
        @self.app.route('/api/export/<format>')
        def api_export(format):
            if format == 'parquet':
                parquet_path = self.dataset_path.parent / "robot_observations.parquet"
                if parquet_path.exists():
                    return send_file(parquet_path, as_attachment=True)
            elif format == 'hdf5':
                return send_file(self.dataset_path, as_attachment=True)
            elif format == 'metadata':
                metadata_path = self.dataset_path.parent / "metadata.json"
                if metadata_path.exists():
                    return send_file(metadata_path, as_attachment=True)
            
            return jsonify({'error': 'Export format not available'}), 404
    
    def _load_episode_data(self, episode_id: str) -> Optional[Dict]:
        """Load data for specific episode"""
        try:
            with h5py.File(self.dataset_path, 'r') as f:
                ep_group = f['episodes'][episode_id]
                
                # Load observations
                obs_group = ep_group['observations']
                timestamps = obs_group['timestamps'][:]
                joint_positions = obs_group['joint_positions'][:]
                joint_velocities = obs_group['joint_velocities'][:]
                
                # Load actions
                actions_group = ep_group['actions']
                action_positions = actions_group['positions'][:]
                
                return {
                    'episode_id': episode_id,
                    'start_time': ep_group.attrs.get('start_time', 0),
                    'duration': ep_group.attrs.get('duration', 0),
                    'num_frames': len(timestamps),
                    'timestamps': timestamps.tolist(),
                    'joint_positions': joint_positions.tolist(),
                    'joint_velocities': joint_velocities.tolist(),
                    'action_positions': action_positions.tolist(),
                    'joint_names': [f'joint_{i}' for i in range(joint_positions.shape[1])],
                    'statistics': {
                        'avg_joint_pos': np.mean(joint_positions, axis=0).tolist(),
                        'std_joint_pos': np.std(joint_positions, axis=0).tolist(),
                        'max_joint_vel': np.max(np.abs(joint_velocities), axis=0).tolist()
                    }
                }
        except Exception as e:
            logger.error(f"Failed to load episode {episode_id}: {e}")
            return None
    
    def _create_episode_plot(self, episode_id: str) -> Optional[Dict]:
        """Create Plotly visualization for episode"""
        episode_data = self._load_episode_data(episode_id)
        if episode_data is None:
            return None
        
        try:
            timestamps = episode_data['timestamps']
            joint_positions = np.array(episode_data['joint_positions'])
            joint_velocities = np.array(episode_data['joint_velocities'])
            
            # Create subplots
            fig_data = []
            
            # Joint positions plot
            for i in range(min(7, joint_positions.shape[1])):  # Limit to 7 joints for readability
                fig_data.append(go.Scatter(
                    x=timestamps,
                    y=joint_positions[:, i],
                    mode='lines',
                    name=f'Joint {i} Position',
                    line=dict(width=2)
                ))
            
            # Joint velocities plot (subset)
            for i in range(min(3, joint_velocities.shape[1])):  # Show first 3 velocities
                fig_data.append(go.Scatter(
                    x=timestamps,
                    y=joint_velocities[:, i],
                    mode='lines',
                    name=f'Joint {i} Velocity',
                    line=dict(dash='dash', width=1),
                    yaxis='y2'
                ))
            
            layout = go.Layout(
                title=f'Robot Trajectory - {episode_id}',
                xaxis=dict(title='Time (seconds)'),
                yaxis=dict(title='Joint Positions (radians)', side='left'),
                yaxis2=dict(title='Joint Velocities (rad/s)', side='right', overlaying='y'),
                hovermode='x unified',
                showlegend=True,
                height=500
            )
            
            fig = go.Figure(data=fig_data, layout=layout)
            return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))
            
        except Exception as e:
            logger.error(f"Failed to create plot for {episode_id}: {e}")
            return None
    
    def run(self):
        """Start the web browser"""
        logger.info(f"🌐 Starting Robot Binary Browser at http://localhost:{self.port}")
        logger.info(f"📊 Browse {len(self.episodes)} episodes from robot dataset")
        self.app.run(host='0.0.0.0', port=self.port, debug=False, threaded=True)

# HTML Templates
MAIN_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🤖 Robot Binary Dataset Browser</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { font-size: 3em; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }
        .header p { font-size: 1.2em; opacity: 0.9; }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }
        .stat-card { background: rgba(255,255,255,0.1); backdrop-filter: blur(10px); border-radius: 15px; padding: 20px; text-align: center; }
        .stat-card h3 { margin: 0 0 10px 0; font-size: 2em; }
        .stat-card p { margin: 0; opacity: 0.8; }
        .episodes { background: rgba(255,255,255,0.1); backdrop-filter: blur(10px); border-radius: 15px; padding: 20px; }
        .episodes h2 { margin-top: 0; }
        .episode-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 15px; margin-top: 20px; }
        .episode-card { background: rgba(255,255,255,0.1); border-radius: 10px; padding: 15px; transition: transform 0.2s; cursor: pointer; }
        .episode-card:hover { transform: translateY(-5px); background: rgba(255,255,255,0.2); }
        .episode-id { font-weight: bold; font-size: 1.1em; margin-bottom: 10px; }
        .episode-stats { display: flex; justify-content: space-between; font-size: 0.9em; opacity: 0.8; }
        .export-section { margin-top: 30px; text-align: center; }
        .export-buttons { display: flex; justify-content: center; gap: 15px; margin-top: 15px; }
        .btn { padding: 10px 20px; background: rgba(255,255,255,0.2); border: none; border-radius: 25px; color: white; text-decoration: none; transition: all 0.2s; }
        .btn:hover { background: rgba(255,255,255,0.3); transform: translateY(-2px); }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 Robot Binary Dataset</h1>
            <p>{{ dataset_name }} - Robot Learning Ready</p>
        </div>
        
        <div class="stats">
            <div class="stat-card">
                <h3>{{ episodes|length }}</h3>
                <p>Episodes</p>
            </div>
            <div class="stat-card">
                <h3>{{ metadata.statistics.total_datapoints if metadata.statistics else 'N/A' }}</h3>
                <p>Data Points</p>
            </div>
            <div class="stat-card">
                <h3>{{ "%.1f"|format(metadata.statistics.total_duration if metadata.statistics else 0) }}s</h3>
                <p>Total Duration</p>
            </div>
            <div class="stat-card">
                <h3>Binary</h3>
                <p>Robot Format</p>
            </div>
        </div>
        
        <div class="episodes">
            <h2>📊 Episodes</h2>
            <p>Click on any episode to view detailed robot trajectory data</p>
            
            <div class="episode-grid">
                {% for episode in episodes %}
                <div class="episode-card" onclick="window.open('/episode/{{ episode.id }}', '_blank')">
                    <div class="episode-id">{{ episode.id }}</div>
                    <div class="episode-stats">
                        <span>{{ episode.num_frames }} frames</span>
                        <span>{{ "%.1f"|format(episode.duration) }}s</span>
                    </div>
                </div>
                {% endfor %}
            </div>
        </div>
        
        <div class="export-section">
            <h2>📦 Export Robot Data</h2>
            <p>Download data in robot-understandable formats</p>
            <div class="export-buttons">
                <a href="/api/export/hdf5" class="btn">📦 HDF5 Binary</a>
                <a href="/api/export/parquet" class="btn">📋 Parquet Data</a>
                <a href="/api/export/metadata" class="btn">📝 Metadata</a>
            </div>
        </div>
    </div>
</body>
</html>
"""

EPISODE_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🤖 Episode {{ episode_id }}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .container { max-width: 1400px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { font-size: 2.5em; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }
        .stat-card { background: rgba(255,255,255,0.1); backdrop-filter: blur(10px); border-radius: 15px; padding: 20px; text-align: center; }
        .stat-card h3 { margin: 0 0 10px 0; font-size: 1.5em; }
        .stat-card p { margin: 0; opacity: 0.8; }
        .plot-container { background: rgba(255,255,255,0.1); backdrop-filter: blur(10px); border-radius: 15px; padding: 20px; margin-bottom: 30px; }
        .data-section { background: rgba(255,255,255,0.1); backdrop-filter: blur(10px); border-radius: 15px; padding: 20px; }
        .joint-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 15px; }
        .joint-stat { background: rgba(255,255,255,0.1); border-radius: 8px; padding: 10px; font-size: 0.9em; }
        .back-btn { display: inline-block; margin-bottom: 20px; padding: 10px 20px; background: rgba(255,255,255,0.2); border-radius: 25px; color: white; text-decoration: none; }
        .back-btn:hover { background: rgba(255,255,255,0.3); }
    </style>
</head>
<body>
    <div class="container">
        <a href="/" class="back-btn">← Back to Dataset</a>
        
        <div class="header">
            <h1>🤖 {{ episode_id }}</h1>
            <p>Robot Trajectory Analysis</p>
        </div>
        
        <div class="stats">
            <div class="stat-card">
                <h3>{{ episode_data.num_frames }}</h3>
                <p>Frames</p>
            </div>
            <div class="stat-card">
                <h3>{{ "%.2f"|format(episode_data.duration) }}s</h3>
                <p>Duration</p>
            </div>
            <div class="stat-card">
                <h3>{{ episode_data.joint_positions|length }}</h3>
                <p>Joints</p>
            </div>
            <div class="stat-card">
                <h3>{{ "%.1f"|format(episode_data.num_frames / episode_data.duration) }}</h3>
                <p>Hz</p>
            </div>
        </div>
        
        <div class="plot-container">
            <h2>📈 Robot Joint Trajectories</h2>
            <div id="trajectory-plot"></div>
        </div>
        
        <div class="data-section">
            <h2>📊 Joint Statistics</h2>
            <div class="joint-stats">
                {% for i in range(episode_data.statistics.avg_joint_pos|length) %}
                <div class="joint-stat">
                    <strong>Joint {{ i }}</strong><br>
                    Avg: {{ "%.3f"|format(episode_data.statistics.avg_joint_pos[i]) }}<br>
                    Std: {{ "%.3f"|format(episode_data.statistics.std_joint_pos[i]) }}<br>
                    Max Vel: {{ "%.3f"|format(episode_data.statistics.max_joint_vel[i]) }}
                </div>
                {% endfor %}
            </div>
        </div>
    </div>
    
    <script>
        // Load and display trajectory plot
        fetch('/api/episode/{{ episode_id }}/plot')
            .then(response => response.json())
            .then(plotData => {
                Plotly.newPlot('trajectory-plot', plotData.data, plotData.layout, {
                    responsive: true,
                    displayModeBar: true,
                    modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d'],
                    displaylogo: false
                });
            })
            .catch(error => {
                console.error('Error loading plot:', error);
                document.getElementById('trajectory-plot').innerHTML = '<p>Error loading plot data</p>';
            });
    </script>
</body>
</html>
"""

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Robot Binary Dataset Browser')
    parser.add_argument('--dataset', type=str, default='robot_dataset_binary/robot_learning_dataset.h5', help='HDF5 dataset file')
    parser.add_argument('--port', type=int, default=8095, help='Web server port')
    
    args = parser.parse_args()
    
    browser = RobotBinaryBrowser(args.dataset, args.port)
    browser.run()

if __name__ == "__main__":
    main()



