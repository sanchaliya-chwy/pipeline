#!/usr/bin/env python3
"""
Test script for Skynet Sidecar

This script can be used to test the sidecar functionality without requiring
a full ROS2 installation. It mocks the ROS2 components for testing purposes.
"""

import asyncio
import json
import time
from unittest.mock import Mock, patch
import tempfile
import os

# Mock rclpy for testing without ROS2
class MockNode:
    def __init__(self, name):
        self.name = name
    
    def destroy_node(self):
        pass

class MockRclpy:
    @staticmethod
    def init():
        pass
    
    @staticmethod
    def shutdown():
        pass
    
    @staticmethod
    def spin_once(node, timeout_sec=None):
        time.sleep(0.01)  # Simulate processing

# Patch rclpy before importing sidecar_app
with patch.dict('sys.modules', {'rclpy': MockRclpy(), 'rclpy.node': Mock()}):
    MockRclpy.Node = MockNode
    from sidecar_app import SidecarApp, ComponentType, SkynetConfig, ComponentConfig

class MockSkynetServer:
    """Mock Skynet server for testing"""
    
    def __init__(self):
        self.registered_components = {}
        self.commands = {}
        self.heartbeats = {}
    
    async def register_component(self, component_data):
        """Mock component registration"""
        component_id = component_data['id']
        self.registered_components[component_id] = component_data
        print(f" Mock Skynet: Registered component {component_id}")
        return True
    
    async def send_heartbeat(self, component_id):
        """Mock heartbeat"""
        self.heartbeats[component_id] = time.time()
        print(f" Mock Skynet: Received heartbeat from {component_id}")
        return True
    
    async def get_pending_commands(self, component_id):
        """Mock command polling"""
        # Return a test command occasionally
        if component_id in self.commands:
            commands = self.commands[component_id]
            self.commands[component_id] = []  # Clear after returning
            return commands
        
        # Send a test command every 30 seconds
        if int(time.time()) % 30 == 0:
            test_command = {
                'id': f'test-cmd-{int(time.time())}',
                'action': 'get_status',
                'commandType': {'type': 'STATUS'},
                'parameters': {}
            }
            print(f" Mock Skynet: Sending test command to {component_id}")
            return [test_command]
        
        return []
    
    async def update_command_status(self, command_id, status, result=None, error=None):
        """Mock command status update"""
        print(f" Mock Skynet: Command {command_id} status updated to {status}")
        if result:
            print(f"   Result: {result}")
        if error:
            print(f"   Error: {error}")
        return True

class TestSidecar:
    """Test harness for sidecar functionality"""
    
    def __init__(self):
        self.mock_server = MockSkynetServer()
        self.config_file = None
    
    def create_test_config(self):
        """Create a temporary configuration file for testing"""
        config_data = {
            'component': {
                'id': 'test-component-001',
                'name': 'Test Component',
                'type': 'control',
                'description': 'A test component for sidecar verification',
                'ros_domain_id': 0,
                'published_topics': ['/test/output'],
                'subscribed_topics': ['/test/input'],
                'capabilities': ['get_status', 'test_action'],
                'version': '1.0.0',
                'metadata': {'test_mode': True}
            },
            'skynet': {
                'base_url': 'http://localhost:8080',
                'heartbeat_interval': 5,  # Faster for testing
                'command_poll_interval': 2,  # Faster for testing
                'timeout': 5,
                'max_retries': 2
            }
        }
        
        # Create temporary config file
        import yaml
        fd, self.config_file = tempfile.mkstemp(suffix='.yaml')
        with os.fdopen(fd, 'w') as f:
            yaml.dump(config_data, f)
        
        print(f" Created test config: {self.config_file}")
        return self.config_file
    
    def cleanup(self):
        """Clean up temporary files"""
        if self.config_file and os.path.exists(self.config_file):
            os.unlink(self.config_file)
            print(f"  Cleaned up test config: {self.config_file}")
    
    async def mock_http_requests(self, sidecar):
        """Patch HTTP requests to use mock server"""
        original_post = sidecar.session.post
        original_delete = sidecar.session.delete
        
        async def mock_post(self, url, **kwargs):
            """Mock HTTP POST requests"""
            if '/api/v1/components' in url and 'heartbeat' not in url:
                # Component registration
                component_data = kwargs.get('json', {})
                await self.mock_server.register_component(component_data)
                mock_response = Mock()
                mock_response.status_code = 201
                mock_response.json.return_value = {'status': 'success'}
                return mock_response
            
            elif '/heartbeat' in url:
                # Heartbeat
                component_id = kwargs.get('json', {}).get('componentId')
                await self.mock_server.send_heartbeat(component_id)
                mock_response = Mock()
                mock_response.status_code = 200
                return mock_response
            
            elif '/heartbeat-poll' in url:
                # Command polling
                component_id = url.split('/')[-2]  # Extract from URL
                commands = await self.mock_server.get_pending_commands(component_id)
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {
                    'status': 'success',
                    'pendingCommands': commands,
                    'commandCount': len(commands)
                }
                return mock_response
            
            elif '/commands/' in url and '/status' in url:
                # Command status update
                command_id = url.split('/commands/')[1].split('/status')[0]
                status_data = kwargs.get('json', {})
                await self.mock_server.update_command_status(
                    command_id,
                    status_data.get('status'),
                    status_data.get('result'),
                    status_data.get('errorMessage')
                )
                mock_response = Mock()
                mock_response.status_code = 200
                return mock_response
            
            return original_post(url, **kwargs)
        
        def mock_delete(url, **kwargs):
            """Mock HTTP DELETE requests"""
            print(f"🗑️  Mock Skynet: Unregistering component")
            mock_response = Mock()
            mock_response.status_code = 200
            return mock_response
        
        # Patch the session methods
        sidecar.session.post = lambda url, **kwargs: mock_post(self, url, **kwargs)
        sidecar.session.delete = mock_delete
    
    async def run_test(self, duration=60):
        """Run the sidecar test for specified duration"""
        print(" Starting Sidecar Test")
        print(f"  Test duration: {duration} seconds")
        print("-" * 50)
        
        try:
            config_file = self.create_test_config()
            
            # Create sidecar with test config
            sidecar = SidecarApp(config_path=config_file)
            
            # Mock HTTP requests
            await self.mock_http_requests(sidecar)
            
            # Mock ROS2 node creation
            with patch('sidecar_app.Node', MockNode):
                with patch('sidecar_app.rclpy', MockRclpy):
                    # Run sidecar for specified duration
                    start_time = time.time()
                    
                    # Start sidecar in background
                    sidecar_task = asyncio.create_task(sidecar.start())
                    
                    # Let it run for the specified duration
                    await asyncio.sleep(duration)
                    
                    # Stop the sidecar
                    sidecar.running = False
                    
                    # Wait for cleanup
                    await asyncio.sleep(2)
                    
                    # Cancel the task if still running
                    if not sidecar_task.done():
                        sidecar_task.cancel()
                        try:
                            await sidecar_task
                        except asyncio.CancelledError:
                            pass
            
            print("-" * 50)
            print(" Test completed successfully!")
            self.print_test_summary()
            
        except Exception as e:
            print(f" Test failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()
    
    def print_test_summary(self):
        """Print test results summary"""
        print("📊 Test Summary:")
        print(f"   Components registered: {len(self.mock_server.registered_components)}")
        print(f"   Heartbeats received: {len(self.mock_server.heartbeats)}")
        
        if self.mock_server.registered_components:
            component = list(self.mock_server.registered_components.values())[0]
            print(f"   Component details:")
            print(f"     - ID: {component['id']}")
            print(f"     - Name: {component['name']}")
            print(f"     - Type: {component['type']}")
            print(f"     - Capabilities: {component['capabilities']}")

async def main():
    """Main test function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Skynet Sidecar')
    parser.add_argument(
        '--duration',
        type=int,
        default=30,
        help='Test duration in seconds (default: 30)'
    )
    
    args = parser.parse_args()
    
    test_harness = TestSidecar()
    await test_harness.run_test(duration=args.duration)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n  Test interrupted by user")
    except Exception as e:
        print(f" Test error: {e}")
        import traceback
        traceback.print_exc() 