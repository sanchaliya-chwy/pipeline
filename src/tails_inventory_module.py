#!/usr/bin/env python3
"""
TAILS Inventory Module
Manages inventory tracking, item records, and ICQC for BOS3 testing facility.
Provides inventory management functions controlled by the Orchestration Module.
"""

import json
import logging
import time
import sqlite3
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timedelta
import uuid
import hashlib

logger = logging.getLogger(__name__)

@dataclass
class InventoryItem:
    """Individual inventory item record"""
    item_id: str
    sku: str
    name: str
    category: str
    location: str
    quantity: int
    status: str  # available, in_use, damaged, missing
    last_updated: datetime
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class InventoryTransaction:
    """Inventory transaction record"""
    transaction_id: str
    item_id: str
    transaction_type: str  # move, add, deduct, delete
    quantity: int
    from_location: str
    to_location: str
    timestamp: datetime
    user_id: str
    notes: str = ""
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class InventoryAudit:
    """Inventory audit record for ICQC"""
    audit_id: str
    audit_type: str  # cycle_count, full_inventory, spot_check
    start_time: datetime
    end_time: datetime
    items_checked: int
    discrepancies: int
    accuracy_percentage: float
    auditor_id: str
    notes: str = ""

class TAILSInventoryModule:
    """TAILS Inventory Module for item tracking and management"""
    
    def __init__(self, db_path: str = "./tails_inventory.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(exist_ok=True)
        
        # Database connection
        self.db_connection = None
        self._init_database()
        
        # Cache for frequently accessed data
        self.item_cache = {}
        self.location_cache = {}
        self.cache_ttl = 300  # 5 minutes
        
        # Statistics
        self.stats = {
            "total_items": 0,
            "total_locations": 0,
            "transactions_today": 0,
            "last_audit": None
        }
        
        # Load initial statistics
        self._load_statistics()
        
        logger.info("TAILS Inventory Module initialized")
    
    def _init_database(self):
        """Initialize SQLite database with required tables"""
        try:
            self.db_connection = sqlite3.connect(self.db_path)
            self.db_connection.row_factory = sqlite3.Row
            
            # Create tables
            self._create_tables()
            
            logger.info(f"Database initialized: {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def _create_tables(self):
        """Create database tables if they don't exist"""
        cursor = self.db_connection.cursor()
        
        # Items table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory_items (
                item_id TEXT PRIMARY KEY,
                sku TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                location TEXT NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'available',
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Transactions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory_transactions (
                transaction_id TEXT PRIMARY KEY,
                item_id TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                from_location TEXT,
                to_location TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                user_id TEXT NOT NULL,
                notes TEXT,
                metadata TEXT,
                FOREIGN KEY (item_id) REFERENCES inventory_items (item_id)
            )
        """)
        
        # Audits table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory_audits (
                audit_id TEXT PRIMARY KEY,
                audit_type TEXT NOT NULL,
                start_time TIMESTAMP NOT NULL,
                end_time TIMESTAMP,
                items_checked INTEGER DEFAULT 0,
                discrepancies INTEGER DEFAULT 0,
                accuracy_percentage REAL DEFAULT 100.0,
                auditor_id TEXT NOT NULL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Locations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory_locations (
                location_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                type TEXT NOT NULL,  -- bin, shelf, station, etc.
                capacity INTEGER,
                parent_location TEXT,
                status TEXT DEFAULT 'active',
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create indexes for performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_items_sku ON inventory_items (sku)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_items_location ON inventory_items (location)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_items_status ON inventory_items (status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_transactions_item ON inventory_transactions (item_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_transactions_timestamp ON inventory_transactions (timestamp)")
        
        self.db_connection.commit()
        logger.info("Database tables created successfully")
    
    def load_inventory(self, file_path: str) -> bool:
        """Load inventory from JSON file"""
        try:
            if not Path(file_path).exists():
                logger.error(f"Inventory file not found: {file_path}")
                return False
            
            with open(file_path, 'r') as f:
                inventory_data = json.load(f)
            
            cursor = self.db_connection.cursor()
            
            for item_data in inventory_data.get("items", []):
                # Generate unique item ID if not provided
                if "item_id" not in item_data:
                    item_data["item_id"] = str(uuid.uuid4())
                
                # Insert or update item
                cursor.execute("""
                    INSERT OR REPLACE INTO inventory_items 
                    (item_id, sku, name, category, location, quantity, status, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    item_data["item_id"],
                    item_data["sku"],
                    item_data["name"],
                    item_data.get("category", "unknown"),
                    item_data.get("location", "unknown"),
                    item_data.get("quantity", 1),
                    item_data.get("status", "available"),
                    json.dumps(item_data.get("metadata", {}))
                ))
            
            self.db_connection.commit()
            self._load_statistics()
            
            logger.info(f"Loaded {len(inventory_data.get('items', []))} items from {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load inventory: {e}")
            return False
    
    def save_current_inventory(self, file_path: str) -> bool:
        """Save current inventory to JSON file"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute("SELECT * FROM inventory_items")
            
            items = []
            for row in cursor.fetchall():
                item = dict(row)
                if item.get("metadata"):
                    item["metadata"] = json.loads(item["metadata"])
                items.append(item)
            
            inventory_data = {
                "exported_at": datetime.now().isoformat(),
                "total_items": len(items),
                "items": items
            }
            
            with open(file_path, 'w') as f:
                json.dump(inventory_data, f, indent=2, default=str)
            
            logger.info(f"Saved {len(items)} items to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save inventory: {e}")
            return False
    
    def adjust_item_record(self, item_id: str, adjustment_type: str, 
                          quantity: int = 0, new_location: str = None,
                          user_id: str = "system", notes: str = "") -> bool:
        """Adjust item record (move/add/deduct/delete)"""
        try:
            cursor = self.db_connection.cursor()
            
            # Get current item
            cursor.execute("SELECT * FROM inventory_items WHERE item_id = ?", (item_id,))
            current_item = cursor.fetchone()
            
            if not current_item:
                logger.error(f"Item not found: {item_id}")
                return False
            
            current_item = dict(current_item)
            transaction_id = str(uuid.uuid4())
            
            if adjustment_type == "move":
                if not new_location:
                    logger.error("New location required for move operation")
                    return False
                
                # Update item location
                cursor.execute("""
                    UPDATE inventory_items 
                    SET location = ?, last_updated = CURRENT_TIMESTAMP
                    WHERE item_id = ?
                """, (new_location, item_id))
                
                # Record transaction
                cursor.execute("""
                    INSERT INTO inventory_transactions 
                    (transaction_id, item_id, transaction_type, quantity, from_location, to_location, user_id, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    transaction_id, item_id, "move", current_item["quantity"],
                    current_item["location"], new_location, user_id, notes
                ))
                
            elif adjustment_type == "add":
                new_quantity = current_item["quantity"] + quantity
                cursor.execute("""
                    UPDATE inventory_items 
                    SET quantity = ?, last_updated = CURRENT_TIMESTAMP
                    WHERE item_id = ?
                """, (new_quantity, item_id))
                
                # Record transaction
                cursor.execute("""
                    INSERT INTO inventory_transactions 
                    (transaction_id, item_id, transaction_type, quantity, to_location, user_id, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    transaction_id, item_id, "add", quantity,
                    current_item["location"], user_id, notes
                ))
                
            elif adjustment_type == "deduct":
                new_quantity = max(0, current_item["quantity"] - quantity)
                cursor.execute("""
                    UPDATE inventory_items 
                    SET quantity = ?, last_updated = CURRENT_TIMESTAMP
                    WHERE item_id = ?
                """, (new_quantity, item_id))
                
                # Record transaction
                cursor.execute("""
                    INSERT INTO inventory_transactions 
                    (transaction_id, item_id, transaction_type, quantity, from_location, user_id, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    transaction_id, item_id, "deduct", quantity,
                    current_item["location"], user_id, notes
                ))
                
            elif adjustment_type == "delete":
                # Soft delete - mark as deleted
                cursor.execute("""
                    UPDATE inventory_items 
                    SET status = 'deleted', last_updated = CURRENT_TIMESTAMP
                    WHERE item_id = ?
                """, (item_id,))
                
                # Record transaction
                cursor.execute("""
                    INSERT INTO inventory_transactions 
                    (transaction_id, item_id, transaction_type, quantity, from_location, user_id, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    transaction_id, item_id, "delete", current_item["quantity"],
                    current_item["location"], user_id, notes
                ))
            
            else:
                logger.error(f"Unknown adjustment type: {adjustment_type}")
                return False
            
            self.db_connection.commit()
            self._clear_cache()
            self._load_statistics()
            
            logger.info(f"Item {item_id} adjusted: {adjustment_type}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to adjust item record: {e}")
            return False
    
    def icqc_query(self, query_type: str, **kwargs) -> List[Dict]:
        """Inventory Control Quality Assurance queries"""
        try:
            cursor = self.db_connection.cursor()
            
            if query_type == "low_stock":
                threshold = kwargs.get("threshold", 5)
                cursor.execute("""
                    SELECT * FROM inventory_items 
                    WHERE quantity <= ? AND status = 'available'
                    ORDER BY quantity ASC
                """, (threshold,))
                
            elif query_type == "missing_items":
                cursor.execute("""
                    SELECT * FROM inventory_items 
                    WHERE status = 'missing'
                    ORDER BY last_updated DESC
                """)
                
            elif query_type == "location_utilization":
                location = kwargs.get("location", "%")
                cursor.execute("""
                    SELECT location, COUNT(*) as item_count, SUM(quantity) as total_quantity
                    FROM inventory_items 
                    WHERE location LIKE ? AND status != 'deleted'
                    GROUP BY location
                    ORDER BY total_quantity DESC
                """, (location,))
                
            elif query_type == "transaction_history":
                days = kwargs.get("days", 7)
                start_date = datetime.now() - timedelta(days=days)
                cursor.execute("""
                    SELECT * FROM inventory_transactions 
                    WHERE timestamp >= ?
                    ORDER BY timestamp DESC
                """, (start_date,))
                
            elif query_type == "discrepancy_report":
                cursor.execute("""
                    SELECT i.item_id, i.sku, i.name, i.location, i.quantity, i.status,
                           i.last_updated, a.accuracy_percentage
                    FROM inventory_items i
                    LEFT JOIN inventory_audits a ON i.item_id = a.audit_id
                    WHERE i.status IN ('missing', 'damaged') OR a.accuracy_percentage < 95.0
                    ORDER BY i.last_updated DESC
                """)
                
            else:
                logger.error(f"Unknown query type: {query_type}")
                return []
            
            results = []
            for row in cursor.fetchall():
                result = dict(row)
                if result.get("metadata"):
                    try:
                        result["metadata"] = json.loads(result["metadata"])
                    except:
                        pass
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"ICQC query failed: {e}")
            return []
    
    def reset_inventory(self, confirmation: str = None) -> bool:
        """Reset inventory (clear all items)"""
        if confirmation != "CONFIRM_RESET":
            logger.error("Reset confirmation required")
            return False
        
        try:
            cursor = self.db_connection.cursor()
            
            # Clear all tables
            cursor.execute("DELETE FROM inventory_transactions")
            cursor.execute("DELETE FROM inventory_audits")
            cursor.execute("DELETE FROM inventory_items")
            cursor.execute("DELETE FROM inventory_locations")
            
            # Reset auto-increment counters
            cursor.execute("DELETE FROM sqlite_sequence")
            
            self.db_connection.commit()
            self._clear_cache()
            self._load_statistics()
            
            logger.warning("Inventory reset completed")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset inventory: {e}")
            return False
    
    def start_audit(self, audit_type: str, auditor_id: str, notes: str = "") -> str:
        """Start a new inventory audit"""
        try:
            audit_id = str(uuid.uuid4())
            cursor = self.db_connection.cursor()
            
            cursor.execute("""
                INSERT INTO inventory_audits 
                (audit_id, audit_type, start_time, auditor_id, notes)
                VALUES (?, ?, ?, ?, ?)
            """, (audit_id, audit_type, datetime.now(), auditor_id, notes))
            
            self.db_connection.commit()
            logger.info(f"Audit started: {audit_id} ({audit_type})")
            return audit_id
            
        except Exception as e:
            logger.error(f"Failed to start audit: {e}")
            return None
    
    def complete_audit(self, audit_id: str, items_checked: int, 
                      discrepancies: int, notes: str = "") -> bool:
        """Complete an inventory audit"""
        try:
            cursor = self.db_connection.cursor()
            
            accuracy = ((items_checked - discrepancies) / items_checked * 100) if items_checked > 0 else 100.0
            
            cursor.execute("""
                UPDATE inventory_audits 
                SET end_time = ?, items_checked = ?, discrepancies = ?, 
                    accuracy_percentage = ?, notes = ?
                WHERE audit_id = ?
            """, (datetime.now(), items_checked, discrepancies, accuracy, notes, audit_id))
            
            self.db_connection.commit()
            self._load_statistics()
            
            logger.info(f"Audit completed: {audit_id}, Accuracy: {accuracy:.1f}%")
            return True
            
        except Exception as e:
            logger.error(f"Failed to complete audit: {e}")
            return False
    
    def get_item_by_sku(self, sku: str) -> Optional[Dict]:
        """Get item by SKU"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute("SELECT * FROM inventory_items WHERE sku = ?", (sku,))
            row = cursor.fetchone()
            
            if row:
                item = dict(row)
                if item.get("metadata"):
                    try:
                        item["metadata"] = json.loads(item["metadata"])
                    except:
                        pass
                return item
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get item by SKU: {e}")
            return None
    
    def get_items_by_location(self, location: str) -> List[Dict]:
        """Get all items at a specific location"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute("""
                SELECT * FROM inventory_items 
                WHERE location = ? AND status != 'deleted'
                ORDER BY name
            """, (location,))
            
            items = []
            for row in cursor.fetchall():
                item = dict(row)
                if item.get("metadata"):
                    try:
                        item["metadata"] = json.loads(item["metadata"])
                    except:
                        pass
                items.append(item)
            
            return items
            
        except Exception as e:
            logger.error(f"Failed to get items by location: {e}")
            return []
    
    def search_items(self, search_term: str, search_fields: List[str] = None) -> List[Dict]:
        """Search items by various fields"""
        if search_fields is None:
            search_fields = ["name", "sku", "category"]
        
        try:
            cursor = self.db_connection.cursor()
            
            # Build search query
            search_conditions = []
            search_params = []
            
            for field in search_fields:
                search_conditions.append(f"{field} LIKE ?")
                search_params.append(f"%{search_term}%")
            
            query = f"""
                SELECT * FROM inventory_items 
                WHERE ({' OR '.join(search_conditions)}) AND status != 'deleted'
                ORDER BY name
            """
            
            cursor.execute(query, search_params)
            
            items = []
            for row in cursor.fetchall():
                item = dict(row)
                if item.get("metadata"):
                    try:
                        item["metadata"] = json.loads(item["metadata"])
                    except:
                        pass
                items.append(item)
            
            return items
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def _load_statistics(self):
        """Load current inventory statistics"""
        try:
            cursor = self.db_connection.cursor()
            
            # Total items
            cursor.execute("SELECT COUNT(*) FROM inventory_items WHERE status != 'deleted'")
            self.stats["total_items"] = cursor.fetchone()[0]
            
            # Total locations
            cursor.execute("SELECT COUNT(DISTINCT location) FROM inventory_items WHERE status != 'deleted'")
            self.stats["total_locations"] = cursor.fetchone()[0]
            
            # Transactions today
            today = datetime.now().date()
            cursor.execute("""
                SELECT COUNT(*) FROM inventory_transactions 
                WHERE DATE(timestamp) = ?
            """, (today,))
            self.stats["transactions_today"] = cursor.fetchone()[0]
            
            # Last audit
            cursor.execute("""
                SELECT MAX(end_time) FROM inventory_audits 
                WHERE end_time IS NOT NULL
            """)
            last_audit = cursor.fetchone()[0]
            self.stats["last_audit"] = last_audit
            
        except Exception as e:
            logger.error(f"Failed to load statistics: {e}")
    
    def _clear_cache(self):
        """Clear item and location caches"""
        self.item_cache.clear()
        self.location_cache.clear()
    
    def get_status(self) -> Dict[str, Any]:
        """Get current inventory module status"""
        return {
            "database_path": str(self.db_path),
            "statistics": self.stats,
            "cache_size": len(self.item_cache) + len(self.location_cache)
        }
    
    def close(self):
        """Close database connection"""
        if self.db_connection:
            self.db_connection.close()
            logger.info("Database connection closed")

# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Create inventory module
    inventory = TAILSInventoryModule()
    
    # Load sample inventory
    sample_inventory = {
        "items": [
            {
                "sku": "SKU001",
                "name": "Red Cube",
                "category": "Test_Objects",
                "location": "Bin_A1",
                "quantity": 10,
                "status": "available"
            },
            {
                "sku": "SKU002", 
                "name": "Blue Sphere",
                "category": "Test_Objects",
                "location": "Bin_A2",
                "quantity": 5,
                "status": "available"
            }
        ]
    }
    
    # Save sample inventory to file
    with open("sample_inventory.json", "w") as f:
        json.dump(sample_inventory, f, indent=2)
    
    # Load inventory
    inventory.load_inventory("sample_inventory.json")
    
    # Test ICQC queries
    print("Low stock items:")
    low_stock = inventory.icqc_query("low_stock", threshold=8)
    for item in low_stock:
        print(f"  {item['name']}: {item['quantity']}")
    
    print("\nLocation utilization:")
    utilization = inventory.icqc_query("location_utilization")
    for loc in utilization:
        print(f"  {loc['location']}: {loc['item_count']} items, {loc['total_quantity']} total")
    
    # Test item adjustment
    inventory.adjust_item_record("SKU001", "deduct", quantity=2, user_id="test_user", notes="Test deduction")
    
    # Get updated item
    item = inventory.get_item_by_sku("SKU001")
    print(f"\nUpdated item: {item['name']} - Quantity: {item['quantity']}")
    
    # Clean up
    inventory.close()
    Path("sample_inventory.json").unlink(missing_ok=True)
