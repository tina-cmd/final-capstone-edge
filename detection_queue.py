#!/usr/bin/env python3
"""
Detection Queue Manager for Edge Device (Raspberry Pi Compatible)
Handles local storage and retry logic for failed API requests.

This module uses SQLite to store detections when the backend
is unreachable, and automatically retries with exponential backoff.
"""

import sqlite3
import time
import os
from datetime import datetime
from typing import List, Dict, Any, Optional

class DetectionQueue:
    """
    Local SQLite-based queue for detection data with retry logic.
    """

    def __init__(self, db_name: str = "detection_queue.db"):
        """
        Initialize the detection queue.

        Args:
            db_name: Filename for the SQLite database.
        """
        # RPI FIX: Ensure DB is created in the script's directory, not where the command was run
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.db_path = os.path.join(base_dir, db_name)

        self.conn = None
        self.max_retries = 5
        self.retry_delays = [5, 15, 30, 60, 120]  # seconds

        self._init_database()

    def _init_database(self):
        """Create database and table if they don't exist"""
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS detection_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                detection_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                battery_level INTEGER,
                device_latitude REAL,
                device_longitude REAL,
                detected_at TEXT NOT NULL,
                queued_at TEXT NOT NULL,
                retry_count INTEGER DEFAULT 0,
                last_retry_at TEXT,
                next_retry_at TEXT,
                status TEXT DEFAULT 'pending' CHECK(status IN ('pending', 'sending', 'sent', 'failed')),
                error_message TEXT
            )
        """)

        # Index for efficient queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_status_next_retry
            ON detection_queue(status, next_retry_at)
        """)

        self.conn.commit()
        # print(f"[QUEUE] Database ready at: {self.db_path}")

    def enqueue(self, detection_data: Dict[str, Any]) -> int:
        """Add a detection to the queue"""
        cursor = self.conn.cursor()

        now = datetime.utcnow().isoformat()
        next_retry = self._calculate_next_retry(0)

        cursor.execute("""
            INSERT INTO detection_queue (
                device_id, detection_type, confidence,
                latitude, longitude,
                battery_level, device_latitude, device_longitude,
                detected_at, queued_at, next_retry_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            detection_data.get('device_id'),
            detection_data.get('detection_type', 'chainsaw'),
            detection_data.get('ml_confidence', 0.0), # Map from api payload key
            detection_data.get('detection_latitude'),
            detection_data.get('detection_longitude'),
            detection_data.get('device_battery_level'),
            detection_data.get('device_latitude'),
            detection_data.get('device_longitude'),
            detection_data.get('detected_at', now),
            now,
            next_retry
        ))

        self.conn.commit()
        return cursor.lastrowid

    def get_pending_detections(self, limit=5) -> List[Dict[str, Any]]:
        """Get detections ready for retry (limited batch size to prevent blocking)"""
        cursor = self.conn.cursor()
        now = datetime.utcnow().isoformat()

        cursor.execute("""
            SELECT * FROM detection_queue
            WHERE status IN ('pending', 'failed')
            AND retry_count < ?
            AND (next_retry_at IS NULL OR next_retry_at <= ?)
            ORDER BY detected_at ASC
            LIMIT ?
        """, (self.max_retries, now, limit))

        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def mark_sent(self, queue_id: int):
        """Mark detection as successfully sent and immediately remove it"""
        cursor = self.conn.cursor()
        # Delete immediately instead of keeping history
        cursor.execute("DELETE FROM detection_queue WHERE id = ?", (queue_id,))
        self.conn.commit()
        print(f"[QUEUE] Detection ID {queue_id} successfully sent and removed from queue.")

    def mark_failed(self, queue_id: int, error_message: str = None):
        """Mark detection as failed and schedule next retry"""
        cursor = self.conn.cursor()

        # Get current retry count
        cursor.execute("SELECT retry_count FROM detection_queue WHERE id = ?", (queue_id,))
        row = cursor.fetchone()

        if not row:
            return

        retry_count = row['retry_count'] + 1
        now = datetime.utcnow().isoformat()

        if retry_count >= self.max_retries:
            # Permanent failure
            cursor.execute("""
                UPDATE detection_queue
                SET status = 'failed', retry_count = ?, last_retry_at = ?, error_message = ?
                WHERE id = ?
            """, (retry_count, now, error_message, queue_id))
        else:
            # Schedule next retry
            next_retry = self._calculate_next_retry(retry_count)
            cursor.execute("""
                UPDATE detection_queue
                SET status = 'pending', retry_count = ?, last_retry_at = ?,
                    next_retry_at = ?, error_message = ?
                WHERE id = ?
            """, (retry_count, now, next_retry, error_message, queue_id))

        self.conn.commit()

    def _calculate_next_retry(self, retry_count: int) -> str:
        delay = self.retry_delays[min(retry_count, len(self.retry_delays) - 1)]
        next_time = time.time() + delay
        return datetime.fromtimestamp(next_time).isoformat()



    def close(self):
        if self.conn:
            self.conn.close()

# Singleton Pattern
_queue_instance: Optional[DetectionQueue] = None

def get_queue() -> DetectionQueue:
    global _queue_instance
    if _queue_instance is None:
        _queue_instance = DetectionQueue()