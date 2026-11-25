# Database Queue Architecture

## Overview

The Nexus agent backend uses a database queue system to eliminate SQLite lock contention and improve concurrency. This document describes the architecture, operation priorities, monitoring, and troubleshooting guidelines.

## Problem Statement

The original implementation experienced "database is locked" errors when:
- Multiple concurrent Flask API requests (thread-per-request model)
- 2 background worker threads processing jobs
- Long-running operations holding locks during model calls and history synchronization

These conflicts resulted in 503 errors and degraded user experience.

## Architecture

```mermaid
graph TB
    API[Flask API Routes<br/>thread-per-request] -->|submit operation| PQ[Priority Queue<br/>queue.PriorityQueue]
    Workers[Job Worker Threads<br/>2+ workers] -->|submit operation| PQ
    PQ -->|ordered operations| DBW[Database Queue Worker<br/>single thread]
    DBW -->|execute| DB[(SQLite Database<br/>WAL mode, single connection)]
    DBW -->|result| RF1[Response Future 1]
    DBW -->|result| RF2[Response Future 2]
    RF1 -->|wait/return| API
    RF2 -->|wait/return| Workers
    
    style DBW fill:#90EE90
    style PQ fill:#FFD700
    style DB fill:#87CEEB
```

## Key Components

### DatabaseQueueWorker

The core component that serializes all database operations:
- **Single worker thread** - Eliminates all lock contention naturally
- **Priority queue** - Critical operations processed before bulk operations
- **Future-based API** - Callers submit operations and await results
- **WAL mode** - Write-Ahead Logging for better read concurrency
- **Connection reuse** - Single long-lived connection eliminates connection overhead

### Operation Priorities

Operations are prioritized to ensure user-facing requests remain responsive:

| Priority | Level | Use Cases | Examples |
|----------|-------|-----------|----------|
| 0 | **PRIORITY_CRITICAL** | Blocking user operations | `get_job`, `cancel_job`, status checks |
| 1 | **PRIORITY_STANDARD** | Regular operations | `update_job`, `create_job`, event appends |
| 2 | **PRIORITY_BULK** | Background/batch operations | `list_jobs`, history sync, event loading |

### SQLite Optimizations

The queue worker configures SQLite for optimal performance:

```python
PRAGMA journal_mode=WAL        # Write-Ahead Logging for concurrent reads
PRAGMA busy_timeout=5000       # 5 second busy timeout
PRAGMA synchronous=NORMAL      # Faster than FULL, still safe with WAL
PRAGMA cache_size=-64000       # 64MB cache
PRAGMA temp_store=MEMORY       # Keep temp tables in memory
```

## Usage

### Enabling/Disabling

The database queue can be controlled via environment variable:

```bash
# Enable (default)
export USE_DATABASE_QUEUE=true

# Disable (fall back to global lock)
export USE_DATABASE_QUEUE=false
```

When disabled, the system falls back to the original `_DB_LOCK` implementation for backward compatibility.

### Submitting Operations

Operations are submitted through the queue worker and executed serially:

```python
from agent_backend.app.database_queue import PRIORITY_CRITICAL

def _get_job_operation(conn):
    # Your database operation using the provided connection
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    # Process and return result
    return dict(row)

# Submit operation and get a future
future = _db_queue_worker.submit_operation(
    _get_job_operation,
    priority=PRIORITY_CRITICAL,
    timeout=5.0,
    operation_name="get_job"
)

# Wait for result
result = future.result(timeout=5.0)
```

### Integration Pattern

Functions like `get_job` and `update_job` have been updated to use the queue when available:

```python
def get_job(db_path: str, job_id: str) -> dict | None:
    if _db_queue_worker is not None and USE_DATABASE_QUEUE:
        # Queue-based execution
        def _operation(conn):
            # ... database operations ...
            return result
        
        future = _db_queue_worker.submit_operation(
            _operation,
            priority=PRIORITY_CRITICAL,
            timeout=5.0,
            operation_name=f"get_job({job_id[:8]})"
        )
        return future.result(timeout=5.0)
    else:
        # Fall back to original implementation
        with _DB_LOCK, db_connection(db_path) as conn:
            # ... original code ...
```

## Monitoring

### Health Endpoint

The `/health` endpoint includes database queue metrics:

```bash
curl http://localhost:5000/health
```

Response:
```json
{
  "status": "ok",
  "workers": 2,
  "database_queue": {
    "queue_depth": 5,
    "operations_submitted": 1234,
    "operations_completed": 1229,
    "operations_failed": 0,
    "operations_timed_out": 0,
    "worker_alive": true,
    "latency_seconds": {
      "p50": 0.002,
      "p95": 0.015,
      "p99": 0.045,
      "max": 0.120,
      "mean": 0.005
    }
  }
}
```

### Admin Stats Endpoint

For detailed monitoring, use the admin endpoint:

```bash
curl http://localhost:5000/admin/database/queue-stats
```

Add `?include_snapshot=true` to see pending operations:

```bash
curl http://localhost:5000/admin/database/queue-stats?include_snapshot=true
```

Response:
```json
{
  "enabled": true,
  "metrics": {
    "queue_depth": 5,
    "operations_submitted": 1234,
    "operations_completed": 1229,
    "operations_failed": 0,
    "operations_timed_out": 0,
    "worker_alive": true,
    "latency_seconds": { ... }
  },
  "recommendations": [
    "Queue is healthy. No issues detected."
  ],
  "pending_operations": [
    {
      "priority": 0,
      "operation_name": "get_job(abc12345)",
      "queued_seconds": 0.05,
      "timeout": 5.0
    }
  ]
}
```

### Key Metrics

| Metric | Description | Healthy Range |
|--------|-------------|---------------|
| `queue_depth` | Number of pending operations | < 10 normally, < 100 under load |
| `operations_completed` | Total operations executed | Increasing steadily |
| `operations_failed` | Failed operations | < 1% of completed |
| `operations_timed_out` | Operations that exceeded timeout | 0 ideally |
| `worker_alive` | Worker thread status | true |
| `latency_seconds.p99` | 99th percentile latency | < 0.1s for critical ops |

## Troubleshooting

### High Queue Depth

**Symptom**: `queue_depth` > 100

**Causes**:
- Slow database operations blocking the queue
- Sudden spike in concurrent requests
- Long-running history synchronization

**Solutions**:
1. Check for slow operations in logs (operations > 100ms are logged as warnings)
2. Consider breaking up large operations into smaller batches
3. Review and optimize slow SQL queries
4. Increase worker resources if consistently high

### High Latency

**Symptom**: `latency_seconds.p95` > 1.0s

**Causes**:
- Large history synchronization operations
- Complex SQL queries without proper indexes
- Database file I/O bottleneck

**Solutions**:
1. Review operations logged as "slow" (> 100ms)
2. Add database indexes for frequently queried columns
3. Consider batching large operations (see `_sync_history_events_conn`)
4. Move database to faster storage (SSD)

### Operation Failures

**Symptom**: `operations_failed` > 1% of completed

**Causes**:
- Application bugs in operation callables
- Database constraint violations
- Disk space or permission issues

**Solutions**:
1. Check application logs for error details
2. Review failed operation stack traces
3. Ensure database file has proper permissions
4. Check disk space availability

### Operation Timeouts

**Symptom**: `operations_timed_out` > 0

**Causes**:
- Operations taking longer than configured timeout
- Queue backlog causing operations to timeout before execution
- Very slow database queries

**Solutions**:
1. Increase timeout for slow but necessary operations
2. Optimize slow queries
3. Break up large operations into smaller chunks
4. Review queue depth - may indicate upstream bottleneck

### Worker Not Alive

**Symptom**: `worker_alive` = false

**Causes**:
- Worker thread crashed due to unhandled exception
- Application shutdown in progress
- Database connection lost

**Solutions**:
1. Check application logs for worker crash errors
2. Restart the application
3. If recurring, file a bug report with logs

## Performance Tuning

### Timeout Configuration

Different operation types may need different timeouts:

```python
# Critical, fast operations
timeout=5.0  # get_job, cancel_job

# Standard operations
timeout=30.0  # update_job, create_job

# Bulk operations (may be slow)
timeout=60.0  # list_jobs, history sync
```

### Priority Assignment Guidelines

**Use PRIORITY_CRITICAL for**:
- User-initiated status checks
- Cancellation requests
- Real-time queries needed for UI responsiveness

**Use PRIORITY_STANDARD for**:
- Job updates
- Job creation
- Event appends
- Task context updates

**Use PRIORITY_BULK for**:
- Listing operations (pagination can help)
- History synchronization
- Event loading (can be batched)
- Background cleanup tasks

### Batching Large Operations

For operations that process many records, use batching:

```python
def _sync_history_events_conn(conn, job_id, history, source="runtime"):
    # Process in chunks of 50 messages
    BATCH_SIZE = 50
    for i in range(0, len(history), BATCH_SIZE):
        batch = history[i:i+BATCH_SIZE]
        # Process batch
        # Commit between batches to release lock briefly
        conn.commit()
```

## Migration Guide

### For New Operations

When adding new database operations:

1. Determine the appropriate priority level
2. Implement operation as a function accepting `conn: sqlite3.Connection`
3. Submit through queue worker if available
4. Provide fallback to direct execution

Example:

```python
def my_new_operation(db_path: str, arg1: str) -> dict:
    from .database_queue import PRIORITY_STANDARD
    
    if _db_queue_worker is not None and USE_DATABASE_QUEUE:
        def _operation(conn):
            # Your database logic here
            result = conn.execute("SELECT ...").fetchone()
            return dict(result)
        
        future = _db_queue_worker.submit_operation(
            _operation,
            priority=PRIORITY_STANDARD,
            timeout=10.0,
            operation_name="my_new_operation"
        )
        return future.result(timeout=10.0)
    else:
        # Fallback implementation
        with _DB_LOCK, db_connection(db_path) as conn:
            result = conn.execute("SELECT ...").fetchone()
            return dict(result)
```

### For Existing Code

Existing code continues to work unchanged. The queue is opt-in via:
- Functions explicitly updated to use the queue (e.g., `get_job`, `update_job`)
- Environment variable `USE_DATABASE_QUEUE=true`

To disable the queue and use the original implementation:
```bash
export USE_DATABASE_QUEUE=false
```

## Best Practices

1. **Keep operations short** - Target < 100ms per operation when possible
2. **Use appropriate priorities** - Don't mark everything critical
3. **Handle timeouts gracefully** - Operations may timeout under load
4. **Monitor metrics regularly** - Watch for trends in queue depth and latency
5. **Log slow operations** - Already done automatically for ops > 100ms
6. **Batch large operations** - Process records in chunks, commit between batches
7. **Use meaningful operation names** - Helps with debugging and monitoring
8. **Test with queue disabled** - Ensure fallback paths still work

## Known Limitations

1. **Single writer** - Only one operation executes at a time (by design, eliminates locks)
2. **No cross-operation transactions** - Each submitted operation is its own transaction
3. **Memory queue** - Pending operations lost on restart (by design for simplicity)
4. **Synchronous futures** - Operations block caller until complete (async alternative possible future enhancement)

## Future Enhancements

Potential improvements for future iterations:

- **Circuit breaker pattern** - Automatic degradation when queue health degrades
- **Read-only connection pool** - Separate pool for read-only operations
- **Persistent queue** - Option to persist pending operations across restarts
- **Async/await API** - Non-blocking alternative to futures
- **Automatic retry** - Configurable retry for transient failures
- **Metrics export** - Prometheus/StatsD integration
- **Admin UI** - Web dashboard for queue monitoring

## References

- Implementation: `agent_backend/app/database_queue.py`
- Integration: `agent_backend/app/database.py`
- Tests: `tests/test_database_queue.py`
- SQLite WAL mode: https://www.sqlite.org/wal.html
