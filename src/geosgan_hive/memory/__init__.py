"""v0.10.0 M1: persistent memory CONTRACTS and POLICY only.

Pure Python (pydantic), no new dependencies, no database changes, no FTS5, no
agent/API integration, no consolidation, no model calls. The memory engine is
optional and disabled by default; importing geosgan_hive never imports this
package unless explicitly used.
"""

from __future__ import annotations

from .audit import (
    MAX_AUDIT_DETAIL_BYTES,
    MemoryAuditEvent,
    MemoryAuditOutcome,
    build_audit_event,
)
from .contracts import (
    MAX_CONTENT_BYTES,
    MAX_METADATA_DEPTH,
    MAX_METADATA_ITEMS,
    MAX_PROVENANCE_BYTES,
    MEMORY_ID_PATTERN,
    PRINCIPAL_ID_PATTERN,
    PROJECT_ID_PATTERN,
    SOURCE_ID_REF_PATTERN,
    MemoryOrigin,
    MemoryRecordInput,
    MemoryType,
    Principal,
    RetentionPolicy,
    Sensitivity,
    Trust,
    TrustedMemoryRecord,
    canonical_json,
    integrity_digest,
    mint_trusted_record,
    new_memory_id,
)
from .lifecycle import (
    DELETION_EFFECTS,
    RETRIEVABLE_STATES,
    LifecycleError,
    LifecycleState,
    check_expected_revision,
    is_retrievable,
    prepare_update,
    validate_transition,
)
from .policy import (
    MemoryPermission,
    MemoryPolicy,
    PolicyDecision,
    Role,
    role_for_principal,
)

__all__ = [
    "DELETION_EFFECTS",
    "MAX_AUDIT_DETAIL_BYTES",
    "MAX_CONTENT_BYTES",
    "MAX_METADATA_DEPTH",
    "MAX_METADATA_ITEMS",
    "MAX_PROVENANCE_BYTES",
    "MEMORY_ID_PATTERN",
    "PRINCIPAL_ID_PATTERN",
    "PROJECT_ID_PATTERN",
    "RETRIEVABLE_STATES",
    "SOURCE_ID_REF_PATTERN",
    "LifecycleError",
    "LifecycleState",
    "MemoryAuditEvent",
    "MemoryAuditOutcome",
    "MemoryOrigin",
    "MemoryPermission",
    "MemoryPolicy",
    "MemoryRecordInput",
    "MemoryType",
    "PolicyDecision",
    "Principal",
    "RetentionPolicy",
    "Role",
    "Sensitivity",
    "Trust",
    "TrustedMemoryRecord",
    "build_audit_event",
    "canonical_json",
    "check_expected_revision",
    "integrity_digest",
    "is_retrievable",
    "mint_trusted_record",
    "new_memory_id",
    "prepare_update",
    "role_for_principal",
    "validate_transition",
]
