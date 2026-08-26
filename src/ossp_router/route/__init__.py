# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Budget-aware prompt-only router.

The runtime in this package imports only the Python standard library and the
frozen v1 protocol helpers in :mod:`ossp_router.protocol`.  Training code that
needs NumPy lives in ``training/`` and never ships inside the submission image.
"""

from __future__ import annotations

ARTIFACT_TYPE = "ossp-budget-router-v1"
ARTIFACT_SCHEMA_VERSION = 1

__all__ = ["ARTIFACT_TYPE", "ARTIFACT_SCHEMA_VERSION"]
