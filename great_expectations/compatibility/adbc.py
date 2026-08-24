from __future__ import annotations

from typing import Final

from great_expectations.compatibility.not_imported import NotImported

ADBC_NOT_IMPORTED = NotImported(
    "ADBC is not installed; install great_expectations[snowflake-adbc] and "
    "install the Snowflake driver with 'dbc install snowflake'"
)

try:
    import adbc_driver_manager
    from adbc_driver_manager import dbapi as adbc_dbapi
except ImportError:
    adbc_driver_manager = ADBC_NOT_IMPORTED  # type: ignore[assignment] # FIXME CoP
    adbc_dbapi = ADBC_NOT_IMPORTED  # type: ignore[assignment] # FIXME CoP

IS_ADBC_INSTALLED: Final[bool] = adbc_driver_manager is not ADBC_NOT_IMPORTED
