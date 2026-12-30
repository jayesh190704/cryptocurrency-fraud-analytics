"""SQLAlchemy model package.

Importing this package registers every model with the SQLAlchemy metadata, which
is what Flask-Migrate needs in order to autogenerate migration scripts.
"""

from app.models.address import Address, AddressEdge
from app.models.audit_log import AuditLog
from app.models.base import TimestampMixin, utcnow
from app.models.dataset_import import DatasetImport
from app.models.fraud_detection import FraudPrediction, MLModelVersion
from app.models.investigation import (
    Investigation,
    InvestigationNote,
    InvestigationTransaction,
)
from app.models.report import Report
from app.models.transaction import (
    Transaction,
    TransactionInput,
    TransactionOutput,
)
from app.models.user import User

__all__ = [
    "Address",
    "AddressEdge",
    "AuditLog",
    "DatasetImport",
    "FraudPrediction",
    "Investigation",
    "InvestigationNote",
    "InvestigationTransaction",
    "MLModelVersion",
    "Report",
    "TimestampMixin",
    "Transaction",
    "TransactionInput",
    "TransactionOutput",
    "User",
    "utcnow",
]
