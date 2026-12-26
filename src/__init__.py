"""IEEE-CIS fraud detection package."""

import os

# MLflow 3 sends usage telemetry unless told otherwise. This project handles
# transaction data, so nothing is reported unless an operator opts in.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
