"""The process of the ``reloads_alike`` check: load a pickled fitted method and predict a pickled test side.

``python -P -m tabarena.certify.reload FOLDER`` reads ``spec.json``, ``fitted.pkl`` and ``test.pkl`` from the folder
and writes ``predictions.pkl``. It runs in a fresh interpreter, so the predictions come from what the pickle holds
and the files it names, and from nothing the fitting process kept in memory.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path


def main(folder: str) -> int:
    """Load, prepare and predict; the exit code is 0 when the predictions were written."""
    from tabarena.method import method_entry, settings_of
    from tabarena.method.weights import pinned

    root = Path(folder)
    spec = json.loads((root / "spec.json").read_text())
    entry = method_entry(spec["method"])
    weights = settings_of(entry.cls, entry.config(spec["config"])).weights
    hub = None if spec.get("hub") is None else Path(spec["hub"])
    with pinned(weights, hub):  # the declared weights, read as the fitting process read them
        fitted = pickle.loads((root / "fitted.pkl").read_bytes())
        test = pickle.loads((root / "test.pkl").read_bytes())
        fitted.prepare_predict()
        predictions = fitted.predict(test)
    (root / "predictions.pkl").write_bytes(pickle.dumps(predictions))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
