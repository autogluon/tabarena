"""The Hub repository and commit of the Kumo Tabular checkpoints. Imports nothing, so it loads without ``sdm``."""

from __future__ import annotations

HF_REPO_ID = "nvidia/Kumo-Tabular"
#: The commit the Hub tag ``v1.0.1`` points to, the revision the library itself loads: the ``v1.0.0`` checkpoints
#: plus the ``config.json`` the Hub's download statistics count. Pinned so a push to the repo never silently
#: changes the benchmarked weights. It is the commit and not the id of the tag (``b2f5a9d6...``): the Hub serves
#: both, but a Hub cache files a download under the id it was asked for, so only the commit is found offline by
#: every reader.
HF_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
