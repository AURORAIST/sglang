"""Make the lab root importable from the flat bench modules.

The replay engine under ``bench/python`` is a set of script-style modules, so
when it is imported by ``pipeline.py`` or by a test the shared ``params`` and
``versions`` modules at the lab root are not on ``sys.path`` yet.  Importing
this module first installs that one path.
"""

import sys
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[2]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))
