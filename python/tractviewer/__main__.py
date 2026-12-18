import sys

if __package__ in (None, ""):  # run as a file (see _binary.SELF): make the package importable
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tractviewer._binary import main

sys.exit(main())
