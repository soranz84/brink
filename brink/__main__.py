import sys

from .cli import main

# guarded: the optimisation of a non-circular search may start processes,
# which import the main module again
if __name__ == "__main__":
    sys.exit(main())
