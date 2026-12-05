"""Lets `python -m oxagen_stella_agent` start the same command as `oxagen-stella-agent`."""

import sys

from oxagen_stella_agent.cli import main

sys.exit(main())
