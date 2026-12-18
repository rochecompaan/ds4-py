"""Run the real agent CLI with the downstream test extension for subprocess tests."""

import sys

from pax_extension_support import DownstreamExtension

from ds4py import agent_cli


def main() -> int:
    return agent_cli.main(sys.argv[1:], extension=DownstreamExtension())


if __name__ == "__main__":
    raise SystemExit(main())
