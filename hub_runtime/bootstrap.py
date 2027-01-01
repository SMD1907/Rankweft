"""Append isolated HTTP dependencies after the selected SDK's own packages."""

import os
import runpy
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Expected a module to run')
    if fallback := os.environ.pop('RANKWEFT_FALLBACK_SITE', None):
        sys.path.append(fallback)
    module = sys.argv.pop(1)
    runpy.run_module(module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
