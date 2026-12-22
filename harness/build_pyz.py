"""Build ruby-harness.pyz: one file that runs with any Python 3.8+ on Linux, macOS and Windows.

    python3 build_pyz.py [OUT]          (default: dist/ruby-harness.pyz)
    python3 ruby-harness.pyz --help     (or ./ruby-harness.pyz on Linux and macOS)
"""
import os, shutil, sys, tempfile, zipapp

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "dist", "ruby-harness.pyz"))
with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree(os.path.join(here, "ruby_harness"), os.path.join(tmp, "ruby_harness"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with open(os.path.join(tmp, "__main__.py"), "w") as f:
        f.write("import sys\nfrom ruby_harness.cli import main\nsys.exit(main())\n")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    zipapp.create_archive(tmp, out, interpreter="/usr/bin/env python3", compressed=True)
print(out)
