# Empty on purpose: pytest inserts this file's directory (the repo root) into
# sys.path, so tests can `import config`, `from core import ...`, etc. without
# the repo being installed as a package.
