"""Climate indices and variability for Africa, shared by the notebooks and the MCP server."""
import os

__version__ = "1.16"
# All files here use zlib, which is built in. Without this, HDF5 looks on disk for optional compression plug-ins at every variable it opens, 25-50 ms each time on Windows.
os.environ.setdefault("HDF5_PLUGIN_PRELOAD", "::")
