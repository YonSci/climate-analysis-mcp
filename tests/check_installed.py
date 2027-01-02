"""Checks the installed package or the container, from outside the repository: an MCP client starts the command, asks for the tools and calls one.

    python tests/check_installed.py        after  pip install .   in an environment of its own
"""
import asyncio
import shutil
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import climate
from climate import config, maps, regions, registry

assert config.SHIPPED.is_dir(), f"This is not the installed package but {climate.__file__}"
assert config.HOME != config.PROJECT and config.reference("boundaries/lakes.geojson").is_file()
assert regions.groups()["categories"] and len(registry.all_indicators()) > 50


async def main():
    command = shutil.which("climate-analysis-mcp") or str(Path(sys.executable).with_name("climate-analysis-mcp"))
    async with stdio_client(StdioServerParameters(command=command)) as (a, b), ClientSession(a, b) as s:
        await s.initialize()
        tools = (await s.list_tools()).tools
        found = await s.call_tool("list_indicators", {})
        bad = getattr(found, "is_error", getattr(found, "isError", False))
        assert len(tools) >= 35 and not bad, found
        print(f"Version {climate.__version__}: {len(tools)} tools, an answer from list_indicators, data folder {config.HOME}")


asyncio.run(main())
