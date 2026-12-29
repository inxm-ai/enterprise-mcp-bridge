"""Names of the MCP Apps extension (io.modelcontextprotocol/ui, 2026-01-26)."""

EXTENSION_ID = "io.modelcontextprotocol/ui"
APP_MIME_TYPE = "text/html;profile=mcp-app"

# Sent to downstream servers: some list their UI tools only to clients that
# say they can show them.
CLIENT_EXTENSIONS = {EXTENSION_ID: {"mimeTypes": [APP_MIME_TYPE]}}
