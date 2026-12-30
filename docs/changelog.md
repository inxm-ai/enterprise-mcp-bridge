# Changelog

All notable changes to Enterprise MCP Bridge will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `GENERATED_UI_TOOLS=true` gives agents `create_ui`, `update_ui`, `copy_ui`, `open_ui`, `list_uis` and `ui_status`: they build a UI on the server's tools and return it as an MCP App
- MCP Apps passthrough: downstream servers are told that the client can show UIs (`io.modelcontextprotocol/ui`), a tool result's `_meta` is kept in the REST answer, and `POST /resources/read` (`{"uri": ...}`) reads a resource by URI with its `_meta`, listed or not
- Comprehensive documentation site using Docsify
- Diataxis-based documentation structure (Tutorials, How-To, Reference, Explanation)
- GitHub Pages deployment workflow
- A tool or prompt error's HTTP `detail` is the result envelope as JSON (`isError`, `content`, `structuredContent`) instead of its printed form, so callers read the typed payload without parsing text
- A typed tool error whose `structuredContent.result.error.retryable` is true is reported as HTTP 503 with a `Retry-After` header, so callers keep retrying failures the tool itself calls transient; other `isError` results stay 422
- A read-only tool whose error text is a JSON object with `status` 429, 502, 503 or 504 is reported as HTTP 503 with a `Retry-After` header too. Only tools marked read-only (`readOnlyHint` or `READ_ONLY_TOOLS`) qualify; for all others the result stays 422, because a write may have gone through before the error
- The negotiated MCP protocol revision is logged once per downstream session (`[MCP] Protocol ... negotiated with ...`)
- `MCP_ELICITATION_AUTO_ACCEPT=true` accepts an upstream confirmation form for callers that already had the person approve the call. Without it, a sessionless call such as Gmail's `send_message` failed as a bare 502

- `MCP_TOOLS_CACHE_TTL_SECONDS` answers `GET /tools` of a local server from a cached list instead of starting the server for each listing (default off)
- Each SSE session to a remote server sends its own random `X-MCP-Session-Affinity` id on all its requests, so a load balancer in front of several pods can keep a session on one pod

### Changed
- MCP protocol errors from an upstream server are no longer answered 502 for every code but two: resource not found is 404, method not found 501, URL elicitation required 409, missing required client capability 422, and the bridge's own request timeout 504. Unknown codes and internal errors stay 502, invalid request and invalid params stay 400
- MCP Python SDK v2 (`mcp>=2.2,<3`). Sessions still open with the `initialize` handshake (protocol 2025-11-25 and earlier) by default; `MCP_PROTOCOL_NEGOTIATION=auto` probes `server/discover` first and speaks 2026-07-28 to servers that support it, falling back to the handshake for the rest. The modern wire carries no client-bound notifications, so progress streaming, log forwarding and elicitation are not yet proven on it; enable it per deployment. The REST envelopes (`isError`, `structuredContent`, `inputSchema`, ...) are unchanged
- The SSE proxy builds its low-level MCP server from explicit handlers (`_build_proxy_handlers`); a failed proxied tool call is still answered as a tool error, never as a protocol error

### Fixed
- The model that writes a generated UI is shown what the tools answer. It only saw their names and guessed the fields, so parts of a page stayed empty
- Tools that need a date are sampled too while a UI is generated, and answers that had to be made up are marked as such
- Generated UIs missed data beyond the 20th field of a tool's answer, as the sample they are built from was cut there
- The first test run of every UI generated for an ordinary server failed on a missing `dummyDataGatewayHints` export
- `GET /sse` answered 200 and then cut the stream when admission refused the server a slot. It now answers `503` with `Retry-After` and `X-MCP-Admission: refused`, and a bridge using that server as its remote passes both on
- Write tools of Google's hosted Workspace MCP servers (Calendar `create_event`, Gmail `send_message`, ...) failed with HTTP 502: a tool call refused for a missing client capability now moves the session to 2026-07-28, if the server offers it, and is sent again, and the server's `input_required` question is answered through the elicitation path. With `MCP_ELICITATION_AUTO_ACCEPT=true` their approval is answered `ALLOW_ONCE` for sessionless calls
- `GET /resources/{name}` streamed a binary resource's base64 text; it now streams the decoded bytes with the resource's media type
- Building a generated UI could run a write tool for real when `EFFECT_TOOLS` did not list it. Tools whose annotations say that they write are now simulated there too

## [0.4.2] - 2024-01-15

### Added
- Session management with automatic cleanup
- Group-based data access control
- Token exchange for downstream services
- Remote MCP server support
- OpenTelemetry integration for observability

### Changed
- Improved error handling and HTTP status codes
- Enhanced OAuth token validation
- Better session lifecycle management

### Fixed
- Session timeout edge cases
- Token refresh timing issues
- Memory leaks in long-running sessions

## [0.4.0] - 2024-01-01

### Added
- Multi-user session support
- OAuth2 authentication integration
- Redis-based session manager
- Automatic token injection
- Prometheus metrics endpoint

### Changed
- Migrated to FastAPI from Flask
- Improved MCP protocol handling
- Enhanced security model

## [0.3.0] - 2023-12-01

### Added
- Basic session management
- Tool discovery and invocation
- Docker support
- Auto-generated API documentation

### Changed
- Simplified configuration
- Improved process management

## [0.2.0] - 2023-11-01

### Added
- Initial FastAPI implementation
- MCP server wrapper
- REST endpoint mapping

## [0.1.0] - 2023-10-01

### Added
- Initial release
- Basic MCP protocol support
- Simple REST interface

---

## Release Notes

### Version 0.4.2

This release focuses on production readiness and enterprise features:

**Highlights:**
- 🔒 Enhanced security with OAuth2 token exchange
- 📊 Comprehensive observability with OpenTelemetry
- 🔄 Remote MCP server support for distributed architectures
- 👥 Group-based access control for multi-tenant deployments
- 📝 Complete documentation overhaul

**Migration Guide:**

From 0.3.x to 0.4.x:
1. Update environment variables for new OAuth configuration
2. Migrate to Redis session manager for production deployments
3. Review and update security configurations
4. Test group-based access if using multi-tenancy

**Breaking Changes:**
- Session manager configuration changed from `REDIS_ENABLED` to `SESSION_MANAGER_TYPE`
- OAuth configuration restructured (see documentation)

**Deprecations:**
- None in this release

For detailed migration instructions, see the [Migration Guide](https://github.com/inxm-ai/enterprise-mcp-bridge/blob/main/MIGRATION.md).

---

## Contributing

See [CONTRIBUTING.md](contributing.md) for how to contribute changes and additions to this changelog.

## Links

- [Repository](https://github.com/inxm-ai/enterprise-mcp-bridge)
- [Issues](https://github.com/inxm-ai/enterprise-mcp-bridge/issues)
- [Releases](https://github.com/inxm-ai/enterprise-mcp-bridge/releases)
