from datetime import datetime, timedelta
import logging
from typing import Dict, Any, Optional
from json import JSONDecodeError
from urllib.parse import parse_qsl

from app.vars import (
    AUTH_ALLOW_UNSAFE_CERT,
    AUTH_BASE_URL,
    AUTH_PROVIDER,
    AUTH_TOKENS_INTERNAL_URL,
    AZURE_METADATA_CLIENT_ID,
    AZURE_METADATA_IDENTITY_RESOURCE,
    AZURE_METADATA_SERVER_URL,
    AZURE_METADATA_TOKEN_TIMEOUT_SECONDS,
    GCP_METADATA_IDENTITY_AUDIENCE,
    GCP_METADATA_SERVER_URL,
    GCP_METADATA_TOKEN_TIMEOUT_SECONDS,
    INTERNAL_API_SECRET,
    KEYCLOAK_PROVIDER_ALIAS,
    KEYCLOAK_PROVIDER_REFRESH_MODE,
    KEYCLOAK_REALM,
    KEYCLOAK_ISSUER,
    LOG_TOKEN_VALUES,
    MCP_CONNECTION_ID,
    MCP_REMOTE_SERVER,
    SERVICE_NAME,
    USER_API_KEY_ALLOWED_CLIENTS,
)
import os
import jwt
from jwt import DecodeError, InvalidTokenError

import requests

from app.utils import mask_token, token_fingerprint
from app.multi_server import (
    current_auth_provider,
    current_keycloak_provider_alias,
    current_remote_url,
)

logger = logging.getLogger("uvicorn.error")


def _token_metadata(token: Any) -> Dict[str, Any]:
    """Token-free facts about a token response, safe for logs and traces."""
    if not isinstance(token, dict):
        return {"present": False}
    return {
        "present": True,
        "has_access_token": bool(token.get("access_token")),
        "has_refresh_token": bool(token.get("refresh_token")),
        "expires_in": token.get("expires_in"),
        "token_type": token.get("token_type"),
    }


class TokenRetriever:
    def retrieve_token(self, token: str) -> Dict[str, Any]:
        pass


class TokenRetrieverFactory:
    def get(self) -> TokenRetriever:
        """
        Factory method to retrieve the appropriate token retriever based on environment variables.
        """
        provider: str = current_auth_provider(AUTH_PROVIDER)
        if provider == "keycloak":
            return KeyCloakTokenRetriever()
        elif provider == "user-api-key":
            return UserApiKeyTokenRetriever()
        elif provider == "gcp-metadata":
            return GcpMetadataTokenRetriever()
        elif provider == "azure-metadata":
            return AzureManagedIdentityTokenRetriever()
        elif provider == "aws-metadata":
            return AwsWebIdentityTokenRetriever()
        elif provider == "token-exchange":
            return TokenExchangeTokenRetriever()
        else:
            raise ValueError(f"Unsupported provider: {provider}")


class UserLoggedOutException(Exception):
    """Exception raised when the user is logged out."""

    def __init__(self, message: str = "User is logged out or unauthorized"):
        self.message = message
        super().__init__(message)


class ProviderNotConnectedError(UserLoggedOutException):
    """Keycloak has no stored token for the provider: the account is not linked.

    The person is signed in to the platform; what is missing is their account
    with the provider. Callers must not ask them to sign in to the platform
    again, so the bridge answers it as ``upstream_auth_required``.
    """

    def __init__(self, provider_alias: str):
        self.provider_alias = provider_alias
        super().__init__(
            f"{provider_alias} requires you to connect your account (sign in) "
            "before this can run. Connect your account, then try again."
        )


class ProviderTokenExpiredError(UserLoggedOutException):
    """The person's stored provider token expired and could not be renewed.

    Raised only after Keycloak returned a stored token for the provider, so
    the person is signed in and linked: the link itself needs renewing. The
    bridge must not fall back to the caller's own token here, since a server
    that wants the provider's token would get a credential for the wrong
    service and fail in a misleading way.
    """

    def __init__(self, provider_alias: str):
        self.provider_alias = provider_alias
        super().__init__(
            f"The {provider_alias} connection has expired and could not be "
            f"renewed. Reconnect {provider_alias} and try again."
        )


_jwks_client = None


def _get_jwks_client():
    """Cached PyJWKClient for the configured Keycloak realm."""
    global _jwks_client
    if _jwks_client is None:
        import ssl

        jwks_url = (
            f"{AUTH_BASE_URL}/realms/{KEYCLOAK_REALM}" "/protocol/openid-connect/certs"
        )
        ssl_context = None
        if AUTH_ALLOW_UNSAFE_CERT:
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
        _jwks_client = jwt.PyJWKClient(
            jwks_url, cache_keys=True, ssl_context=ssl_context
        )
    return _jwks_client


def verified_caller_claims(token: str) -> Dict[str, Any]:
    """Verify a Keycloak token and return its claims, or fail closed.

    Enforces: signature against the realm JWKS, a present and valid exp,
    the exact configured issuer (KEYCLOAK_ISSUER, defaulting to
    {AUTH_BASE_URL}/realms/{realm}). Fails closed with
    UserLoggedOutException on any violation.
    The bridge accepts direct Bearer tokens (desktop clients bypass the
    ingress proxy), so any authorization decision based on token claims
    must go through this function, never an unverified decode.
    """
    try:
        signing_key = _get_jwks_client().get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            options={"verify_aud": False, "require": ["exp", "iss"]},
        )
    except Exception as exc:
        raise UserLoggedOutException(
            f"Access token failed verification: {exc}"
        ) from exc

    expected_issuer = KEYCLOAK_ISSUER or f"{AUTH_BASE_URL}/realms/{KEYCLOAK_REALM}"
    if claims.get("iss") != expected_issuer:
        raise UserLoggedOutException(
            f"Access token issued by unexpected issuer: {claims.get('iss')}"
        )

    return claims


def _ensure_allowlisted_client(
    claims: Dict[str, Any], *, allowed_clients: list, allowlist_name: str
) -> None:
    if not allowed_clients:
        raise UserLoggedOutException(
            f"{allowlist_name} is not configured; refusing to trust tokens "
            "from unspecified clients"
        )
    azp = claims.get("azp")
    aud = claims.get("aud")
    audiences = aud if isinstance(aud, list) else [aud] if aud else []
    token_clients = [c for c in [azp, *audiences] if c]
    if not any(c in allowed_clients for c in token_clients):
        raise UserLoggedOutException(
            f"Access token client(s) {token_clients} not in the allowlist"
        )


def verified_keycloak_claims(token: str) -> Dict[str, Any]:
    """Verify a Keycloak token before it may release a stored credential."""
    claims = verified_caller_claims(token)
    _ensure_allowlisted_client(
        claims,
        allowed_clients=USER_API_KEY_ALLOWED_CLIENTS,
        allowlist_name="USER_API_KEY_ALLOWED_CLIENTS",
    )
    return claims


def stored_connection_fields(payload: Dict[str, Any]) -> Dict[str, str]:
    """The named string values of a connection-key lookup; empty when none."""
    fields = payload.get("fields")
    if not isinstance(fields, dict):
        return {}
    return {
        name: value
        for name, value in fields.items()
        if isinstance(name, str) and isinstance(value, str) and value
    }


class UserApiKeyTokenRetriever(TokenRetriever):
    """Per-user API keys for a connection (AUTH_PROVIDER=user-api-key).

    The requesting user's Keycloak token identifies them (email claim);
    their stored key for MCP_CONNECTION_ID is fetched from app-auth-tokens'
    internal API and used as the bearer credential toward the remote MCP.
    """

    def __init__(self):
        self.auth_tokens_url = AUTH_TOKENS_INTERNAL_URL.rstrip("/")
        self.connection_id = MCP_CONNECTION_ID
        self.internal_secret = INTERNAL_API_SECRET
        # X-Service-ID toward app-auth-tokens: the bridge's own identity,
        # e.g. "mcp-notes-server" (matched by the mcp-* allow-list there).
        self.service_id = SERVICE_NAME
        self.allow_unsafe_cert = AUTH_ALLOW_UNSAFE_CERT
        self.logger = logger

    def _verified_claims(self, keycloak_token: str) -> Dict[str, Any]:
        return verified_keycloak_claims(keycloak_token)

    def _resolve_email(self, keycloak_token: str) -> str:
        # A raw credential is released based on this identity — the token
        # signature MUST be verified, unlike the broker path where Keycloak
        # itself re-validates the token server-side.
        claims = self._verified_claims(keycloak_token)
        email = (
            claims.get("email") or claims.get("preferred_username") or claims.get("upn")
        )
        if not email:
            raise UserLoggedOutException(
                "The user's access token carries no email claim"
            )
        return email

    def retrieve_token(self, keycloak_token: str) -> Dict[str, Any]:
        if (
            not self.auth_tokens_url
            or not self.connection_id
            or not self.internal_secret
        ):
            # INTERNAL_API_SECRET is mandatory: without it the only thing
            # sent to the credential store is the spoofable X-Service-ID,
            # which is identity metadata, not authentication.
            self.logger.error(
                "[UserApiKey] AUTH_TOKENS_INTERNAL_URL, MCP_CONNECTION_ID "
                "and INTERNAL_API_SECRET must all be set for "
                "AUTH_PROVIDER=user-api-key"
            )
            return {"success": False, "error": "user_api_key_misconfigured"}

        email = self._resolve_email(keycloak_token)
        url = (
            f"{self.auth_tokens_url}/api/internal/connection-key/"
            f"{email}/{self.connection_id}"
        )
        headers = {"X-Service-ID": self.service_id}
        if self.internal_secret:
            headers["X-Internal-Secret"] = self.internal_secret

        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=10,
                verify=not self.allow_unsafe_cert,
            )
        except requests.RequestException as exc:
            self.logger.error("[UserApiKey] Connection key lookup failed: %s", exc)
            return {"success": False, "error": "connection_key_lookup_failed"}

        if response.status_code == 404:
            raise UserLoggedOutException(
                f"No API key configured for connection '{self.connection_id}'. "
                "Add one in your profile under Connections."
            )
        if response.status_code != 200:
            self.logger.error(
                "[UserApiKey] Connection key lookup returned HTTP %s",
                response.status_code,
            )
            return {"success": False, "error": "connection_key_lookup_failed"}

        try:
            payload = response.json()
        except JSONDecodeError:
            return {"success": False, "error": "connection_key_lookup_failed"}
        key = payload.get("key")
        fields = stored_connection_fields(payload)
        if not key and not fields:
            raise UserLoggedOutException(
                f"No API key configured for connection '{self.connection_id}'. "
                "Add one in your profile under Connections."
            )
        message = f"[UserApiKey] Using per-user key for connection {self.connection_id}"
        if fields:
            message = f"{message} ({len(fields)} field(s))"
        for secret in [key, *fields.values()]:
            message = mask_token(message, secret)
        self.logger.info(message)
        if not fields:
            return {"success": True, "access_token": key, "token_type": "Bearer"}
        return {
            "success": True,
            "access_token": key or None,
            "token_type": "Bearer",
            "fields": fields,
        }


class AmbientIdentityTokenRetriever(TokenRetriever):
    """Base for retrievers that self-fetch a fresh, short-lived bearer
    token ambiently from the host platform on every call.

    Unlike KeyCloakTokenRetriever/UserApiKeyTokenRetriever, these ignore the
    caller's token entirely and never persist anything — the platform is
    trusted to vouch for the bridge's own identity. Any failure (timeout,
    connection error, non-2xx, empty body, missing file) fails closed via
    UserLoggedOutException: there is no legitimate fallback to a shared or
    caller-supplied token for an ambient-identity provider.
    """

    unavailable_message = "Ambient identity provider unreachable"
    logger = logger

    def _fetch_token(self) -> str:
        raise NotImplementedError

    def retrieve_token(self, token: str) -> Dict[str, Any]:
        try:
            raw_token = self._fetch_token()
        except UserLoggedOutException:
            raise
        except Exception as exc:
            self.logger.error(
                "[%s] %s: %s", type(self).__name__, self.unavailable_message, exc
            )
            raise UserLoggedOutException(self.unavailable_message) from exc

        if not raw_token:
            raise UserLoggedOutException(self.unavailable_message)

        return {"success": True, "access_token": raw_token, "token_type": "Bearer"}


class GcpMetadataTokenRetriever(AmbientIdentityTokenRetriever):
    """AUTH_PROVIDER=gcp-metadata: GCE/Cloud Run/GKE metadata-server identity token."""

    unavailable_message = (
        "GCP metadata server unreachable — this auth mode requires running "
        "on GCE/Cloud Run/GKE"
    )

    def _fetch_token(self) -> str:
        audience = GCP_METADATA_IDENTITY_AUDIENCE or current_remote_url(
            MCP_REMOTE_SERVER
        )
        url = (
            f"{GCP_METADATA_SERVER_URL.rstrip('/')}/computeMetadata/v1/"
            "instance/service-accounts/default/identity"
        )
        response = requests.get(
            url,
            headers={"Metadata-Flavor": "Google"},
            params={"audience": audience},
            timeout=GCP_METADATA_TOKEN_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.text.strip()


class AzureManagedIdentityTokenRetriever(AmbientIdentityTokenRetriever):
    """AUTH_PROVIDER=azure-metadata: Azure Instance Metadata Service managed-identity token."""

    unavailable_message = (
        "Azure Instance Metadata Service unreachable — this auth mode "
        "requires running on an Azure resource with a managed identity"
    )

    def _fetch_token(self) -> str:
        resource = AZURE_METADATA_IDENTITY_RESOURCE or current_remote_url(
            MCP_REMOTE_SERVER
        )
        url = f"{AZURE_METADATA_SERVER_URL.rstrip('/')}/metadata/identity/oauth2/token"
        params = {"api-version": "2018-02-01", "resource": resource}
        if AZURE_METADATA_CLIENT_ID:
            params["client_id"] = AZURE_METADATA_CLIENT_ID
        response = requests.get(
            url,
            headers={"Metadata": "true"},
            params=params,
            timeout=AZURE_METADATA_TOKEN_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json().get("access_token")


class AwsWebIdentityTokenRetriever(AmbientIdentityTokenRetriever):
    """AUTH_PROVIDER=aws-metadata: EKS IRSA/Pod Identity projected OIDC token.

    AWS's instance metadata service hands out SigV4 signing credentials, not
    a portable bearer JWT for an arbitrary external audience, so there is no
    metadata-server HTTP call to make here. The equivalent ambient,
    short-lived identity token on AWS is the OIDC token Kubernetes projects
    into the pod filesystem for IRSA/Pod Identity, at the path given by the
    standard AWS_WEB_IDENTITY_TOKEN_FILE env var (set automatically by EKS).
    """

    unavailable_message = (
        "AWS_WEB_IDENTITY_TOKEN_FILE unreadable — this auth mode requires "
        "running on EKS with IAM Roles for Service Accounts (IRSA) / Pod Identity"
    )

    def _fetch_token(self) -> str:
        token_file = os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE", "")
        if not token_file:
            raise UserLoggedOutException(self.unavailable_message)
        with open(token_file, "r") as f:
            return f.read().strip()


class TokenServiceUnavailableError(Exception):
    """The token endpoint could not be reached or failed on its side.

    Not the caller's fault, so it must not become a 401: the remote MCP
    session maps it to 503 with Retry-After.
    """


TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange"
ACCESS_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token"
SERVER_ERROR_STATUS = 500


class TokenExchangeTokenRetriever(TokenRetriever):
    """AUTH_PROVIDER=token-exchange: a token meant only for the remote.

    With a caller token, swaps it at the identity provider (OAuth 2.0 Token
    Exchange, RFC 8693) for a token for the same user whose audience is
    TOKEN_EXCHANGE_AUDIENCE, signing in as TOKEN_EXCHANGE_CLIENT_ID. The
    remote never sees the caller's own token, so nothing it receives works
    anywhere else. Without a caller (tool listings, probes), gets the
    client's own token (client_credentials) and swaps that the same way: one
    client may serve several remotes, and its own token names all of them.

    TOKEN_EXCHANGE_AUDIENCE may be set per server (MCP_SERVERS `settings`),
    so one bridge can serve remotes with different audiences.

    Fails closed: a refused exchange or an answer without a token raises
    UserLoggedOutException; an unreachable endpoint or a server error raises
    TokenServiceUnavailableError. Neither falls back to the caller's token or
    a shared bearer.
    """

    def _token_url(self) -> str:
        from app import vars as app_vars

        if app_vars.TOKEN_EXCHANGE_URL:
            return app_vars.TOKEN_EXCHANGE_URL
        if not app_vars.AUTH_BASE_URL:
            return ""
        return (
            f"{app_vars.AUTH_BASE_URL.rstrip('/')}/realms/"
            f"{app_vars.KEYCLOAK_REALM}/protocol/openid-connect/token"
        )

    def retrieve_token(self, token: str) -> Dict[str, Any]:
        from app import vars as app_vars

        url = self._token_url()
        client_id = app_vars.TOKEN_EXCHANGE_CLIENT_ID
        client_secret = app_vars.TOKEN_EXCHANGE_CLIENT_SECRET
        audience = app_vars.per_server_str(
            "TOKEN_EXCHANGE_AUDIENCE", app_vars.TOKEN_EXCHANGE_AUDIENCE
        )
        if not (url and client_id and client_secret and audience):
            logger.error(
                "[TokenExchange] TOKEN_EXCHANGE_CLIENT_ID, _CLIENT_SECRET, "
                "_AUDIENCE and a token URL (TOKEN_EXCHANGE_URL or "
                "AUTH_BASE_URL) are required; refusing"
            )
            raise UserLoggedOutException("Token exchange is not configured")

        client = {"client_id": client_id, "client_secret": client_secret}
        subject_token = token or self._post(
            url, {"grant_type": "client_credentials", **client}
        )
        return {
            "success": True,
            "access_token": self._post(
                url,
                {
                    "grant_type": TOKEN_EXCHANGE_GRANT,
                    **client,
                    "subject_token": subject_token,
                    "subject_token_type": ACCESS_TOKEN_TYPE,
                    "requested_token_type": ACCESS_TOKEN_TYPE,
                    "audience": audience,
                },
            ),
            "token_type": "Bearer",
        }

    def _post(self, url: str, data: Dict[str, str]) -> str:
        """The access token the endpoint answers with, or fail closed."""
        from app import vars as app_vars

        try:
            response = requests.post(
                url,
                data=data,
                timeout=app_vars.TOKEN_EXCHANGE_TIMEOUT_SECONDS,
                verify=not app_vars.AUTH_ALLOW_UNSAFE_CERT,
            )
        except requests.RequestException as exc:
            logger.error(
                "[TokenExchange] Token endpoint unreachable: %s", type(exc).__name__
            )
            raise TokenServiceUnavailableError() from exc

        if response.status_code >= SERVER_ERROR_STATUS:
            logger.error(
                "[TokenExchange] Token endpoint failed with HTTP %d",
                response.status_code,
            )
            raise TokenServiceUnavailableError()
        if response.status_code != 200:
            logger.warning(
                "[TokenExchange] %s refused with HTTP %d",
                data["grant_type"],
                response.status_code,
            )
            raise UserLoggedOutException("Token exchange was refused")

        try:
            body = response.json()
        except ValueError:
            body = None
        access_token = body.get("access_token") if isinstance(body, dict) else None
        if not access_token:
            raise UserLoggedOutException("Token endpoint returned no access token")
        return access_token


class KeyCloakTokenRetriever(TokenRetriever):
    def __init__(self, provider_alias: Optional[str] = None):
        self.keycloak_base_url = AUTH_BASE_URL
        self.realm = KEYCLOAK_REALM
        self._provider_alias = provider_alias
        self.allow_unsafe_cert = AUTH_ALLOW_UNSAFE_CERT
        self.logger = logger

    @property
    def provider_alias(self) -> str:
        """The identity-provider alias, resolved per request unless pinned.

        Resolved at use rather than construction so a retriever built outside
        a request (or reused across servers) follows the current server.
        """
        if self._provider_alias is not None:
            return self._provider_alias
        return current_keycloak_provider_alias(KEYCLOAK_PROVIDER_ALIAS)

    @provider_alias.setter
    def provider_alias(self, value: Optional[str]) -> None:
        self._provider_alias = value

    def retrieve_token(self, keycloak_token: str) -> Dict[str, Any]:
        """
        Retrieve provider API token using Keycloak stored tokens
        """
        try:
            # If no provider alias configured, pass through the original Keycloak token
            if not self.provider_alias or self.provider_alias.strip() == "":
                self.logger.info(
                    "No KEYCLOAK_PROVIDER_ALIAS configured; passing through Keycloak token"
                )
                return {
                    "success": True,
                    "access_token": keycloak_token,
                    "token_type": "Bearer",
                }
            # Hosted: the provider's grants may be at INXM's OAuth broker.
            from app.oauth import ops_broker

            held = ops_broker.serves(self.provider_alias)
            if held:
                return ops_broker.access_token(self.provider_alias, keycloak_token)
            if held is None:
                return self._keycloak_while_broker_unknown(keycloak_token)
            return self._keycloak_token(keycloak_token)
        except (
            ProviderTokenExpiredError,
            ProviderNotConnectedError,
            TokenServiceUnavailableError,
        ):
            raise
        except Exception as e:
            self.logger.error(f"Token retrieval failed: {str(e)}")
            raise UserLoggedOutException(
                "Token retrieval failed, user probably logged out. Please log in again."
            )

    def _keycloak_while_broker_unknown(self, keycloak_token: str) -> Dict[str, Any]:
        """The alias at Keycloak while the broker's catalog can't be read.

        A Keycloak identity provider (Dropbox, say) must not depend on the
        broker, so Keycloak is asked first. Only when it holds no usable
        token may the alias be the broker's, and then it's "try again"
        (503), never "not connected" or a sign-out. An expired Keycloak
        link is Keycloak's own answer and stays one.
        """
        self.logger.info(
            "OAuth broker catalog unknown; trying %s at Keycloak", self.provider_alias
        )
        try:
            result = self._keycloak_token(keycloak_token)
        except ProviderTokenExpiredError:
            raise
        except Exception as exc:
            raise TokenServiceUnavailableError(
                "INXM's OAuth broker catalog is unavailable"
            ) from exc
        if not result.get("success"):
            raise TokenServiceUnavailableError(
                "INXM's OAuth broker catalog is unavailable"
            )
        return result

    def _keycloak_token(self, keycloak_token: str) -> Dict[str, Any]:
        """The provider token Keycloak stores for the caller, renewed if due."""
        provider_tokens = self._get_stored_provider_token(keycloak_token)
        if not provider_tokens:
            self.logger.info(
                f"Failed to retrieve {self.provider_alias} token from Keycloak"
            )
            return {
                "success": False,
                "error": f"Failed to retrieve {self.provider_alias} token from Keycloak",
            }
        self.logger.info(
            "[Keycloak] Stored provider access token: %s",
            token_fingerprint(provider_tokens.get("access_token")),
        )
        if LOG_TOKEN_VALUES:
            self.logger.warning(
                "LOG_TOKEN_VALUES is ignored because credentials must not be logged"
            )
        # Check if token needs refresh
        if self._token_needs_refresh(provider_tokens):
            try:
                provider_tokens = self._refresh_provider_token(
                    provider_tokens, keycloak_token
                )
            except Exception as exc:
                self.logger.warning(
                    "Renewing the %s token failed: %s", self.provider_alias, exc
                )
                usable = self._usable_after_failed_refresh(
                    provider_tokens, keycloak_token
                )
                if usable is None:
                    raise ProviderTokenExpiredError(self.provider_alias) from exc
                provider_tokens = usable
        self.logger.info(
            f"Successfully retrieved {self.provider_alias} token from Keycloak"
        )
        return {
            "success": True,
            "access_token": provider_tokens.get("access_token"),
            "token_type": provider_tokens.get("token_type", "Bearer"),
            "expires_in": provider_tokens.get("expires_in"),
        }

    def _extract_keycloak_token(self, headers: Dict[str, str]) -> str:
        """Extract Keycloak token from request headers"""
        # Try different header formats
        auth_header = headers.get("X-Auth-Request-Access-Token")

        if auth_header:
            if auth_header.startswith("Bearer "):
                return auth_header.split(" ")[1]
            return auth_header

        return None

    def _get_stored_provider_token(self, keycloak_token: str) -> Dict[str, Any]:
        """
        Retrieve stored provider token from Keycloak broker endpoint
        """
        url = f"{self.keycloak_base_url}/realms/{self.realm}/broker/{self.provider_alias}/token"
        headers = {
            "Authorization": f"Bearer {keycloak_token}",
            "Accept": "application/json",
        }
        response = requests.get(url, headers=headers, verify=not self.allow_unsafe_cert)
        self.logger.info(
            f"Requesting {self.provider_alias} token from Keycloak: {response.status_code}"
        )
        if response.status_code == 200:
            try:
                return response.json()
            except JSONDecodeError:
                text = response.text or ""
                parsed_token = dict(parse_qsl(text)) if text else {}
                if parsed_token:
                    self.logger.info(
                        f"Received form-encoded token response for {self.provider_alias}; converting to JSON."
                    )
                    # Normalize keys to align with JSON expectation
                    normalized = {
                        "access_token": parsed_token.get("access_token"),
                        "refresh_token": parsed_token.get("refresh_token"),
                        "token_type": parsed_token.get("token_type", "Bearer"),
                        "expires_in": parsed_token.get("expires_in"),
                        "scope": parsed_token.get("scope"),
                    }
                    return {k: v for k, v in normalized.items() if v is not None}
                self.logger.error(
                    "Unable to parse token response for %s",
                    self.provider_alias,
                )
                raise
        elif response.status_code == 401:
            self.logger.warning(
                "Unauthorized access to Keycloak broker endpoint - User may not have broker.read-token role"
            )
            raise UserLoggedOutException("User is logged out or unauthorized")
        else:
            self.logger.error(
                "Failed to retrieve provider token from %s: HTTP %s",
                url,
                response.status_code,
            )
            if response.status_code in (400, 404):
                # Keycloak knows the caller but holds no token for this
                # provider: the account was never linked.
                raise ProviderNotConnectedError(self.provider_alias)
            raise Exception(f"Failed to retrieve token: HTTP {response.status_code}")

    def _token_needs_refresh(self, token_data: Dict[str, Any]) -> bool:
        """Check if the access token needs to be refreshed"""
        access_token = token_data.get("access_token")
        refresh_token = token_data.get("refresh_token")

        if not access_token:
            return True

        try:
            payload = jwt.decode(
                access_token,
                options={"verify_signature": False, "verify_exp": False},
            )
        except (InvalidTokenError, DecodeError):
            self.logger.debug(
                "Access token appears opaque and no refresh token is available; assuming still valid."
            )
            return False
        except Exception as exc:  # pragma: no cover - defensive guard
            self.logger.error(f"Failed to decode access token: {str(exc)}")
            return bool(refresh_token)

        exp_timestamp = payload.get("exp")
        if exp_timestamp is None:
            return bool(refresh_token)

        try:
            exp_time = datetime.fromtimestamp(int(exp_timestamp))
        except (TypeError, ValueError):
            self.logger.debug(
                "Access token exp claim is not an int (%s); falling back to refresh token presence.",
                str(exp_timestamp),
            )
            return bool(refresh_token)

        return exp_time <= datetime.now() + timedelta(seconds=60)

    def _refresh_provider_token(
        self, token_data: Dict[str, Any], keycloak_token: str
    ) -> Dict[str, Any]:
        """Refresh provider token using appropriate strategy based on provider type"""
        refresh_token = token_data.get("refresh_token")
        if not refresh_token:
            self.logger.info(
                f"No refresh token available for {self.provider_alias}; re-fetching from broker"
            )
            return self._force_broker_refresh(keycloak_token)

        refresh_mode = KEYCLOAK_PROVIDER_REFRESH_MODE

        # For external OAuth2 identity providers (mode='broker'), refresh via broker endpoint
        # For OIDC providers registered as clients (mode='oidc'), use Keycloak's token endpoint
        if refresh_mode == "broker":
            self.logger.info(
                f"Refreshing {self.provider_alias} token via broker endpoint (mode=broker)"
            )
            return self._force_broker_refresh(keycloak_token)
        else:
            # Default OIDC mode: use Keycloak's token endpoint with provider alias as client_id
            self.logger.info(
                f"Refreshing {self.provider_alias} token via OIDC endpoint (mode=oidc)"
            )
            url = f"{self.keycloak_base_url}/realms/{self.realm}/protocol/openid-connect/token"
            payload = {
                "grant_type": "refresh_token",
                "client_id": self.provider_alias,
                "refresh_token": refresh_token,
            }
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            response = requests.post(
                url, data=payload, headers=headers, verify=not self.allow_unsafe_cert
            )
            self.logger.info(
                f"Refreshing {self.provider_alias} token: {response.status_code}"
            )
            if response.status_code == 200:
                refreshed_tokens = response.json()
                token_data.update(refreshed_tokens)
                return token_data
            else:
                if response.status_code == 401:
                    raise UserLoggedOutException("User is logged out or unauthorized")
                self.logger.error(
                    mask_token(
                        f"Failed to refresh token: {response.status_code} - {response.text}",
                        refresh_token,
                    )
                )
                raise UserLoggedOutException("Failed to refresh token")

    def _still_valid(self, token_data: Optional[Dict[str, Any]]) -> bool:
        """Whether the access token's `exp` is still ahead (by a few seconds)."""
        access_token = (token_data or {}).get("access_token")
        if not access_token:
            return False
        try:
            payload = jwt.decode(
                access_token, options={"verify_signature": False, "verify_exp": False}
            )
            return int(payload["exp"]) > datetime.now().timestamp() + 5
        except Exception:
            return False

    def _usable_after_failed_refresh(
        self, token_data: Dict[str, Any], keycloak_token: str
    ) -> Optional[Dict[str, Any]]:
        """A provider token that still works although our own refresh failed.

        The bridge refreshes a minute before `exp`, but Keycloak may renew a
        stored token itself once it has expired (KC 26.8 does for OIDC
        identity providers, e.g. linked Entra accounts). So: a token that is
        still valid is used as is, and an expired one is read from the broker
        once more, which returns the renewed token when Keycloak renewed it.
        """
        if self._still_valid(token_data):
            self.logger.info(
                "Using the stored %s token until it expires; renewing it failed",
                self.provider_alias,
            )
            return token_data
        reread = self._get_stored_provider_token(keycloak_token)
        if self._still_valid(reread):
            self.logger.info(
                "Keycloak renewed the expired %s token on read", self.provider_alias
            )
            return reread
        return None

    def force_token_refresh(self, keycloak_token: str) -> Dict[str, Any]:
        """Force a token refresh by re-requesting from Keycloak broker"""
        try:
            # When no provider alias is configured, just return the incoming token
            if not self.provider_alias:
                self.logger.info(
                    "No KEYCLOAK_PROVIDER_ALIAS configured; returning original Keycloak token on force refresh"
                )
                return {"success": True, "access_token": keycloak_token}
            # The OAuth broker refreshes its grants itself: ask it again.
            from app.oauth import ops_broker

            if ops_broker.serves(self.provider_alias):
                return ops_broker.access_token(self.provider_alias, keycloak_token)
            current_tokens = self._get_stored_provider_token(keycloak_token)
            if current_tokens and current_tokens.get("refresh_token"):
                new_token = self._refresh_provider_token(current_tokens, keycloak_token)
                # Never log the token dictionary: it holds access/refresh tokens.
                self.logger.info(
                    "[REFRESH]Forced refresh successful using refresh token",
                    extra={"token_metadata": _token_metadata(new_token)},
                )
                return {
                    "success": True,
                    "access_token": new_token.get("access_token"),
                }
            else:
                new_token = self._force_broker_refresh(keycloak_token)
                # Never log the token dictionary: it holds access/refresh tokens.
                self.logger.info(
                    "[BROKER]Forced refresh successful using broker",
                    extra={"token_metadata": _token_metadata(new_token)},
                )
                return {
                    "success": True,
                    "access_token": new_token.get("access_token"),
                }
        except Exception as e:
            self.logger.error(f"Force refresh failed: {str(e)}")
            return {"success": False, "error": "Force refresh failed"}

    def _force_broker_refresh(self, keycloak_token: str) -> Dict[str, Any]:
        """Force a fresh token retrieval from the broker"""
        url = f"{self.keycloak_base_url}/realms/{self.realm}/broker/{self.provider_alias}/token"
        headers = {
            "Authorization": f"Bearer {keycloak_token}",
            "Accept": "application/json",
            "Cache-Control": "no-cache",
        }
        response = requests.get(url, headers=headers, verify=not self.allow_unsafe_cert)
        self.logger.info(
            f"Force refreshing {self.provider_alias} token from Keycloak: {response.status_code}"
        )
        if response.status_code == 200:
            return response.json()
        else:
            self.logger.error(
                mask_token(
                    f"Failed to force broker refresh: {response.status_code} - {response.text}",
                    keycloak_token,
                )
            )
            raise Exception("Failed to force broker refresh")
