"""Shared access to the FINRA Query API: credential, token, requests and paging.

The FINRA API terms require an API credential. The "Public" type is free for an
individual and permits only non-commercial use. The server also answers without a
credential, but the terms do not permit that, so these collectors do not do it.

The group name "otcMarket" is misleading. Its datasets also contain exchange-listed
securities.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date

import httpx
from sqlalchemy.orm import Session

from ..config import Settings
from .base import BaseCollector

TOKEN_URL = "https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token"
API_URL = "https://api.finra.org"
PAGE_SIZE = 5000  # the API maximum for one synchronous request


class FinraCollector(BaseCollector):
    """Base class for a collector that reads one Query API dataset."""

    rate_limit_calls = 60
    rate_limit_period = 60
    retry_delay = 2.0

    def __init__(
        self, session: Session, config: Settings, *, client_id: str, client_secret: str
    ):
        super().__init__(session, config)
        self._credential = (client_id, client_secret)

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[httpx.AsyncClient]:
        """Give a client that has a token. Raise before any request without a credential."""
        if not all(self._credential):
            raise ValueError("the FINRA API client ID or client secret is not set")
        async with httpx.AsyncClient(timeout=60.0) as client:
            token = await self._request(
                client, "POST", TOKEN_URL,
                params={"grant_type": "client_credentials"}, auth=self._credential,
            )
            client.headers["Authorization"] = f"Bearer {token.json()['access_token']}"
            client.headers["Accept"] = "application/json"
            yield client

    async def _request(
        self, client: httpx.AsyncClient, method: str, url: str, **kwargs
    ) -> httpx.Response:
        async def send() -> httpx.Response:
            response = await client.request(method, url, **kwargs)
            response.raise_for_status()
            return response

        return await self._retry_with_backoff(send)

    async def _fetch_date(
        self,
        client: httpx.AsyncClient,
        dataset: str,
        date_field: str,
        day: date,
        key_fields: list[str],
    ) -> list[dict]:
        """All rows of one date, or an empty list if FINRA has none.

        ``key_fields`` identify a row. They also give the pages a stable order. Raise if
        the pages do not make a complete set.
        """
        rows: list[dict] = []
        while True:
            response = await self._request(
                client, "POST", f"{API_URL}/data/{dataset}",
                json={
                    "limit": PAGE_SIZE,
                    "offset": len(rows),
                    "sortFields": key_fields,
                    "compareFilters": [{
                        "compareType": "EQUAL",
                        "fieldName": date_field,
                        "fieldValue": day.isoformat(),
                    }],
                },
            )
            # An empty result can be a 204 without a body.
            page = response.json() if response.content else []
            total = int(response.headers.get("record-total", 0))
            rows.extend(page)
            if not page or len(rows) >= total:
                break

        keys = {
            tuple(row[field] for field in key_fields)
            for row in rows
            if row[date_field] == day.isoformat()
        }
        if not len(keys) == len(rows) == total:
            raise ValueError(
                f"incomplete period {day}: {len(keys)} different rows in "
                f"{len(rows)} rows, FINRA reports {total}"
            )
        return rows
