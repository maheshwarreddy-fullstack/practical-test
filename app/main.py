from __future__ import annotations

# Standard-library imports and typing definitions.
import asyncio
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Application configuration and shared HTTP client settings.
APP_PORT = int(os.getenv("PORT", "4000"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "12"))


class DiscoveryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("query must not be empty")
        return value


class SearchParameters(BaseModel):
    audience: str = ""
    interests: list[str] = Field(default_factory=list)
    city: str | None = None
    state: str | None = None
    country: str | None = None
    keywords: list[str] = Field(default_factory=list)


class ContactInfo(BaseModel):
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    whatsapp_links: list[str] = Field(default_factory=list)


class Prospect(BaseModel):
    name: str | None = None
    title: str | None = None
    profile_url: str
    platform: str
    location: str | None = None
    description: str | None = None
    contact: ContactInfo = Field(default_factory=ContactInfo)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class DiscoveryResponse(BaseModel):
    query: str
    parsed_query: SearchParameters
    prospects: list[Prospect]
    sources: list[str]
    warnings: list[str] = Field(default_factory=list)


@dataclass
class RawResult:
    title: str
    url: str
    snippet: str = ""
    platform: str = "Google"
    name: str | None = None
    location: str | None = None
    contact: ContactInfo = field(default_factory=ContactInfo)


class DiscoveryAdapter(ABC):
    platform: ClassVar[str]

    @abstractmethod
    async def search(self, params: SearchParameters) -> list[RawResult]:
        raise NotImplementedError


# Query parsing uses an LLM when configured and a safe deterministic fallback otherwise.
async def parse_query(query: str) -> SearchParameters:
    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        try:
            return await parse_with_openai(query)
        except Exception:
            logger.exception("LLM query parsing failed; using fallback")

    return fallback_parse_query(query)


async def parse_with_openai(query: str) -> SearchParameters:
    system_prompt = (
        "Extract prospect-search fields from the user's query. Return JSON only with "
        "audience:string, interests:string[], city:string|null, state:string|null, "
        "country:string|null, keywords:string[]. Do not invent values."
    )
    payload = {
        "model": OPENAI_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    }
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return SearchParameters.model_validate(json.loads(content))


CITY_STATE_COUNTRY = {
    "washington dc": ("Washington", "District of Columbia", "United States"),
    "new york": ("New York", "New York", "United States"),
    "san francisco": ("San Francisco", "California", "United States"),
    "london": ("London", None, "United Kingdom"),
    "toronto": ("Toronto", "Ontario", "Canada"),
}


def fallback_parse_query(query: str) -> SearchParameters:
    normalized = query.strip()
    lowered = normalized.lower()
    city = state = country = None

    for key, values in CITY_STATE_COUNTRY.items():
        if key in lowered:
            city, state, country = values
            break

    if " in " in lowered:
        parts = re.split(r"\s+in\s+", normalized, maxsplit=1, flags=re.I)
        audience = parts[0].strip()
    else:
        audience = normalized

    interests = [audience]
    keywords = [word for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]+
