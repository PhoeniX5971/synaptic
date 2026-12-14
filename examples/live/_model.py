"""Builds the model the live examples talk to, from environment variables."""

import os
import sys

from synaptic import Model, Provider


def build_model(**options) -> Model:
    """SYNAPTIC_PROVIDER, SYNAPTIC_MODEL, SYNAPTIC_API_KEY and optional SYNAPTIC_BASE_URL."""
    name = os.environ.get("SYNAPTIC_MODEL")
    if not name:
        sys.exit("Set SYNAPTIC_MODEL (and SYNAPTIC_PROVIDER, SYNAPTIC_API_KEY) first; see README.md")
    return Model(
        provider=Provider(os.environ.get("SYNAPTIC_PROVIDER", "openai")),
        model=name,
        api_key=os.environ.get("SYNAPTIC_API_KEY", ""),
        base_url=os.environ.get("SYNAPTIC_BASE_URL"),
        **options,
    )
