"""HuggingFace Hub integration service.

Fetches model metadata, config, and model cards from the HuggingFace Hub API.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from huggingface_hub import HfApi, ModelCard, hf_hub_download
from huggingface_hub.utils import (
    EntryNotFoundError,
    GatedRepoError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from ..config import settings
from ..models.schemas import ModelMetadata
from ..utils import cache, get_logger

logger = get_logger("services.huggingface")


class HuggingFaceService:
    """Service for interacting with the HuggingFace Hub."""

    def __init__(self):
        self.api = HfApi(token=settings.hf_token or None)

    async def get_model_metadata(self, repo_id: str, token: str | None = None) -> ModelMetadata:
        """Fetch model metadata from HuggingFace Hub."""
        cache_key = f"metadata:{repo_id}"
        cached = cache.get(cache_key)
        if cached:
            logger.info(f"Cache hit for metadata: {repo_id}")
            return cached

        logger.info(f"Fetching metadata for: {repo_id}")
        try:
            info = self.api.model_info(repo_id, securityStatus=False, token=token or settings.hf_token or None)
        except GatedRepoError:
            raise PermissionError(
                f"Access to gated model {repo_id} is restricted. Please request access at https://huggingface.co/{repo_id} and make sure you are logged in."
            )
        except RepositoryNotFoundError:
            raise ValueError(f"Model not found: {repo_id}")

        # Extract languages from tags
        languages = []
        if info.card_data and hasattr(info.card_data, "language"):
            lang = info.card_data.language
            if isinstance(lang, list):
                languages = lang
            elif isinstance(lang, str):
                languages = [lang]

        # Extract datasets
        datasets = []
        if info.card_data and hasattr(info.card_data, "datasets"):
            ds = info.card_data.datasets
            if isinstance(ds, list):
                datasets = ds

        # Extract base model
        base_model = None
        if info.card_data and hasattr(info.card_data, "base_model"):
            bm = info.card_data.base_model
            if isinstance(bm, str):
                base_model = bm
            elif isinstance(bm, list) and bm:
                base_model = bm[0]

        # Extract safetensors params
        safetensors_params = None
        if info.safetensors:
            safetensors_params = {
                "total": info.safetensors.total,
                "parameters": {
                    k: v for k, v in (info.safetensors.parameters or {}).items()
                },
            }

        # Determine model size from safetensors or tags
        model_size = None
        if safetensors_params and safetensors_params.get("total"):
            total = safetensors_params["total"]
            if total > 1e12:
                model_size = f"{total / 1e12:.1f}T"
            elif total > 1e9:
                model_size = f"{total / 1e9:.1f}B"
            elif total > 1e6:
                model_size = f"{total / 1e6:.1f}M"
            else:
                model_size = f"{total / 1e3:.1f}K"

        metadata = ModelMetadata(
            repo_id=repo_id,
            model_name=repo_id.split("/")[-1] if "/" in repo_id else repo_id,
            author=repo_id.split("/")[0] if "/" in repo_id else "",
            pipeline_tag=info.pipeline_tag,
            tags=info.tags or [],
            library_name=info.library_name,
            license=info.card_data.license if info.card_data and hasattr(info.card_data, "license") else None,
            downloads=info.downloads or 0,
            likes=info.likes or 0,
            created_at=info.created_at.isoformat() if info.created_at else None,
            last_modified=info.last_modified.isoformat() if info.last_modified else None,
            languages=languages,
            datasets=datasets,
            base_model=base_model,
            model_size=model_size,
            safetensors_params=safetensors_params,
        )

        cache.set(cache_key, metadata)
        return metadata

    async def get_model_config(self, repo_id: str, token: str | None = None) -> dict[str, Any]:
        """Download and parse config.json for a model."""
        cache_key = f"config:{repo_id}"
        cached = cache.get(cache_key)
        if cached:
            logger.info(f"Cache hit for config: {repo_id}")
            return cached

        logger.info(f"Downloading config for: {repo_id}")
        try:
            config_path = hf_hub_download(
                repo_id=repo_id,
                filename="config.json",
                token=token or settings.hf_token or None,
            )
        except EntryNotFoundError:
            # Try alternative config locations
            for alt_name in ["model_index.json", "preprocessor_config.json"]:
                try:
                    config_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=alt_name,
                        token=token or settings.hf_token or None,
                    )
                    break
                except (EntryNotFoundError, Exception):
                    continue
            else:
                raise FileNotFoundError(
                    f"No config file found for {repo_id}"
                )
        except GatedRepoError:
            raise PermissionError(
                f"Access to gated model {repo_id} is restricted. Request access at https://huggingface.co/{repo_id}"
            )
        except RepositoryNotFoundError:
            raise ValueError(f"Model not found: {repo_id}")

        with open(config_path, "r") as f:
            config = json.load(f)

        # Merge classification or sub-folder config if the root config is too small
        if config.get("model_type") == "tabfm" or len(config) < 5:
            for sub_path in ["classification/config.json", "regression/config.json", "model/config.json"]:
                try:
                    sub_config_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=sub_path,
                        token=token or settings.hf_token or None,
                    )
                    with open(sub_config_path, "r") as f:
                        sub_config = json.load(f)
                    config.update(sub_config)
                    logger.info(f"Successfully merged sub-config: {sub_path}")
                    break
                except Exception:
                    continue

        cache.set(cache_key, config)
        return config

    async def get_model_card(self, repo_id: str, token: str | None = None) -> Optional[str]:
        """Fetch model card content (README.md)."""
        cache_key = f"card:{repo_id}"
        cached = cache.get(cache_key)
        if cached:
            return cached

        try:
            card = ModelCard.load(repo_id, token=token or settings.hf_token or None)
            content = card.text
            cache.set(cache_key, content)
            return content
        except Exception as e:
            logger.warning(f"Could not load model card for {repo_id}: {e}")
            return None

    async def get_tokenizer_config(self, repo_id: str, token: str | None = None) -> Optional[dict[str, Any]]:
        """Download tokenizer_config.json if available."""
        cache_key = f"tokenizer:{repo_id}"
        cached = cache.get(cache_key)
        if cached:
            return cached

        try:
            path = hf_hub_download(
                repo_id=repo_id,
                filename="tokenizer_config.json",
                token=token or settings.hf_token or None,
            )
            with open(path, "r") as f:
                config = json.load(f)
            cache.set(cache_key, config)
            return config
        except Exception:
            return None


# Global service instance
hf_service = HuggingFaceService()
