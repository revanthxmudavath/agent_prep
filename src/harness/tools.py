from collections.abc import Callable
from dataclasses import dataclass
from typing import Any 

from pydantic import BaseModel, Field, ConfigDict 

class BrandProfileArguments(BaseModel):
    # enforce strict Pydantic validation: reject unknown fields and require declared types
    model_config = ConfigDict(extra="forbid", strict=True)

    brand: str = Field(min_length=1)        

class CampaignMetricsArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    campaign_id: str = Field(min_length=1)

class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def get_brand_profile(brand: str ) -> dict[str, Any]:
    return {
        "brand": brand,
        "category": "sportswear",
    }

def get_campaign_metrics(campaign_id: str) -> dict[str, Any]:
    return {
        "campaign_id": campaign_id,
        "impressions": 10000,
        "clicks": 500,
    }

def always_fails() -> dict[str, Any]:
    raise RuntimeError("This tool always fails.")

@dataclass(frozen=True) #  frozen is true, fields may not be assigned to after instance creation.
class ToolDefinition:
    arguments_model: type[BaseModel]
    function: Callable[..., dict[str, Any]] # Callable that takes any number of arguments and returns a dictionary with string keys and values of any type.

TOOL_DEFINITIONS: dict[str, ToolDefinition] = {
    "get_brand_profile": ToolDefinition(
        arguments_model=BrandProfileArguments,
        function=get_brand_profile,
    ),
    "get_campaign_metrics": ToolDefinition(
        arguments_model=CampaignMetricsArguments,
        function=get_campaign_metrics,
    ),
    "always_fails": ToolDefinition(
        arguments_model=NoArguments,
        function=always_fails,
    ),
}