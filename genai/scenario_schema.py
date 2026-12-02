import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ScenarioProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["ready", "clarify", "unsupported"]
    message: str
    ambulance_departure: float | None
    ambulance_count: int | None
    route: str | None
    traffic_profile: str | None
    use_gui: bool


class ValidatedScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ambulance_departure: float = Field(ge=30, le=330)
    ambulance_count: Literal[1]
    route: Literal["north_to_south"]
    traffic_profile: Literal["existing"]
    use_gui: bool


def validate_proposal(proposal):
    if proposal.status != "ready":
        raise ValueError(proposal.message)

    departure = proposal.ambulance_departure

    if departure is None or not math.isfinite(departure):
        raise ValueError("A finite departure time is required.")

    return ValidatedScenario(
        ambulance_departure=departure,
        ambulance_count=proposal.ambulance_count,
        route=proposal.route,
        traffic_profile=proposal.traffic_profile,
        use_gui=proposal.use_gui,
    )
