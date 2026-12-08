"""Request and response bodies for the prediction API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Rate = Field(ge=0.0, le=1.0)


class TripInput(BaseModel):
    """One scheduled departure at one timepoint, with the recent late rates for it.

    Every field is known before the trip runs: the schedule fields come from the timetable,
    and the late rates are computed each morning from earlier service days only.
    """

    model_config = ConfigDict(extra="forbid")

    route_id: str = Field(min_length=1, examples=["238"])
    stop_id: str = Field(min_length=1, examples=["41031"])
    scheduled: datetime = Field(
        examples=["2026-09-15T19:42:00"],
        description="Scheduled departure at this timepoint. Without a UTC offset it is read as "
                    "Boston local time; with one it is converted to Boston time. The model's hour "
                    "and day_of_week come from it, as in training.")
    point_type: Literal["Startpoint", "Midpoint", "Endpoint"]
    direction_id: Literal["Inbound", "Outbound"]
    standard_type: Literal["Headway", "Schedule"]
    time_point_order: float | None = Field(
        default=None, ge=1, description="Timepoint position on the trip; blank uses the training median.")

    rate_network_7d: float = Rate
    rate_network_14d: float = Rate
    rate_network_28d: float = Rate
    rate_network_56d: float = Rate
    rate_route_7d: float = Rate
    rate_route_14d: float = Rate
    rate_route_28d: float = Rate
    rate_route_56d: float = Rate
    rate_stop_7d: float = Rate
    rate_stop_14d: float = Rate
    rate_stop_28d: float = Rate
    rate_stop_56d: float = Rate
    rate_slot_7d: float = Rate
    rate_slot_14d: float = Rate
    rate_slot_28d: float = Rate
    rate_slot_56d: float = Rate


class Prediction(BaseModel):
    probability_late: float = Field(description="Chance the departure is more than 3 minutes late.")
    late: bool = Field(description="probability_late is at or above the threshold.")
    threshold: float
    unseen: list[str] = Field(description="Inputs the model never saw in training (scored as 'unknown').")
    model_version: str


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_version: str | None
