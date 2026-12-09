"""Backend-independent request schemas for the Jev HTTP API."""

from typing import Any

from pydantic import BaseModel, Field


class ChoiceRequest(BaseModel):
    state: Any
    question: str
    options: list[str] = Field(min_length=2, max_length=255)
    temperature: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    cache_salt: str | None = None
    use_prefix_cache: bool = True
    priority: int = 0


class BatchChoiceRequest(BaseModel):
    requests: list[ChoiceRequest] = Field(min_length=1, max_length=64)


class SystemOneRequest(BaseModel):
    state: Any
    questions: dict[str, dict[str, Any]]
    model: str | None = None
    cache_salt: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        pattern=r"\S",
        strict=True,
        description="Shared prefix-cache namespace for requests from a trusted caller.",
    )
    # Clef takes media beside the state, as its model card documents.
    images: list[Any] | None = None
    videos: list[Any] | None = None
    # JevAny preserves its training wire format: [{type: "image", uri: "..."}].
    media: list[Any] | None = None
    # Field presence matters even for empty or null H2O extensions.
    attention_mode: str | None = None
    kwargs: dict[str, Any] | None = None
    assets: dict[str, Any] | None = None

    def reject_h2o_fields(self):
        fields = self.model_fields_set & {"attention_mode", "kwargs", "assets"}
        if fields:
            names = ", ".join(sorted(fields))
            raise ValueError(f"{names} supported only by H2O-Lightning")

    def h2o_mode(self):
        if self.cache_salt is not None:
            raise ValueError("H2O-Lightning does not support cache_salt")
        if self.videos:
            raise ValueError("H2O-Lightning does not support top-level videos")
        if self.media:
            raise ValueError("top-level media is supported only by JevAny")
        if self.kwargs is None and "kwargs" in self.model_fields_set:
            raise ValueError("H2O-Lightning kwargs must be an object")
        kwargs = self.kwargs or {}
        if kwargs.keys() - {"attention_mode"}:
            raise ValueError("H2O-Lightning kwargs accepts only attention_mode")
        mode = kwargs.get("attention_mode")
        if "attention_mode" in self.model_fields_set:
            if "attention_mode" in kwargs and self.attention_mode != mode:
                raise ValueError(
                    "conflicting attention_mode at top level and in kwargs"
                )
            mode = self.attention_mode
        if mode is None:
            return "bidirectional"
        if isinstance(mode, str):
            mode = mode.strip().lower()
            if mode in ("bidirectional", "two-way", "two_way", "twoway"):
                return "bidirectional"
            if mode in ("causal", "one-way", "one_way", "oneway"):
                return "causal"
        raise ValueError("invalid H2O-Lightning attention_mode")
