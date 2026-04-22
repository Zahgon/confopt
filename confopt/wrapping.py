from typing import Union
from pydantic import BaseModel, field_validator, ValidationInfo, ConfigDict
import numpy as np


class IntRange(BaseModel):
    """Range of integer values for hyperparameter optimization."""

    min_value: int
    max_value: int
    log_scale: bool = False  # Whether to sample on a logarithmic scale

    @field_validator("max_value")
    def max_gt_min(cls, v, info: ValidationInfo):
        pass

    @field_validator("log_scale")
    def log_scale_positive_values(cls, v, info: ValidationInfo):
        pass


class FloatRange(BaseModel):
    """Range of float values for hyperparameter optimization."""

    min_value: float
    max_value: float
    log_scale: bool = False  # Whether to sample on a logarithmic scale

    @field_validator("max_value")
    def max_gt_min(cls, v, info: ValidationInfo):
        pass


class CategoricalRange(BaseModel):
    """Categorical values for hyperparameter optimization."""

    choices: list[Union[str, int, float, bool]]

    @field_validator("choices")
    def non_empty_choices(cls, v):
        pass


ParameterRange = Union[IntRange, FloatRange, CategoricalRange]


class ConformalBounds(BaseModel):
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray

    model_config = ConfigDict(arbitrary_types_allowed=True)
