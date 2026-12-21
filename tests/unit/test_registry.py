import pytest
from pydantic import BaseModel

from evalkit.core.registry import Registry, StageSpec


class Params(BaseModel):
    size: int = 1


def make_registry() -> Registry:
    reg: Registry = Registry("widget")

    @reg.register("box", Params)
    def box(params: Params, **deps):
        """A box widget."""
        return ("box", params.size, deps)

    return reg


def test_create_passes_validated_params_and_deps():
    reg = make_registry()
    assert reg.create({"impl": "box", "size": 3}, cache="c") == ("box", 3, {"cache": "c"})


def test_unknown_params_are_rejected():
    with pytest.raises(ValueError, match="unknown params"):
        make_registry().create(StageSpec(impl="box", colour="red"))


def test_unknown_impl_lists_available_names():
    with pytest.raises(KeyError, match="box"):
        make_registry().create({"impl": "nope"})


def test_duplicate_registration_fails():
    reg = make_registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.register("box")(lambda p: None)


def test_describe_returns_first_docstring_line():
    assert make_registry().describe("box") == "A box widget."
