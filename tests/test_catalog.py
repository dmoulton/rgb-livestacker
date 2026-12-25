"""The "about this object" list."""

import pytest

from livestacker.catalog import OBJECTS, about, find


@pytest.mark.parametrize("name,number", [
    ("M45", "M45"), ("m 45", "M45"), ("Messier 45", "M45"), ("Pleiades", "M45"),
    ("The Seven Sisters", "M45"), ("NGC1976", "M42"), ("M42 panel 1", "M42"),
    ("IC 434-2", "IC 434"), ("Horsehead Nebula", "IC 434"), ("sh2-88", "Sh2-88"),
    ("Sh 2-155", "Sh2-155"), ("ngc 7293", "NGC 7293"), ("NGC 6995", "NGC 6992"),
    ("Bode's Galaxy", "M81"), ("Elephant’s Trunk", "IC 1396"),
])
def test_names_people_and_cameras_use(name, number):
    assert find(name)[0] == number


@pytest.mark.parametrize("name", ["", "Coathanger", "Moon", "20s test", "M200",
                                  "NGC 12345", "Ringing in the new year"])
def test_unknown_names_show_nothing(name):
    assert about(name) is None


def test_what_the_page_is_given():
    assert about("M31") == {"title": "Andromeda Galaxy",
                            "detail": "M31 · Spiral galaxy in Andromeda",
                            "years": "2.5 million"}
    assert about("M15") == {"title": "M15", "detail": "Globular cluster in Pegasus",
                            "years": "33,000"}


def test_the_list_is_sound():
    numbers = [o[0] for o in OBJECTS]
    assert len(numbers) == len(set(numbers))
    assert {f"M{n}" for n in range(1, 111)} <= set(numbers)
    for number, kind, constellation, light_years, _ in OBJECTS:
        assert kind and constellation and 100 < light_years < 2e8, number
        assert find(number)[0] == number
