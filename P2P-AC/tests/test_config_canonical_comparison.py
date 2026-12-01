"""Regression tests for configuration comparison.

The Isaac Sim smoke test on Arrhenius exposed
a false mismatch caused by dictionary key ordering.
"""

import json

from p2pac.config import diff_configs


def test_isaac_launcher_dictionary_order():

    child = {
        "app_launcher": {
            "headless": True,
            "livestream": -1,
            "enable_cameras": False,
            "xr": False,
            "device": "cuda:0",
            "cpu": False,
            "verbose": False,
            "info": False,
            "experience": "",
            "rendering_mode": None,
            "kit_args": "",
            "anim_recording_enabled": False,
            "anim_recording_start_time": 0,
            "anim_recording_stop_time": 10,
        }
    }

    parent = json.loads(
        json.dumps(child, sort_keys=True)
    )

    assert parent == child

    assert (
        json.dumps(parent)
        != json.dumps(child)
    )

    assert diff_configs(parent, child) == {}


def test_nested_dictionary_order():

    old = {
        "settings": {
            "outer": {
                "a": 1,
                "b": 2,
            },
            "other": 3,
        }
    }

    new = {
        "settings": {
            "other": 3,
            "outer": {
                "b": 2,
                "a": 1,
            },
        }
    }

    assert diff_configs(old, new) == {}


def test_real_launcher_difference_detected():

    old = {
        "app_launcher": {
            "headless": True,
            "device": "cuda:0",
        }
    }

    new = {
        "app_launcher": {
            "device": "cuda:1",
            "headless": True,
        }
    }

    assert diff_configs(old, new) == {
        "app_launcher": (
            old["app_launcher"],
            new["app_launcher"],
        )
    }


def test_scientific_parameter_difference_detected():

    old = {
        "kappa0": 1.0,
        "seed": 0,
    }

    new = {
        "kappa0": 10.0,
        "seed": 1,
    }

    assert diff_configs(old, new) == {
        "kappa0": (1.0, 10.0),
        "seed": (0, 1),
    }


def test_list_order_remains_significant():

    old = {
        "net_arch": [128, 256]
    }

    new = {
        "net_arch": [256, 128]
    }

    assert "net_arch" in diff_configs(old, new)


def test_json_round_trip_and_ignored_fields():

    old = {
        "net_arch": (256, 256),
        "stop_file": "/old/STOP",
        "total_steps": 1_000_000,
    }

    new = {
        "net_arch": [256, 256],
        "stop_file": "/new/STOP",
        "total_steps": 5_000_000,
    }

    assert diff_configs(
        old,
        new,
        ignore={
            "stop_file",
            "total_steps",
        },
    ) == {}
