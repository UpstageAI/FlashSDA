# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Knob lookup.  Every knob is an environment variable named FLASHSDA_<NAME>."""

import os


def env_str(name: str, default: str) -> str:
    val = os.environ.get(f"FLASHSDA_{name}")
    return default if val is None or val == "" else val


def env_int(name: str, default: int) -> int:
    try:
        return int(env_str(name, str(default)))
    except ValueError:
        return default
