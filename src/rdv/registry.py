"""Embodiment registry: one YAML file per robot (joint names, limits, units, frames)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ALLOWED_UNITS = {"rad", "deg", "m", "mm", "px", "norm", "unitless"}
DEFAULT_DIR = Path(__file__).parent / "registry"


class RegistryError(ValueError):
    pass


def normalise_name(name: str) -> str:
    """'Shoulder-Pan.pos' -> 'shoulder_pan' (strip LeRobot suffixes/prefixes, unify separators)."""
    n = name.strip().lower()
    n = re.sub(r"\.(pos|vel|torque)$", "", n)
    n = re.sub(r"[\s\-]+", "_", n)
    n = re.sub(r"^(main|follower|leader)_", "", n)
    return n


@dataclass(frozen=True)
class Joint:
    name: str
    unit: str
    min: float
    max: float


@dataclass
class Embodiment:
    name: str
    joints: list[Joint]
    aliases: list[str] = field(default_factory=list)
    fps: float | None = None
    frames: dict[str, str] = field(default_factory=dict)
    description: str = ""
    source_path: str = ""

    @property
    def dof(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]


def _parse(path: Path) -> Embodiment:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "name" not in data or not data.get("joints"):
        raise RegistryError(f"{path.name}: needs 'name' and a non-empty 'joints' list")
    joints = []
    for i, j in enumerate(data["joints"]):
        for key in ("name", "unit", "min", "max"):
            if key not in j:
                raise RegistryError(f"{path.name}: joint #{i} missing '{key}'")
        if j["unit"] not in ALLOWED_UNITS:
            raise RegistryError(f"{path.name}: joint '{j['name']}' has unknown unit '{j['unit']}'")
        if not float(j["min"]) < float(j["max"]):
            raise RegistryError(f"{path.name}: joint '{j['name']}' needs min < max")
        joints.append(Joint(j["name"], j["unit"], float(j["min"]), float(j["max"])))
    names = [normalise_name(j.name) for j in joints]
    if len(set(names)) != len(names):
        raise RegistryError(f"{path.name}: duplicate joint names")
    return Embodiment(
        name=data["name"], joints=joints, aliases=list(data.get("aliases", [])),
        fps=data.get("fps"), frames=dict(data.get("frames", {})),
        description=data.get("description", ""), source_path=str(path),
    )


class Registry:
    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory else DEFAULT_DIR
        self.embodiments: dict[str, Embodiment] = {}
        for p in sorted(self.directory.glob("*.yaml")):
            e = _parse(p)
            self.embodiments[normalise_name(e.name)] = e
        self._alias = {normalise_name(a): e for e in self.embodiments.values() for a in e.aliases}

    def get(self, key: str | None) -> Embodiment | None:
        if not key:
            return None
        k = normalise_name(key)
        return self.embodiments.get(k) or self._alias.get(k)

    def names(self) -> list[str]:
        return sorted(e.name for e in self.embodiments.values())
