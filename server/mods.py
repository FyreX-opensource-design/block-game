"""Load Python mods that add behavior the JSON/Lua assets cannot.

Drop a folder in ``mods/`` with ``mod.json`` and a Python entry file. The game
calls ``load(mod)`` once at startup. Use ``mod.on`` for events and
``mod.command`` for chat commands. See ``docs/MODDING.md``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import traceback
from pathlib import Path

log = logging.getLogger("mods")

ROOT = Path(__file__).resolve().parents[1]
MODS_DIR = ROOT / "mods"
_ID = __import__("re").compile(r"[a-z0-9_]+")

HOOKS = (
    "startup",
    "tick",
    "block_set",
    "item_use",
    "chat",
    "player_join",
    "player_leave",
    "command",
)


class Event:
    def __init__(self, name, **fields):
        self.name = str(name)
        self.cancelled = False
        for key, value in fields.items():
            setattr(self, key, value)

    def cancel(self):
        self.cancelled = True


class ModAPI:
    """Passed to a mod's ``load(mod)`` function."""

    def __init__(self, loader, mod_id, folder, name):
        self._loader = loader
        self.id = mod_id
        self.folder = Path(folder)
        self.name = name

    @property
    def game(self):
        return self._loader.game

    @property
    def server(self):
        return self._loader.server

    @property
    def world(self):
        if self._loader.world is not None:
            return self._loader.world
        game = self._loader.game
        if game is not None:
            return getattr(game, "world", None)
        server = self._loader.server
        if server is not None:
            return getattr(server, "world", None)
        return None

    def on(self, hook):
        name = str(hook or "").strip().lower()
        if not name:
            raise ValueError(f"{self.id}: hook name is empty")

        def decorator(fn):
            self._loader.add_hook(name, fn, self.id)
            return fn

        return decorator

    def command(self, name, description="", usage=""):
        cmd = str(name or "").lower().lstrip("/")

        def decorator(fn):
            self._loader.add_command(cmd, fn, description, usage or f"/{cmd}", self.id)
            return fn

        return decorator

    def add_recipe(self, mapping, source=None):
        from server.recipes import recipe_from_mapping
        import server.recipes as recipes_mod

        recipe = recipe_from_mapping(mapping, source or f"mod:{self.id}")
        existing = [r for r in recipes_mod.RECIPES if r.id != recipe.id]
        recipes_mod.RECIPES = tuple(existing) + (recipe,)
        return recipe

    def log(self, message):
        log.info("[%s] %s", self.id, message)


class ModLoader:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else MODS_DIR
        self.game = None
        self.server = None
        self.world = None
        self.mods = []
        self._hooks = {}
        self._commands = []
        self._bound_handlers = set()
        self._started = False

    def add_hook(self, name, fn, mod_id):
        self._hooks.setdefault(name, []).append((mod_id, fn))

    def add_command(self, name, fn, description, usage, mod_id):
        self._commands.append((name, fn, description, usage, mod_id))

    def discover_and_load(self):
        if not self.root.is_dir():
            return
        for folder in sorted(p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            meta_path = folder / "mod.json"
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log.error("mod %s: %s", folder.name, exc)
                continue
            mod_id = str(meta.get("id") or folder.name)
            if _ID.fullmatch(mod_id) is None:
                log.error("mod %s: id must be a lowercase name", folder.name)
                continue
            if meta.get("enabled", True) is False:
                continue
            entry = str(meta.get("entry") or "main.py")
            path = folder / entry
            if not path.is_file():
                log.error("mod %s: missing %s", mod_id, entry)
                continue
            api = ModAPI(self, mod_id, folder, str(meta.get("name") or mod_id))
            try:
                spec = importlib.util.spec_from_file_location(f"blockgame_mod_{mod_id}", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                load = getattr(module, "load", None)
                if callable(load):
                    load(api)
            except Exception:
                log.error("mod %s failed to load:\n%s", mod_id, traceback.format_exc())
                continue
            self.mods.append(api)
            log.info("loaded mod %s", mod_id)

    def bind(self, game=None, server=None, world=None, commands=None):
        if game is not None:
            self.game = game
        if server is not None:
            self.server = server
        if world is not None:
            self.world = world
        if commands is not None:
            for name, fn, description, usage, mod_id in self._commands:
                key = (id(commands), name)
                if key in self._bound_handlers:
                    continue
                commands.register(name, fn, description=description, usage=usage)
                self._bound_handlers.add(key)
        if not self._started and self.mods:
            self._started = True
            fire("startup", game=self.game, server=self.server, world=self.world)

    def fire(self, name, **fields):
        handlers = self._hooks.get(name)
        payload = {"game": self.game, "server": self.server, "world": self.world}
        payload.update(fields)
        if not handlers:
            return Event(name, **payload)
        event = Event(name, **payload)
        for mod_id, fn in handlers:
            try:
                fn(event)
            except Exception:
                log.error("mod %s hook %s failed:\n%s", mod_id, name, traceback.format_exc())
            if event.cancelled:
                break
        return event


_LOADER = None


def get_loader():
    return _LOADER


def load_mods(root=None, game=None, server=None, world=None, commands=None):
    """Discover mods once, then bind this host's game/server/commands."""
    global _LOADER
    if _LOADER is None:
        _LOADER = ModLoader(root=root)
        _LOADER.discover_and_load()
    elif root is not None and Path(root) != _LOADER.root:
        _LOADER = ModLoader(root=root)
        _LOADER.discover_and_load()
    _LOADER.bind(game=game, server=server, world=world, commands=commands)
    return _LOADER


def reset_mods():
    global _LOADER
    _LOADER = None


def fire(name, **fields):
    if _LOADER is None:
        return Event(name, **fields)
    return _LOADER.fire(name, **fields)
