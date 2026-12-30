"""hotkeys.py, preset_names.py and presets.py: parsing, rules, normalisation, the stores, and fuzzing of the files a
player can hand-edit or receive from a friend."""

from __future__ import annotations

import itertools
import json
import random
import re
import string
from pathlib import Path

import pytest

import engine as eng
import hotkeys as hk
import preset_names
import presets as pr
from conftest import ITERATIONS, SEEDS

MOD_SETS = [0, hk.MOD_CONTROL, hk.MOD_ALT, hk.MOD_SHIFT, hk.MOD_CONTROL | hk.MOD_ALT, hk.MOD_CONTROL | hk.MOD_SHIFT,
            hk.MOD_ALT | hk.MOD_SHIFT, hk.MODIFIERS]


# ------------------------------------------------------------------------------------------------ hotkeys
def test_every_combination_round_trips():
    for mods, vk in itertools.product(MOD_SETS, hk.KEYS):
        combo = hk.Combo(mods, vk)
        assert hk.parse(combo.serial()) == combo
        assert hk.parse(combo.text()) == combo          # "Ctrl + Numpad +" and friends
        assert hk.parse(combo.serial().lower()) == combo
        assert hk.parse("  " + combo.text().replace(" + ", "+") + " ") == combo


@pytest.mark.parametrize("seed", SEEDS)
def test_parse_never_raises_anything_but_hotkeyerror(seed):
    rnd = random.Random(seed)
    alphabet = string.ascii_letters + string.digits + " +-_.*/\t" + "äé日"
    for _ in range(300):
        text = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 25)))
        try:
            combo = hk.parse(text)
        except hk.HotkeyError as exc:
            assert exc.kind == "syntax" and exc.message
            continue
        assert combo is None or isinstance(combo, hk.Combo)
    for value in (None, "", "   "):
        assert hk.parse(value) is None
    for value in (1, 2.5, [], {}, b"Ctrl+F1"):
        with pytest.raises(hk.HotkeyError):
            hk.parse(value)


def test_rules():
    assert hk.rule_error(hk.Combo(hk.MOD_WIN, 0x70))
    assert hk.rule_error(hk.Combo(hk.MOD_CONTROL, hk.VK_F12))
    assert hk.rule_error(hk.Combo(hk.MOD_ALT, hk.VK_F4))
    assert hk.rule_error(hk.Combo(0, ord("A")))          # a lone letter would be taken from the game
    assert hk.rule_error(hk.Combo(hk.MOD_CONTROL, 0x07))  # not a key we offer
    assert hk.rule_error(hk.Combo(0, 0x70)) is None       # F1 alone is fine
    assert hk.rule_error(hk.Combo(0, 0x61)) is None       # Numpad 1 alone is fine
    assert hk.rule_warning(hk.Combo(hk.MOD_SHIFT, ord("W")))
    assert hk.rule_warning(hk.Combo(hk.MOD_CONTROL, ord("1")))
    assert hk.rule_warning(hk.Combo(hk.MOD_CONTROL | hk.MOD_ALT, ord("W"))) is None
    for a in hk.ACTIONS:
        assert a.default == "" or hk.rule_error(hk.parse(a.default)) is None  # every default follows the rules


@pytest.mark.parametrize("seed", SEEDS)
def test_normalize_bindings_always_gives_a_clean_set(seed):
    rnd = random.Random(seed)
    junk = [None, "", 5, [], "Ctrl+Alt+F1", "Ctrl+Alt+F2", "F12", "Win+A", "A", "Shift+A", "Ctrl+Numpad +", "nonsense",
            "Ctrl+Alt+F9", "Alt+F4", "Ctrl+Shift+Page Down"]
    raw = {a.id: rnd.choice(junk) for a in hk.ACTIONS if rnd.random() < 0.8}
    raw["not_an_action"] = "Ctrl+X"
    out = hk.normalize_bindings(raw)
    assert set(out) == {a.id for a in hk.ACTIONS}
    pairs = [hk.parse(v).pair for v in out.values() if v]
    assert len(pairs) == len(set(pairs)), "two actions share a combination"
    for v in out.values():
        if v:
            assert hk.rule_error(hk.parse(v)) is None
    assert hk.normalize_bindings("not a dict") == hk.default_bindings()
    table = hk.to_table(out)
    assert set(table) == {a.hk_id for a in hk.ACTIONS}
    assert {a.id: hk.from_table_entry(table[a.hk_id]) for a in hk.ACTIONS} == out


@pytest.mark.parametrize("seed", SEEDS)
def test_validate_combo(seed):
    rnd = random.Random(seed)
    current = hk.default_bindings()
    bound = [a for a in hk.ACTIONS if a.default]  # (the AI voice's starts Not set)
    action = rnd.choice(bound).id
    other = rnd.choice([a for a in bound if a.id != action])
    with pytest.raises(hk.HotkeyError) as err:
        hk.validate_combo(current, action, hk.parse(other.default), lambda i: f"<{i}>")
    assert err.value.kind == "duplicate" and err.value.other == other.id and f"<{other.id}>" in err.value.message
    assert hk.validate_combo(current, action, hk.parse(hk.ACTION_BY_ID[action].default)) is None  # its own is fine
    with pytest.raises(hk.HotkeyError):
        hk.validate_combo(current, "nope", hk.Combo(hk.MOD_CONTROL, 0x70))
    assert hk.validate_combo(current, action, hk.Combo(hk.MOD_SHIFT, ord("Q")))  # allowed, with a warning


@pytest.mark.parametrize("seed", SEEDS)
def test_hotkey_store(isolated_home, seed):
    rnd = random.Random(seed)
    bindings = hk.default_bindings()
    bindings[rnd.choice(hk.ACTIONS).id] = ""
    hk.save_store(bindings)
    assert hk.load_store() == hk.normalize_bindings(bindings)
    path = hk.store_path()
    assert path.parent.name == "V-COMMS" and str(path).startswith(str(isolated_home))
    assert [p.name for p in path.parent.iterdir()] == ["hotkeys.json"]
    path.write_text("{ damaged", encoding="utf-8")
    assert hk.load_store() is None
    path.write_text("[" * 100000, encoding="utf-8")  # nested past the recursion limit: unreadable, not a crash
    assert hk.load_store() is None
    path.write_text(json.dumps({"hotkeys": "nope"}), encoding="utf-8")
    assert hk.load_store() is None
    path.write_text("﻿" + json.dumps({"version": 1, "hotkeys": {"mute": "Ctrl+M"}}), encoding="utf-8")
    assert hk.load_store()["mute"] == "Ctrl+M"
    # a file saved before the AI voice had a hotkey: it is Not set, and nothing else moves
    old = {a.id: a.default for a in hk.ACTIONS if a.id != "ai_voice"}
    path.write_text(json.dumps({"version": 1, "hotkeys": old}), encoding="utf-8")
    assert hk.load_store() == {**old, "ai_voice": ""}


def test_combo_text_and_names():
    assert hk.combo_text("") == "Not set" and hk.combo_text("garbage") == "Not set"
    assert hk.combo_text("Ctrl+Alt+PageUp") == "Ctrl + Alt + Page Up"
    assert hk.Combo(hk.MOD_CONTROL, 0x07).serial() == "Ctrl+VK07"


# ------------------------------------------------------------------------------------------------ preset names
@pytest.mark.parametrize("seed", SEEDS)
def test_unique_name_is_always_usable(seed):
    rnd = random.Random(seed)
    reserved = pr.reserved_names()
    existing = []
    for _ in range(preset_names.MAX_CUSTOM_PRESETS - 1):
        base = rnd.choice(["My preset", "Omen", "Radio", "x" * 40, "  spaced   out  ", "\x00ctrl\x07", "", "日本語の声"])
        name = pr.unique_name(base, existing)
        assert len(name) <= preset_names.NAME_MAX and name == preset_names.normalize_name(name)
        assert pr.check_name(name, existing) is None, (name, existing)
        existing.append(name)


@pytest.mark.parametrize("seed", SEEDS)
def test_long_imported_name_never_collides_after_trimming(tmp_path, seed):
    """unique_name used to keep a trailing space after cutting to 32 characters; the library trims it on add, so an
    import whose cut name matched an existing preset failed with "You already have a preset with that name"."""
    rnd = random.Random(seed)
    lib = pr.PresetLibrary(tmp_path / pr.LIBRARY_FILENAME)
    words = ["deep", "voice", "for", "ranked", "games", "tonight", "radio", "x"]
    base = ""
    while len(base) < 31:
        base = (base + " " + rnd.choice(words)).strip()
    existing = base[:31].rstrip()
    lib.add(existing, eng.VoiceParameters())
    incoming = existing + " " + " ".join(rnd.choice(words) for _ in range(4))  # cut lands on the space after it
    saved = lib.add(pr.unique_name(incoming, lib.names()), eng.VoiceParameters())
    assert saved != existing and saved == saved.strip() and len(saved) <= pr.NAME_MAX


def test_name_rules():
    assert pr.check_name("", []) and pr.check_name("x" * 33, [])
    assert pr.check_name("omen", []) and pr.check_name("Deep Shadow (Omen)", []) and pr.check_name("KAY/O", [])
    assert pr.check_name("Mine", ["mine"]) and pr.check_name("Mine", ["Mine"], ignore="mine", adding=False) is None
    full = [f"p{i}" for i in range(preset_names.MAX_CUSTOM_PRESETS)]
    assert pr.check_name("new", full) and pr.check_name("p0", full, ignore="p0", adding=False) is None
    assert preset_names.normalize_name("  a \t b\n\x00 ") == "a b"


# ------------------------------------------------------------------------------------------------ preset values and files
@pytest.mark.parametrize("seed", SEEDS)
def test_clean_params_clamps_everything(seed):
    rnd = random.Random(seed)
    raw = {k: rnd.choice([rnd.uniform(-1e6, 1e6), 0, -5, 3.3]) for k in pr.PARAM_FIELDS}
    raw["unknown"] = 1
    p = pr.clean_params(raw)
    for k, (lo, hi) in eng.PARAM_RANGES.items():
        assert lo <= getattr(p, k) <= hi
    with pytest.raises(pr.PresetError):
        pr.clean_params({"pitch_semitones": "high"})
    with pytest.raises(pr.PresetError):
        pr.clean_params({"unrelated": 1})
    with pytest.raises(pr.PresetError):
        pr.clean_params([1, 2])
    lenient = pr.clean_params({"pitch_semitones": "high", "drive_db": 3}, strict=False)
    assert lenient.pitch_semitones == 0.0 and lenient.drive_db == 3.0


@pytest.mark.parametrize("seed", SEEDS)
def test_export_import_round_trip(seed):
    rnd = random.Random(seed)
    params = eng.VoiceParameters(**{k: rnd.uniform(lo, hi) for k, (lo, hi) in eng.PARAM_RANGES.items()})
    name = "".join(rnd.choice(string.ascii_letters + " ") for _ in range(rnd.randint(1, 40)))
    got_name, got = pr.parse_preset_bytes(pr.export_text(name, params).encode("utf-8"))
    assert got_name == (preset_names.clip_name(name) or "Imported preset")
    assert got_name == got_name.strip() and len(got_name) <= pr.NAME_MAX
    for k in pr.PARAM_FIELDS:
        assert abs(getattr(got, k) - getattr(params, k)) < 1e-5


@pytest.mark.parametrize("seed", SEEDS)
def test_preset_import_fuzz(seed):
    """Random bytes and random JSON structures: the only possible failure is a PresetError with a readable reason."""
    rnd = random.Random(seed)

    def value(depth=0):
        kinds = ["int", "float", "str", "bool", "null"] + (["list", "dict"] if depth < 3 else [])
        k = rnd.choice(kinds)
        if k == "int":
            return rnd.randint(-10**9, 10**9)
        if k == "float":
            return rnd.uniform(-1e9, 1e9)
        if k == "str":
            return "".join(rnd.choice("abc{}[]\"\\日") for _ in range(rnd.randint(0, 8)))
        if k == "bool":
            return rnd.random() < 0.5
        if k == "null":
            return None
        if k == "list":
            return [value(depth + 1) for _ in range(rnd.randint(0, 4))]
        return {rnd.choice(list(pr.PARAM_FIELDS) + ["x"]): value(depth + 1) for _ in range(rnd.randint(0, 5))}

    for _ in range(50):
        doc = {"format": rnd.choice([pr.PRESET_FORMAT, "other", 1]), "version": rnd.choice([1, 2, True, "1"]),
               "name": value(), "params": value()}
        for raw in (json.dumps(doc).encode(), bytes(rnd.getrandbits(8) for _ in range(rnd.randint(0, 64)))):
            try:
                name, params = pr.parse_preset_bytes(raw)
            except pr.PresetError as exc:
                assert str(exc)
                continue
            assert isinstance(name, str) and 0 < len(name) <= pr.NAME_MAX
            for k, (lo, hi) in eng.PARAM_RANGES.items():
                assert lo <= getattr(params, k) <= hi
    with pytest.raises(pr.PresetError):
        pr.parse_preset_bytes(b" " * (pr.MAX_IMPORT_BYTES + 1))
    with pytest.raises(pr.PresetError, match="is a V-COMMS profile.*Settings page"):  # the other file V-COMMS writes
        pr.parse_preset_bytes(b'{"block_size": 256, "current_params": {"pitch_semitones": -4}}')
    with pytest.raises(pr.PresetError):
        pr.parse_preset_bytes(b"[" * 100000)  # deep nesting


def test_preset_file_limits(tmp_path):
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (pr.MAX_IMPORT_BYTES + 10))
    with pytest.raises(pr.PresetError, match="64 KB"):
        pr.parse_preset_file(big)
    with pytest.raises(pr.PresetError, match="Could not read"):
        pr.parse_preset_file(tmp_path / "missing.json")
    bom = tmp_path / "bom.json"
    bom.write_bytes(b"\xef\xbb\xbf" + pr.export_text("Bom", eng.VoiceParameters()).encode())
    assert pr.parse_preset_file(bom)[0] == "Bom"


# ------------------------------------------------------------------------------------------------ the library
@pytest.mark.parametrize("seed", SEEDS)
def test_library_operations_persist(tmp_path, seed):
    rnd = random.Random(seed)
    path = tmp_path / pr.LIBRARY_FILENAME
    lib = pr.PresetLibrary(path)
    lib.load()
    model = {}
    for _ in range(60):
        op = rnd.choice(["add", "add", "rename", "delete"])
        params = eng.VoiceParameters(pitch_semitones=rnd.uniform(-12, 12))
        try:
            if op == "add":
                name = lib.add(rnd.choice(["A", "B", "C", "Omen", "  D  ", "x" * 40]) + str(rnd.randint(0, 30)), params)
                model[name] = params.pitch_semitones
            elif op == "rename" and model:
                old = rnd.choice(list(model))
                new = lib.rename(old, rnd.choice(["Renamed", "E", old.lower()]) + str(rnd.randint(0, 30)))
                model = {(new if k == old else k): v for k, v in model.items()}
            elif op == "delete" and model:
                victim = rnd.choice(list(model))
                lib.delete(victim)
                del model[victim]
        except pr.PresetError:
            pass
        assert lib.names() == list(model)
    again = pr.PresetLibrary(path)
    again.load()
    assert again.load_error == "" and again.names() == list(model)
    for name, pitch in model.items():
        assert abs(again.get(name).pitch_semitones - pitch) < 1e-5 and again.get(name).name == name
    assert again.get("nope") is None
    again.clear()
    assert again.names() == [] and json.loads(path.read_text())["presets"] == []


def test_library_never_loses_presets_on_a_failed_write(tmp_path, monkeypatch):
    lib = pr.PresetLibrary(tmp_path / pr.LIBRARY_FILENAME)
    lib.add("Keep", eng.VoiceParameters())

    def fail(*_a, **_k):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(pr.os, "replace", fail)
    with pytest.raises(OSError):
        lib.add("New", eng.VoiceParameters())
    assert lib.names() == ["Keep"]
    with pytest.raises(OSError):
        lib.delete("Keep")
    assert lib.names() == ["Keep"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [pr.LIBRARY_FILENAME]  # no temp file left behind


@pytest.mark.parametrize("content", [b"{", b"[]", json.dumps({"format": "x", "version": 1}).encode(),
                                     json.dumps({"format": pr.LIBRARY_FORMAT, "version": 1, "presets": 5}).encode(),
                                     b"\xff" * 10, b" " * (600 * 1024)])
def test_damaged_library_is_reported_not_overwritten(tmp_path, content):
    path = tmp_path / pr.LIBRARY_FILENAME
    path.write_bytes(content)
    lib = pr.PresetLibrary(path)
    lib.load()
    assert lib.load_error and lib.names() == []


def test_export_over_an_older_copy_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "mine.json"
    pr.write_export(path, "Mine", eng.VoiceParameters(pitch_semitones=2.0))
    old = path.read_text(encoding="utf-8")
    assert pr.parse_preset_file(path)[0] == "Mine"

    def fail(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pr.os, "replace", fail)
    with pytest.raises(OSError):
        pr.write_export(path, "Mine", eng.VoiceParameters(pitch_semitones=5.0))
    assert path.read_text(encoding="utf-8") == old  # the older copy is whole
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mine.json"]  # and no temp file is left behind


def test_an_oversized_library_is_never_read_whole(tmp_path, monkeypatch):
    path = tmp_path / pr.LIBRARY_FILENAME
    path.write_bytes(b" " * (3 * pr.LIBRARY_MAX_BYTES))
    sizes = []
    real_open = open

    class Recorder:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def read(self, n=-1):
            sizes.append(n)
            return self.f.read(n)

    monkeypatch.setattr(pr, "open", lambda *a, **k: Recorder(real_open(*a, **k)), raising=False)
    lib = pr.PresetLibrary(path)
    lib.load()
    assert lib.load_error == "the preset file is too large" and lib.names() == []
    assert sizes == [pr.LIBRARY_MAX_BYTES + 1]


def test_library_saved_with_a_bom_still_loads(tmp_path):
    """Notepad saves UTF-8 with a BOM; the profile and hotkeys.json already allow it, the library made every preset vanish."""
    path = tmp_path / pr.LIBRARY_FILENAME
    data = {"format": pr.LIBRARY_FORMAT, "version": 1, "presets": [{"name": "Mine", "params": {"pitch_semitones": 3}}]}
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(data).encode("utf-8"))
    lib = pr.PresetLibrary(path)
    lib.load()
    assert lib.load_error == "" and lib.names() == ["Mine"] and lib.get("Mine").pitch_semitones == 3.0


def test_library_skips_bad_entries(tmp_path):
    path = tmp_path / pr.LIBRARY_FILENAME
    entries = [{"name": "Good", "params": {"pitch_semitones": 2}}, {"name": "Omen", "params": {"pitch_semitones": 1}},
               {"name": "", "params": {}}, "junk", {"name": "Good", "params": {"drive_db": 1}},
               {"name": "NoParams"}] + [{"name": f"n{i}", "params": {"drive_db": 1}} for i in range(40)]
    path.write_text(json.dumps({"format": pr.LIBRARY_FORMAT, "version": 1, "presets": entries}))
    lib = pr.PresetLibrary(path)
    lib.load()
    assert lib.load_error == "" and lib.names()[0] == "Good" and "Omen" not in lib.names()
    assert len(lib.names()) == pr.MAX_CUSTOM_PRESETS
    assert lib.skipped == len(entries) - pr.MAX_CUSTOM_PRESETS  # told to the player: the next save drops them


def test_a_preset_whose_name_is_now_a_built_in_ones_is_kept_under_another(tmp_path, monkeypatch):
    """A new version of V-COMMS brought a built-in voice of the same name: the player's own preset was left out without a
    word, and erased from the file at the next save."""
    path = tmp_path / pr.LIBRARY_FILENAME
    lib = pr.PresetLibrary(path)
    lib.add("Ghost", eng.VoiceParameters(pitch_semitones=-3.0))
    lib.add("Mine", eng.VoiceParameters(pitch_semitones=2.0))
    monkeypatch.setitem(eng.TACTICAL_PRESETS, "Ghost (Breathy)", eng.VoiceParameters())
    updated = pr.PresetLibrary(path)
    updated.load()
    assert updated.names() == ["Ghost (2)", "Mine"] and updated.skipped == 0
    assert updated.get("Ghost (2)").pitch_semitones == -3.0
    updated.add("Another", eng.VoiceParameters())
    again = pr.PresetLibrary(path)
    again.load()
    assert again.names() == ["Ghost (2)", "Mine", "Another"]


HUGE = int("9" * 400)  # valid JSON, and a Python int, but too large for any float


def test_numbers_too_large_for_a_float_are_rejected_not_raised(tmp_path):
    """JSON integers have no size limit. A 400-digit number in a preset passed the number check (math.isfinite raised
    OverflowError on it instead of saying no), and the OverflowError escaped the import and the library load: a preset
    a friend sent could not be refused with a message, and one in the library stopped the presets loading at start."""
    with pytest.raises(pr.PresetError):
        pr.clean_params({"pitch_semitones": HUGE}, strict=True)
    lenient = pr.clean_params({"pitch_semitones": HUGE, "drive_db": 3}, strict=False)
    assert lenient.pitch_semitones == eng.VoiceParameters().pitch_semitones and lenient.drive_db == 3.0
    exported = {"format": pr.PRESET_FORMAT, "version": 1, "name": "Big", "params": {"pitch_semitones": -HUGE}}
    with pytest.raises(pr.PresetError):
        pr.parse_preset_bytes(json.dumps(exported).encode("utf-8"))
    path = tmp_path / pr.LIBRARY_FILENAME
    entries = [{"name": "Mine", "params": {"pitch_semitones": 3, "reverb_mix": HUGE}}]
    path.write_text(json.dumps({"format": pr.LIBRARY_FORMAT, "version": 1, "presets": entries}))
    lib = pr.PresetLibrary(path)
    lib.load()
    assert lib.load_error == "" and lib.names() == ["Mine"] and lib.get("Mine").pitch_semitones == 3.0


def test_held_variants_never_take_a_combination_in_daily_use():
    """Shift and Ctrl held are added to F keys, numpad keys and Ctrl+Alt combinations only, never Alt or Win (AltGr types
    letters, Alt+F4 closes windows), and what is added is always allowed by the rules."""
    for vk in hk.KEYS:
        for mods in range(8):
            combo = hk.Combo(mods, vk)
            if hk.rule_error(combo):
                continue
            variants = hk.held_variants(combo.pair)
            assert len(variants) == len(set(variants)) <= 3 and combo.pair not in variants
            for held in variants:
                assert held[1] == vk and held[0] & mods == mods and not (held[0] ^ mods) & (hk.MOD_ALT | hk.MOD_WIN)
                assert hk.rule_error(hk.Combo(*held)) is None and hk.rule_warning(hk.Combo(*held)) is None
            if vk not in hk.STANDALONE_OK and mods != hk.MOD_CONTROL | hk.MOD_ALT:
                assert variants == ()
    for name in ("F4", "F5", "Num0", "NumAdd", "NumSubtract"):  # a browser's close, reload and zoom
        combo = hk.parse(name)
        assert (hk.MOD_CONTROL, combo.vk) not in hk.held_variants(combo.pair)
    assert (hk.MOD_SHIFT, 0x74) in hk.held_variants((0, 0x74))  # walking still works
    for action in hk.ACTIONS:  # the defaults, walking
        if action.default:
            mods, vk = hk.parse(action.default).pair
            assert hk.held_variants((mods, vk)) == ((mods | hk.MOD_SHIFT, vk),)


def test_the_texts_about_the_presets_name_their_real_numbers():
    """The Live page and the README said 58 Hz for KAY/O's ring modulator, which runs at 52."""
    from engine_bridge import PRESET_META

    readme = (Path(eng.__file__).parent / "README.md").read_text(encoding="utf-8").splitlines()
    checked = 0
    for name, preset in eng.TACTICAL_PRESETS.items():
        numbers = {preset.hpf_cutoff_hz, preset.lpf_cutoff_hz, preset.ring_mod_hz}
        for text in [PRESET_META[name][0]] + [line for line in readme if line.startswith("|") and f"**{name}**" in line]:
            for value, unit in re.findall(r"([\d.]+) ?(k?Hz)", text):
                assert float(value) * (1000 if unit == "kHz" else 1) in numbers, text
                checked += 1
    assert checked >= 6
