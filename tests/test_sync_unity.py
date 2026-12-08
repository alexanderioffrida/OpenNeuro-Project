import json

import pytest

import sync_unity

GLB = b"glTF\x02\x00\x00\x00" + b"\x00" * 16


def make_folder(tmp_path, names=("Left-Caudate", "Right-Caudate"), extra=()):
    src = tmp_path / "sub-01_brain"
    src.mkdir()
    (src / "manifest.json").write_text(json.dumps([{"name": n} for n in names]))
    (src / "origin.json").write_text("{}")
    for n in list(names) + list(extra):
        (src / f"{n}.glb").write_bytes(GLB)
    return src


def test_copies_glbs_and_json_but_not_scene_or_subfolders(tmp_path):
    src = make_folder(tmp_path, extra=("scene",))
    (src / "volume").mkdir()
    (src / "volume" / "labels.bin").write_bytes(b"x")
    (src / "notes.txt").write_text("x")
    dest = sync_unity.sync(src, tmp_path / "out")
    assert dest == tmp_path / "out" / "sub-01_brain"
    assert sorted(p.name for p in dest.iterdir()) == [
        "Left-Caudate.glb", "Right-Caudate.glb", "manifest.json", "origin.json"]


def test_replaces_stale_files(tmp_path):
    src = make_folder(tmp_path)
    dest = tmp_path / "out" / "sub-01_brain"
    dest.mkdir(parents=True)
    (dest / "Old-Structure.glb").write_bytes(GLB)
    sync_unity.sync(src, tmp_path / "out")
    assert not (dest / "Old-Structure.glb").exists()


def test_refuses_lfs_pointers(tmp_path):
    src = make_folder(tmp_path)
    (src / "Left-Caudate.glb").write_bytes(sync_unity.LFS_POINTER + b"\noid sha256:abc\n")
    with pytest.raises(ValueError, match="git lfs pull"):
        sync_unity.sync(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_refuses_manifest_entries_without_a_glb(tmp_path):
    src = make_folder(tmp_path)
    (src / "Right-Caudate.glb").unlink()
    with pytest.raises(ValueError, match="Right-Caudate"):
        sync_unity.sync(src, tmp_path / "out")


def test_folder_without_manifest_is_fine(tmp_path):
    room = tmp_path / "room"
    room.mkdir()
    (room / "room.glb").write_bytes(GLB)
    (room / "room.json").write_text("{}")
    dest = sync_unity.sync(room, tmp_path / "out")
    assert sorted(p.name for p in dest.iterdir()) == ["room.glb", "room.json"]
