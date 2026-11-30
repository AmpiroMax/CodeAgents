import io
from urllib.parse import urlencode

import pytest
from PIL import Image

from codeagents.core.workspace import Workspace
from codeagents.tools import vision
from test_preview import _get
from test_sessions_http import Harness


@pytest.fixture
def api(tmp_path):
    def unexpected_agent(_workspace):
        pytest.fail("Image requests must not initialize an agent")

    harness = Harness(tmp_path, unexpected_agent)
    harness.handler.api_token = "workspace-image-test-token"
    try:
        yield harness
    finally:
        harness.close()


def fetch(api, chat_id, path=None, *, authenticated=True):
    route = f"/chats/{chat_id}/workspace-image"
    if path is not None:
        route += "?" + urlencode({"path": str(path)})
    headers = {"Authorization": "Bearer workspace-image-test-token"} if authenticated else {}
    return _get(api.port, route, headers)


def save_image(path):
    Image.new("RGB", (3, 2), "red").save(path, format="PNG")


def test_workspace_image_uses_real_chat_workspace_and_private_auth(api, tmp_path):
    root = tmp_path / "project"
    (root / "nested").mkdir(parents=True)
    image = root / "nested" / "кадр + test.png"
    save_image(image)
    project = api.projects.create(root)
    chat = api.store.create(meta={"project_id": project.id, "cwd": str(image.parent)})
    other = api.store.create()

    assert fetch(api, chat.id, image, authenticated=False)[0] == 401
    assert fetch(api, other.id, image)[0] == 400
    for path in (image.relative_to(root), image.resolve()):
        status, headers, data = fetch(api, chat.id, path)
        assert status == 200
        assert headers["content-type"] == "image/png"
        assert headers["content-length"] == str(len(data))
        assert headers["cache-control"] == "private, no-store"
        assert headers["x-content-type-options"] == "nosniff"
        with Image.open(io.BytesIO(data)) as decoded:
            assert decoded.size == (3, 2)
            assert decoded.getpixel((0, 0)) == (255, 0, 0)

    assert api.store.delete(chat.id)
    assert fetch(api, chat.id, image)[0] == 404


def test_workspace_image_rejects_invalid_paths_and_non_raster_files(api, tmp_path):
    root = api.ws
    chat = api.store.create()
    outside = tmp_path / "outside.png"
    save_image(outside)
    (root / "link.png").symlink_to(outside)
    (root / "linked-dir").symlink_to(tmp_path, target_is_directory=True)
    (root / "fake.png").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")

    for path in (None, "", "\x00.png", "../outside.png", outside, "link.png",
                 "linked-dir/outside.png", "fake.png", "."):
        assert fetch(api, chat.id, path)[0] == 400
    assert fetch(api, chat.id, "missing.png")[0] == 404


def test_workspace_image_enforces_reader_limits(api, monkeypatch):
    chat = api.store.create()
    image = api.ws / "image.png"
    save_image(image)
    monkeypatch.setattr(vision, "MAX_FILE_BYTES", image.stat().st_size - 1)
    assert fetch(api, chat.id, image)[0] == 400
    monkeypatch.setattr(vision, "MAX_FILE_BYTES", image.stat().st_size)
    monkeypatch.setattr(vision, "MAX_IMAGE_PIXELS", 5)
    assert fetch(api, chat.id, image)[0] == 400
    monkeypatch.setattr(vision, "MAX_IMAGE_PIXELS", 6)
    monkeypatch.setattr(vision, "MAX_IMAGE_BYTES", 1)
    assert fetch(api, chat.id, image)[0] == 400


@pytest.mark.parametrize("swap_directory", [False, True])
def test_workspace_image_rejects_symlink_swap(api, tmp_path, monkeypatch, swap_directory):
    chat = api.store.create()
    nested = api.ws / "nested"
    nested.mkdir()
    image = nested / "image.png"
    save_image(image)
    outside = tmp_path / "outside"
    outside.mkdir()
    save_image(outside / image.name)
    resolve_inside = Workspace.resolve_inside

    def resolve_then_swap(workspace, path):
        resolved = resolve_inside(workspace, path)
        if swap_directory:
            nested.rename(api.ws / "original")
            nested.symlink_to(outside, target_is_directory=True)
        else:
            image.unlink()
            image.symlink_to(outside / image.name)
        return resolved

    monkeypatch.setattr(Workspace, "resolve_inside", resolve_then_swap)
    assert fetch(api, chat.id, "nested/image.png")[0] == 400
