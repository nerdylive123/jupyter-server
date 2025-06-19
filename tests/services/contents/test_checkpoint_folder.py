import json
import os
import pytest
from pathlib import Path

from jupyter_server.utils import url_path_join


@pytest.fixture
def checkpoint_folder(jp_root_dir):
    """Create a 'checkpoints' folder in the test directory with test files."""
    checkpoint_dir = jp_root_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # Create a test file in the checkpoints folder
    test_file = checkpoint_dir / "test.txt"
    test_file.write_text("This is a test file in a folder named 'checkpoints'")

    # Create a nested folder
    nested_dir = checkpoint_dir / "nested"
    nested_dir.mkdir(exist_ok=True)
    nested_test_file = nested_dir / "nested_test.txt"
    nested_test_file.write_text("This is a nested test file")

    yield {
        "dir": checkpoint_dir,
        "file": test_file,
        "nested_dir": nested_dir,
        "nested_file": nested_test_file
    }


async def test_access_checkpoint_folder(jp_fetch, checkpoint_folder):
    """Test that a folder named 'checkpoints' can be accessed normally."""
    # Get the folder content
    r = await jp_fetch("api", "contents", "checkpoints", method="GET")
    assert r.code == 200
    model = json.loads(r.body.decode())

    # Ensure model is a dict (directory model), not a list (checkpoint API)
    assert isinstance(model, dict), f"Expected dict, got {type(model).__name__}: {model}"

    # Verify the response is a directory model
    assert model["type"] == "directory"
    assert model["path"] == "checkpoints"
    assert model["name"] == "checkpoints"

    # Verify it contains our test file
    file_names = [item["name"] for item in model["content"]]
    assert "test.txt" in file_names
    assert "nested" in file_names


async def test_access_file_in_checkpoint_folder(jp_fetch, checkpoint_folder):
    """Test that files within a folder named 'checkpoints' can be accessed."""
    # Get the test file
    r = await jp_fetch("api", "contents", "checkpoints", "test.txt", method="GET")
    assert r.code == 200
    model = json.loads(r.body.decode())

    # Verify the file content
    assert model["type"] == "file"
    assert model["path"] == "checkpoints/test.txt"
    assert model["name"] == "test.txt"
    assert model["content"] == "This is a test file in a folder named 'checkpoints'"


async def test_nested_file_in_checkpoint_folder(jp_fetch, checkpoint_folder):
    """Test that nested files within a folder named 'checkpoints' can be accessed."""
    # Get the nested test file
    r = await jp_fetch("api", "contents", "checkpoints", "nested", "nested_test.txt", method="GET")
    assert r.code == 200
    model = json.loads(r.body.decode())

    # Verify the nested file content
    assert model["type"] == "file"
    assert model["path"] == "checkpoints/nested/nested_test.txt"
    assert model["name"] == "nested_test.txt"
    assert model["content"] == "This is a nested test file"


async def test_checkpoints_api_without_file(jp_fetch):
    """Test the checkpoints API endpoint without a file path returns 400."""
    with pytest.raises(Exception):
        await jp_fetch("api", "checkpoints", method="GET")


async def test_checkpoint_operations_and_folder_access(jp_fetch, contents, jp_root_dir):
    """Test that both checkpoint operations and folder access work properly."""
    # Create a 'checkpoints' folder before accessing it
    checkpoint_dir = jp_root_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # 1. First use a notebook file to create a checkpoint
    path = "foo/a.ipynb"
    r = await jp_fetch("api", "contents", path, method="GET")

    # 2. Create a checkpoint using the legacy endpoint
    r = await jp_fetch(
        "api", "contents", path, "checkpoints",
        method="POST", allow_nonstandard_methods=True
    )
    assert r.code == 201
    checkpoint_info = json.loads(r.body.decode())
    checkpoint_id = checkpoint_info["id"]

    # 3. List checkpoints using the new API
    r = await jp_fetch("api", "checkpoints", path, method="GET")
    checkpoints = json.loads(r.body.decode())
    assert len(checkpoints) == 1
    assert checkpoints[0]["id"] == checkpoint_id

    # 4. Now access the "checkpoints" folder directly
    r = await jp_fetch("api", "contents", "checkpoints", method="GET")
    folder_content = json.loads(r.body.decode())
    assert folder_content["type"] == "directory"
