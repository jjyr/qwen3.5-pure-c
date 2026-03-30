from pathlib import Path
import subprocess


def test_flat_top_level_layout_and_makefile():
    assert Path("Makefile").exists()
    assert not Path("CMakeLists.txt").exists()
    assert not list(Path("src").rglob("*.c"))
    assert not list(Path("src").rglob("*.h"))
    assert not list(Path("include").rglob("*.h"))
    assert not list(Path("tests").rglob("*.c"))
    assert not list(Path("tests").rglob("*.h"))
    for name in [
        "qw35.c",
        "backend_ref.c",
        "backend_accelerate.c",
        "backend_metal.mm",
        "model.c",
        "session.c",
        "test_public_api.c",
        "test_packed_full_layer_decode.c",
        "qw35.h",
        "model.h",
        "session.h",
    ]:
        assert Path(name).exists(), name


def test_makefile_help():
    result = subprocess.run(
        ["make", "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "test" in result.stdout
    assert "make bench       " in result.stdout
    assert "bench-standard" in result.stdout
    assert "bench-llama-apple" not in result.stdout


def test_gitignore_covers_local_cache_dirs():
    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    assert ".cache/" in gitignore


def test_makefile_scopes_depfiles_to_build_objects():
    makefile = Path("Makefile").read_text(encoding="utf-8")
    assert "CFLAGS := -std=c17 -Wall -Wextra -MMD -MP" not in makefile
    assert "OBJCXXFLAGS := -std=c++17 -Wall -Wextra -MMD -MP" not in makefile
    assert "DEPFLAGS = -MMD -MP -MF $(@:.o=.d)" in makefile
    assert "DEPFLAGS := -MMD -MP -MF $(@:.o=.d)" not in makefile
    assert "$(CC) $(CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -c $< -o $@" in makefile
    assert "$(OBJCXX) $(CPPFLAGS) $(OBJCXXFLAGS) $(DEPFLAGS) -c $< -o $@" in makefile
