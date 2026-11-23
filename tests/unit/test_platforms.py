

def test_open_url_uses_platform_opener(monkeypatch):
    """open_url prefers the platform's real opener over webbrowser (which can't
    reach a browser from WSL/headless). No real launch in the test."""
    from napmem import osutil

    calls = []
    monkeypatch.setattr(osutil, "IS_WINDOWS", False, raising=False)
    monkeypatch.setattr(osutil, "is_wsl", lambda: False)
    monkeypatch.setattr(osutil.sys, "platform", "linux")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/xdg-open" if name == "xdg-open" else None)
    monkeypatch.setattr("subprocess.Popen", lambda argv, **k: calls.append(argv))

    assert osutil.open_url("https://example.com") is True
    assert calls == [["xdg-open", "https://example.com"]]


def test_open_url_wsl_hands_off_to_windows(monkeypatch):
    from napmem import osutil

    calls = []
    monkeypatch.setattr(osutil, "IS_WINDOWS", False, raising=False)
    monkeypatch.setattr(osutil, "is_wsl", lambda: True)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/cmd.exe" if name == "cmd.exe" else None)  # no wslview
    monkeypatch.setattr("subprocess.Popen", lambda argv, **k: calls.append(argv))

    assert osutil.open_url("https://x.test") is True
    assert calls and calls[0][:3] == ["cmd.exe", "/c", "start"]
    assert calls[0][-1] == "https://x.test"
