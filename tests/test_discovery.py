"""Discovery add/remove against a fake browser. No multicast."""
from ocompute.discovery import Found, Watch, lan_host, pick_host, skip_self


class FakeBrowser:
    def __init__(self):
        self.on_add = self.on_remove = None
        self.started = False

    def start(self, on_add, on_remove):
        self.on_add, self.on_remove = on_add, on_remove
        self.started = True

    def stop(self):
        self.started = False

    def appear(self, node: Found):
        self.on_add(node)

    def vanish(self, name: str):
        self.on_remove(name)


def test_watch_adds_and_removes_from_a_fake_browser():
    added, removed = [], []
    browser = FakeBrowser()
    watch = Watch(browser, added.append, removed.append)
    watch.start()
    assert browser.started
    studio = Found("studio._ocompute._tcp.local.", "10.0.0.10", 7420)
    air = Found("air._ocompute._tcp.local.", "10.0.0.11", 7420)
    browser.appear(studio)
    browser.appear(studio)  # duplicate
    browser.appear(air)
    assert added == [studio, air]
    browser.vanish(studio.name)
    browser.vanish("nobody")
    assert removed == [studio]
    watch.stop()
    assert not browser.started
    assert set(watch.known) == {air.name}


def test_watch_ignores_off_lan_and_replaces_a_moved_instance():
    added, removed = [], []
    browser = FakeBrowser()
    watch = Watch(browser, added.append, removed.append)
    watch.start()
    browser.appear(Found("x", "8.8.8.8", 7420))
    assert added == []
    first = Found("n", "10.0.0.10", 7420)
    moved = Found("n", "10.0.0.12", 7420)
    browser.appear(first)
    browser.appear(moved)
    assert added == [first, moved] and removed == [first]


def test_pick_host_prefers_lan_ipv4():
    assert pick_host(["8.8.8.8", "192.168.1.4", "fe80::1"]) == "192.168.1.4"
    assert pick_host(["8.8.8.8"]) is None
    assert lan_host("127.0.0.1") and lan_host("10.1.2.3") and not lan_host("1.1.1.1")
    assert skip_self(Found("me", "127.0.0.1", 7420))
