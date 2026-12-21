"""The tracker's publish step must ship whatever is in web/, not a list of names.

2026-12-21: renaming next.html -> index.html (and adding blocks.js, blocks.css, classic.html)
broke `cp ../../web/next.html .` and every 15-minute run failed until it was noticed in review.
154 tests were green throughout, because nothing tested the workflow against the folder.
"""
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
WF = open(os.path.join(ROOT, ".github", "workflows", "run_tracker.yml")).read()


def test_the_publish_step_copies_the_whole_web_folder():
    assert "cp ../../web/* ." in WF


def test_no_web_file_is_copied_by_name():
    named = re.findall(r"cp \.\./\.\./web/([\w.-]+\.\w+)", WF)
    assert named == [], f"copied by name, will break on the next rename: {named}"


def test_every_file_a_view_loads_exists_in_web():
    web = os.path.join(ROOT, "web")
    for f in os.listdir(web):
        if not f.endswith(".html"):
            continue
        page = open(os.path.join(web, f)).read()
        for ref in re.findall(r'(?:src|href)="([\w.-]+\.(?:js|css|html))"', page):
            assert os.path.exists(os.path.join(web, ref)), f"{f} loads {ref}, which is not in web/"
