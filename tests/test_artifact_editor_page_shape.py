"""page_damage: did an edit leave an HTML file that is no longer one page?"""

from __future__ import annotations

import pytest

from anton.core.artifact_editor.page_shape import page_damage

PAGE = "<!doctype html>\n<html><head><style>\nh1 { color: red; }\n</style></head>\n<body><h1>Sales</h1></body></html>\n"
CUT = PAGE.split("<style>\n", 1)[1]


@pytest.mark.parametrize("after, says", [
    (CUT + PAGE, "before the page starts"),
    (CUT, "before the page starts"),
    ("Here is the page:\n" + PAGE, "before the page starts"),
    (PAGE + PAGE, "second page"),
    (PAGE + PAGE.replace("<!doctype html>\n", ""), "second page"),
    (PAGE.replace("<h1>", "<!DOCTYPE HTML><html><h1>"), "second page"),
])
def test_damage_is_named(after, says):
    assert says in page_damage(PAGE, after)


@pytest.mark.parametrize("after", [
    PAGE.replace("red", "blue"),
    "\ufeff\n<!-- built by anton -->\n" + PAGE,
    '<?xml version="1.0"?>\n' + PAGE,
    PAGE.replace("<!doctype html>\n", ""),
    PAGE.replace("</body>", "<script>const w = open(); w.document.write('<!doctype html><html><body>print</body></html>');</script></body>"),
    PAGE.replace("</body>", '<iframe srcdoc="<!doctype html><html><body>x</body></html>"></iframe></body>'),
    PAGE.replace("</body>", "<textarea><!doctype html><html></html></textarea></body>"),
    PAGE.replace("</body>", "<!-- <!doctype html><html></html> --></body>"),
    PAGE.replace("</body>", "<pre>&lt;!doctype html&gt;&lt;html&gt;</pre></body>"),
])
def test_a_sound_page_passes(after):
    assert page_damage(PAGE, after) is None
    assert page_damage(None, after) is None


def test_a_new_file_is_held_to_the_same_shape_but_a_fragment_is_not_a_page():
    assert "before the page starts" in page_damage(None, "Here it is:\n" + PAGE)
    assert page_damage(None, "<section>part</section>\n") is None
    assert page_damage("<section>part</section>\n", "<section>new</section>\n") is None


def test_damage_the_edit_did_not_cause_does_not_block_it():
    broken = CUT + PAGE
    assert page_damage(broken, broken.replace("Sales", "Revenue")) is None
    assert page_damage(broken, PAGE) is None
    assert page_damage(broken, broken + PAGE) is not None
