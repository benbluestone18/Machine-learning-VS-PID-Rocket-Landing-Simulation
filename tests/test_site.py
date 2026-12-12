"""The project website must show exactly the published 3D results."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE_NAMES = {"PID": "PID 3D", "AI, standard practice": "ML 3D, standard practice",
              "AI, 30% hard practice": "ML 3D, 30% hard practice"}


def published_rows():
    rows = {}
    for line in (ROOT / "results" / "comparison3d.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 7 and cells[0] in ("standard", "hard"):
            landed = re.search(r"\((\d+/\d+)\)", cells[2]).group(1).replace("/", " / ")
            touchdown = cells[3].split("/")[0].strip()
            rows[(cells[0], cells[1])] = [landed, touchdown, cells[4], cells[5]]
    return rows


def site_rows():
    html = (ROOT / "docs" / "index.html").read_text()
    rows = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr)]
        if len(cells) == 6:
            rows[(cells[0].lower(), SITE_NAMES[cells[1]])] = cells[2:]
    return rows


def test_site_table_matches_published_results():
    published = published_rows()
    assert len(published) == 6
    assert site_rows() == published
