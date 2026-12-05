"""Refresh the read-only Wikipedia cache for exactly the example species."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import URLError

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "dashboard/app.py"
parsed = ast.parse(SOURCE.read_text(encoding="utf-8"))
names = {"normalise_image_url", "shorten_text", "extract_article_content"}
definitions = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names]
definitions += [n for n in parsed.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "WIKIPEDIA_DETAIL_SECTIONS" for t in n.targets)]
exec(compile(ast.Module(body=definitions,type_ignores=[]), str(SOURCE), "exec"))

def wiki(params):
    url = "https://en.wikipedia.org/w/api.php?" + urlencode({"format":"json", **params})
    req = Request(url, headers={"User-Agent":"AudioMothDashboard-public-demo/1.0 (github.com/floriansmit/audiomoth-dashboard)"})
    with urlopen(req, timeout=16) as response:
        return json.load(response)

def profile(pair):
    species, page = pair
    details, range_url = {}, None
    revision = page.get("lastrevid")
    try:
        req = Request(page["fullurl"], headers={"User-Agent":"AudioMothDashboard-public-demo/1.0"})
        with urlopen(req, timeout=14) as response:
            details, range_url = extract_article_content(response.read().decode("utf-8"), max_characters=220)
    except URLError:
        pass
    return species, {"title":page["title"],"extract":shorten_text(page.get("extract"),350),
        "image_url":normalise_image_url(page.get("thumbnail",{}).get("source")),
        "range_map_url":normalise_image_url(range_url), "page_url":page["fullurl"],
        "details":details,"cached":True,"revision":revision}

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    names=sorted({row["CommonName"] for row in json.loads(a.snapshot.read_text())["detections"]})
    query=wiki({"action":"query","titles":"|".join(names),"redirects":1,
                "prop":"extracts|pageimages|info","exintro":1,"explaintext":1,"exlimit":"max",
                "inprop":"url","piprop":"thumbnail","pithumbsize":360})["query"]
    aliases={x["from"].casefold():x["to"].casefold()
             for x in query.get("normalized",[])+query.get("redirects",[])}
    pages={x["title"].casefold():x for x in query["pages"].values() if "missing" not in x}
    def resolve(name):
        key=name.casefold()
        for _ in range(8):
            if key not in aliases: break
            key=aliases[key]
        return pages[key]
    with ThreadPoolExecutor(max_workers=3) as pool:
        profiles=dict(pool.map(profile,[(n,resolve(n)) for n in names]))
    a.out.write_text(json.dumps(profiles,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Saved",len(profiles),"profiles")
