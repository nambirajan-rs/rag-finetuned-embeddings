"""Injects results/*.json into docs/guide_template.html -> docs/guide.html"""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
t = (ROOT / "docs" / "guide_template.html").read_text(encoding="utf-8")
run = (ROOT / "results" / "run_results.json").read_text(encoding="utf-8")
g = ROOT / "results" / "gemini_answers.json"
gem = g.read_text(encoding="utf-8") if g.exists() else "null"
safe = lambda s: json.dumps(json.loads(s), separators=(",", ":")).replace("</", "<\\/")
t = t.replace("/*RUN*/null", safe(run)).replace("/*GEM*/null", safe(gem))
(ROOT / "docs" / "guide.html").write_text(t, encoding="utf-8")
print("wrote docs/guide.html", len(t) // 1024, "KB")
