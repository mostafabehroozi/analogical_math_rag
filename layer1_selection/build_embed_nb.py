"""Build embed_new_benchmarks_kaggle.ipynb from the repo's benchmark_embeddings_kaggle.ipynb.

Same recipe (both models, MathLeap split over both T4s, checked against the corpus files), only for the two
benchmarks without saved vectors, saved as notebook output; nothing is uploaded.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nb = json.loads((ROOT / "benchmark_embeddings_kaggle.ipynb").read_text(encoding="utf-8"))
cells = nb["cells"]


def src(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def replace(i, old, new):
    s = src(i)
    assert old in s, (i, old)
    put(i, s.replace(old, new))


put(0, """# Embeddings of Minerva Math and OlympiadBench (text-only) for both retrieval models

The repository's own embedding notebook (`benchmark_embeddings_kaggle.ipynb`), cut to the two benchmarks that have no
saved vectors yet: **minerva_math** (272) and **olympiadbench** (674). Same recipe: BERT with `SentenceTransformer`,
MathLeap-Qwen-8B in float16 with its layers split over **both T4s**, last-token pooling, 512 tokens. Two checks:
`numina_hard` rows must equal the published corpus embedding rows, and AIME 2026 must equal the vectors already saved
on Hugging Face. **Nothing is uploaded**: the folders are saved as notebook output (`/kaggle/working/benchmark_embeddings`).

**Run**: *GPU T4 x2*, *Internet on*, *Save & Run All*.
""")
replace(1, 'HF_TOKEN_DIRECT = ""  # paste a Hugging Face write token between the quotes to upload from here (or use the Kaggle secret HF_TOKEN)',
        'HF_TOKEN_DIRECT = ""  # not used: this run uploads nothing')
replace(1, 'REPO_BRANCH = "analogical-consistency"', 'REPO_BRANCH = "bge-m3-question-embeddings"  # has the Minerva / OlympiadBench loaders')
s = src(1)
start = s.index("BENCHMARKS = [")
end = s.index("\n", s.index("aime24"))
put(1, s[:start] + 'BENCHMARKS = ["numina_hard", "aime26", "minerva_math", "olympiadbench"]  # numina_hard and aime26 only for the checks' + s[end:])
replace(2, "HF_TOKEN = HF_TOKEN_DIRECT.strip() or None\nif not HF_TOKEN:", "HF_TOKEN = None  # public reads only; nothing is uploaded\nif False:")
replace(7, "if HF_TOKEN:", "if False:  # uploading would replace the manifest of every other benchmark")

check = '''# Check: AIME 2026 equals the vectors saved on Hugging Face (pinned revision of each model's folder)
from src.query_embeddings import load_saved_vectors
for name in MODELS:
    src_ = EMBEDDING_MODEL_PRESETS[name]["benchmark_embeddings_source"]
    saved = np.load(hf_hub_download(src_["repo_id"], f"{src_['folder']}/aime26.npy", repo_type="dataset",
                                    revision=src_["revision"]))
    saved_texts = json.load(open(hf_hub_download(src_["repo_id"], f"{src_['folder']}/aime26_texts.json",
                                                 repo_type="dataset", revision=src_["revision"]), encoding="utf-8"))
    assert saved_texts == TEXTS["aime26"], "AIME 2026 texts differ from the saved ones"
    cos = (unit(VECTORS[name]["aime26"]) * unit(saved)).sum(1)
    CHECKS[name]["aime26_vs_saved"] = {"cosine_min": float(cos.min()), "cosine_mean": float(cos.mean())}
    print(name, CHECKS[name]["aime26_vs_saved"])
    assert cos.min() > 0.99, f"{name}: new AIME 2026 vectors differ from the saved ones"
for name in MODELS:
    for b in ("minerva_math", "olympiadbench"):
        v = VECTORS[name][b]
        assert np.isfinite(v).all() and len(v) == len(TEXTS[b]), (name, b)
    print(name, "minerva_math", VECTORS[name]["minerva_math"].shape, "olympiadbench", VECTORS[name]["olympiadbench"].shape)
print(json.dumps(CHECKS, indent=1))
'''
cells.insert(7, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": check.splitlines(keepends=True)})
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
out = ROOT / "layer1_selection" / "embed_new_benchmarks_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
