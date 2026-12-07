import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "321b1453a093b6ed637ddb765600dbdd288610c8"
GEMINI = "gemini-embedding-2"
SEED = 42

# The source notes use abbreviated career names in their cross-references.
ALIASES = {
    "agricultural-and-food-scientist": ["Agricultural Scientist", "Food Scientist"],
    "ai-and-data-scientist": ["AI/ML Engineer"],
    "animator-and-game-designer": ["Animator"],
    "architect-and-spatial-designer": ["Architect"],
    "biotechnologist-and-geneticist": ["Biotechnologist"],
    "chartered-accountant-and-auditor": ["Chartered Accountant"],
    "chef-and-culinary-arts-specialist": ["Chef"],
    "civil-and-structural-engineer": ["Civil Engineer", "Civil/Mechanical Diploma Engineer"],
    "civil-services-and-public-administrator": ["Civil Servant"],
    "commercial-pilot-and-aviation": ["Commercial Pilot", "Pilot"],
    "cybersecurity-and-ethical-hacker": ["Cybersecurity Analyst"],
    "dentist-and-oral-healthcare": ["Dentist"],
    "diplomat-and-international-relations": ["Diplomat"],
    "doctor-medicine-and-surgery": ["Doctor"],
    "economist-and-market-researcher": ["Economist"],
    "electrical-and-electronics-engineer": ["Electronics/IoT Engineer"],
    "entrepreneur-and-startup-founder": ["Entrepreneur"],
    "environmental-and-climate-scientist": ["Environmental Scientist"],
    "fashion-and-textile-designer": ["Fashion Designer"],
    "filmmaker-and-video-editor": ["Filmmaker", "Film Editor"],
    "forensic-scientist-and-crime-analyst": ["Forensic Scientist", "Forensic Analyst"],
    "graphic-designer-and-illustrator": ["Graphic Designer", "Illustrator"],
    "hotel-and-hospitality-manager": ["Hotel Manager"],
    "human-resources-and-talent-lead": ["HR Specialist"],
    "interior-and-industrial-product-designer": ["Interior Designer", "Industrial Product Designer"],
    "investment-banker-and-financial-analyst": ["Investment Banker", "Financial Analyst"],
    "lawyer-and-legal-advocate": ["Lawyer"],
    "marketing-and-brand-strategist": ["Brand Strategist", "Marketing Strategist"],
    "mechanical-and-automotive-engineer": ["Mechanical Engineer", "Civil/Mechanical Diploma Engineer"],
    "merchant-navy-and-marine-officer": ["Merchant Navy Officer"],
    "nutritionist-and-dietitian": ["Nutritionist"],
    "physiotherapist-and-sports-rehab": ["Physiotherapist"],
    "psychologist-and-mental-health-counselor": ["Psychologist", "Organizational Psychologist"],
    "public-policy-and-social-worker": ["Social Worker", "Public Policy Analyst", "Public Policy Advisor"],
    "robotics-and-automation-engineer": ["Robotics Engineer"],
    "software-and-web-developer": ["Software Developer", "Frontend Developer"],
    "supply-chain-and-operations-manager": ["Operations Manager"],
    "teacher-professor-and-educator": ["Educator"],
    "ui-ux-and-digital-product-designer": ["UI/UX Designer"],
    "veterinarian-and-animal-care": ["Veterinarian"],
    "writer-author-and-journalist": ["Writer", "Journalist"],
}


def title_for(stem):
    acronyms = {word.lower(): word for word in ("AI", "UI", "UX", "PCM", "PCB")}
    title = " ".join(acronyms.get(word, word if word == "and" else word.title()) for word in stem.split("-"))
    return title.replace("UI UX", "UI/UX")


def name_key(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def read_notes(folder):
    notes = []
    for path in sorted(folder.glob("*.md")):
        summary_lines, fields = [], {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            label, separator, value = line.partition(":")
            if separator and re.fullmatch(r"[A-Za-z0-9 ]{1,32}", label) and value.strip():
                fields[label] = value.strip()
            else:
                summary_lines.append(line.lstrip("# "))
        if not summary_lines and not fields:
            continue
        is_guide = path.stem.startswith("stream-guide-")
        title = title_for(path.stem.removeprefix("stream-guide-"))
        notes.append({"id": path.stem, "title": title, "type": "guide" if is_guide else "career",
                      "summary": " ".join(summary_lines), "fields": fields})

    lookup = {}
    for note in notes:
        for name in [note["title"], *ALIASES.get(note["id"], [])]:
            lookup.setdefault(name_key(name), []).append(note["id"])
    for note in notes:
        related = note["fields"].pop("Connects To" if note["type"] == "guide" else "Related Paths", "")
        note["references"] = [
            {"label": label, "targets": list(dict.fromkeys(
                target for target in lookup.get(name_key(label), []) if target != note["id"]
            ))}
            for item in related.rstrip(".").split(",") if (label := item.strip())
        ]
    return notes


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def model_file(name):
    path = CACHE / "minilm" / Path(name).name
    if not path.is_file():
        print(f"Downloading MiniLM {path.name} ...", flush=True)
        url = f"https://huggingface.co/{MINILM}/resolve/{MINILM_REVISION}/{name}"
        with urlopen(url, timeout=90) as response:
            atomic_write(path, lambda handle: shutil.copyfileobj(response, handle))
    return path


def local_embeddings(texts):
    from onnxruntime import InferenceSession, SessionOptions
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    options = SessionOptions()
    options.intra_op_num_threads = 2
    model = InferenceSession(str(model_file("onnx/model.onnx")), options, providers=["CPUExecutionProvider"])
    for start in range(0, len(texts), 12):
        encoded = tokenizer.encode_batch(texts[start:start + 12])
        mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
        inputs = {
            "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in encoded], dtype=np.int64),
        }
        hidden = model.run(["last_hidden_state"], inputs)[0]
        weights = mask[..., None].astype(np.float32)
        yield from (hidden * weights).sum(axis=1) / weights.sum(axis=1)


def gemini_embeddings(texts):
    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY before using --provider gemini.")
    with genai.Client(api_key=key) as client:
        for start in range(0, len(texts), 12):
            contents = [types.Content(parts=[types.Part.from_text(text=f"task: clustering | query: {text}")])
                        for text in texts[start:start + 12]]
            result = client.models.embed_content(model=GEMINI, contents=contents)
            if len(result.embeddings or []) != len(contents):
                raise ValueError("Gemini did not return a separate embedding for every note.")
            yield from (item.values for item in result.embeddings)


def embed_notes(notes, provider):
    version = GEMINI if provider == "gemini" else f"{MINILM}@{MINILM_REVISION}"
    components = []
    for note in notes:
        detail = note["fields"].get("What You Do", note["fields"].get("Best Fit", ""))
        related = ", ".join(reference["label"] for reference in note["references"])
        components.append((note["summary"] or detail or note["title"], note["title"], related))
    texts = dict.fromkeys(text for parts in components for text in parts if text)
    paths = {text: CACHE / "embeddings" / f'{hashlib.sha256(f"{version}\n{text}".encode()).hexdigest()}.npy'
             for text in texts}
    pending = {path: text for text, path in paths.items() if not path.is_file()}
    if pending:
        print(f"Embedding {len(pending)} note fields with {provider} ...", flush=True)
        embed = gemini_embeddings if provider == "gemini" else local_embeddings
        for path, vector in zip(pending, embed(list(pending.values())), strict=True):
            array = np.asarray(vector, dtype=np.float32)
            if array.ndim != 1 or not np.isfinite(array).all() or not np.any(array):
                raise ValueError("The embedding provider returned an invalid vector.")
            atomic_write(path, lambda handle: np.save(handle, array, allow_pickle=False))
    vectors = dict(zip(paths, normalize(np.stack([np.load(path, allow_pickle=False) for path in paths.values()]))))
    # Summaries set the topic. Titles and authored career links add context.
    embeddings = [vectors[summary] + .25 * vectors[title] + (.30 * vectors[related] if related else 0.0)
                  for summary, title, related in components]
    return normalize(np.stack(embeddings)), version


def base_layout(embeddings):
    count = len(embeddings)
    if count >= 5:
        from umap import UMAP

        coords = UMAP(n_components=3, n_neighbors=min(8, count - 1), min_dist=0.24, metric="cosine",
                      random_state=SEED, n_jobs=1, compatibility_layout=True).fit_transform(embeddings)
    elif count > 1:
        coords = PCA(n_components=min(3, count - 1)).fit_transform(embeddings)
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))
    else:
        coords = np.zeros((1, 3))
    coords -= coords.mean(axis=0)
    return coords * (8.0 / max(float(np.linalg.norm(coords, axis=1).max()), 1e-8))


def find_clusters(embeddings, careers, count):
    if not careers:
        return [], None
    career_vectors = embeddings[careers]
    kmeans = KMeans(n_clusters=min(len(careers), count), random_state=SEED, n_init=20).fit(career_vectors)
    groups = []
    for label in np.unique(kmeans.labels_):
        local_indices = np.flatnonzero(kmeans.labels_ == label)
        nearest = np.linalg.norm(career_vectors[local_indices] - kmeans.cluster_centers_[label], axis=1).argmin()
        groups.append((careers[local_indices[nearest]], [careers[i] for i in local_indices]))
    score = None
    if 1 < len(groups) < len(careers):
        score = float(silhouette_score(career_vectors, kmeans.labels_, metric="cosine"))
    return sorted(groups), score


def decentralized_layout(notes, coords, groups):
    positions = coords.copy()
    if not groups:
        return positions
    centers = np.array([coords[members].mean(axis=0) for _, members in groups])
    angles = np.arctan2(centers[:, 1], centers[:, 0])
    ranks = np.argsort(np.argsort(angles, kind="stable"), kind="stable")
    for index, (_, members) in enumerate(groups):
        angle = 2 * np.pi * ranks[index] / len(groups) + np.pi / 2
        center = np.array([6.5 * np.cos(angle), 5.5 * np.sin(angle), centers[index, 2] * 0.45])
        if len(groups) == 1:
            center = np.zeros(3)
        offsets = coords[members] - centers[index]
        scale = max(float(np.linalg.norm(offsets, axis=1).max()), 2.0)
        positions[members] = center + offsets * (2.0 / scale)
    index_for = {note["id"]: index for index, note in enumerate(notes)}
    guides = [index for index, note in enumerate(notes) if note["type"] == "guide"]
    for guide_index, index in enumerate(guides):
        angle = 2 * np.pi * guide_index / len(guides) + np.pi / 4
        anchor = np.array([2.6 * np.cos(angle), 2.3 * np.sin(angle), 0.7])
        targets = [index_for[target] for reference in notes[index]["references"]
                   for target in reference["targets"] if notes[index_for[target]]["type"] == "career"]
        positions[index] = anchor * 0.8 + positions[targets].mean(axis=0) * 0.2 if targets else anchor
    return positions


def build_graph(notes, embeddings, model, count, compare):
    similarity = embeddings @ embeddings.T
    medoid = int(similarity.sum(axis=1).argmax())
    centralized = [(medoid, index) for index in range(len(notes)) if index != medoid]
    neighbors = similarity.copy()
    np.fill_diagonal(neighbors, -np.inf)
    distributed = {tuple(sorted((index, int(other)))) for index in range(len(notes))
                   for other in np.argsort(-neighbors[index], kind="stable")[:min(2, len(notes) - 1)]}
    careers = [index for index, note in enumerate(notes) if note["type"] == "career"]
    groups, score = find_clusters(embeddings, careers, count)
    decentralized = [(hub, index) for hub, members in groups for index in members if index != hub]
    cluster_for = {index: group for group, (_, members) in enumerate(groups) for index in members}
    hubs = {hub for hub, _ in groups}
    coords = base_layout(embeddings)
    clustered = decentralized_layout(notes, coords, groups)

    if compare:
        for k in (3, 5, 6):
            comparison, value = (groups, score) if k == count else find_clusters(embeddings, careers, k)
            metric = f"{value:.3f}" if value is not None else "n/a"
            print(f"K={k} | cosine silhouette {metric} | sizes {[len(members) for _, members in comparison]}")
            for hub, _ in comparison:
                print(f"  {notes[hub]['title']}")

    return {
        "model": model,
        "nodes": [{**note, "pos": coords[i].round(5).tolist(),
                   "decentralizedPos": clustered[i].round(5).tolist(), "isMedoid": i == medoid,
                   "isHub": i in hubs, "cluster": cluster_for.get(i)} for i, note in enumerate(notes)],
        "clusters": [{"hub": notes[hub]["id"], "size": len(members)} for hub, members in groups],
        "topologies": {mode: [[notes[a]["id"], notes[b]["id"]] for a, b in pairs] for mode, pairs in (
            ("centralized", centralized), ("decentralized", decentralized), ("distributed", sorted(distributed)),
        )},
    }


def main():
    parser = argparse.ArgumentParser(description="Build the 3D career graph from Markdown notes.")
    parser.add_argument("--notes", type=Path, default=ROOT / "notes")
    parser.add_argument("--output", type=Path, default=ROOT / "web/public/graph_data.json")
    parser.add_argument("--clusters", type=int, default=6, help="K-Means cluster count (default: 6)")
    parser.add_argument("--provider", choices=("local", "gemini"), default="local")
    parser.add_argument("--compare", action="store_true", help="Print diagnostics for 3, 5 and 6 clusters")
    args = parser.parse_args()
    if args.clusters < 1:
        parser.error("--clusters must be at least 1")
    try:
        notes = read_notes(args.notes)
        if not notes:
            raise ValueError(f"No nonempty Markdown notes found in {args.notes}")
        with threadpool_limits(limits=2):
            embeddings, model = embed_notes(notes, args.provider)
            graph = build_graph(notes, embeddings, model, args.clusters, args.compare)
        atomic_write(args.output, lambda handle: handle.write(
            (json.dumps(graph, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        ))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Graph build failed: {error}\n")
    print(f"Wrote {len(notes)} nodes and {len(graph['clusters'])} clusters to {args.output}")


if __name__ == "__main__":
    main()
