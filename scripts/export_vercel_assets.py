"""Export FAISS hardware glossary vectors and RandomForest price trees to lightweight JSON assets for Vercel Serverless."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import (  # noqa: E402
    EMBEDDING_MODEL,
    FAISS_DIR_PATH,
    PRICE_MODEL_PATH,
    USED_GADGETS_CSV_PATH,
    get_gemini_api_key,
)


def export_faiss_glossary() -> Path:
    get_gemini_api_key()
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    store = FAISS.load_local(
        str(FAISS_DIR_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    index = store.index
    n_docs = index.ntotal
    chunks = []
    for pos in range(n_docs):
        doc_id = store.index_to_docstore_id[pos]
        doc = store.docstore.search(doc_id)
        vec = index.reconstruct(pos)
        chunks.append(
            {
                "id": str(doc_id),
                "content": doc.page_content.strip(),
                "source": str(doc.metadata.get("source", "panduan_hardware.pdf")),
                "page": int(doc.metadata.get("page", 0)),
                "embedding": [round(float(x), 7) for x in vec],
            }
        )

    out_path = ROOT / "data" / "processed" / "glossary_vectors.json"
    out_path.write_text(json.dumps({"model": EMBEDDING_MODEL, "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(chunks)} FAISS chunks -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


def export_random_forest() -> Path:
    pipeline = joblib.load(PRICE_MODEL_PATH)
    preprocessor = pipeline.named_steps["preprocessor"]
    rf = pipeline.named_steps["regressor"]

    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_features = ["category", "brand", "condition"]
    num_features = ["release_year", "ram_gb", "storage_gb", "cpu_tier", "battery_health", "device_age"]

    categories = [list(map(str, cats)) for cats in cat_encoder.categories_]

    trees = []
    for est in rf.estimators_:
        t = est.tree_
        trees.append(
            {
                "children_left": [int(x) for x in t.children_left],
                "children_right": [int(x) for x in t.children_right],
                "feature": [int(x) for x in t.feature],
                "threshold": [round(float(x), 6) for x in t.threshold],
                "value": [round(float(v[0][0]), 4) for v in t.value],
            }
        )

    df = pd.read_csv(USED_GADGETS_CSV_PATH)
    X = df[cat_features + num_features]
    y = df["used_price_idr"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    y_pred = pipeline.predict(X_test)
    metrics = {
        "r2": round(float(r2_score(y_test, y_pred)), 4),
        "mae_idr": int(round(float(mean_absolute_error(y_test, y_pred)))),
        "rmse_idr": int(round(float(np.sqrt(mean_squared_error(y_test, y_pred))))),
        "used_dataset_rows": int(len(df)),
    }

    payload = {
        "cat_features": cat_features,
        "num_features": num_features,
        "categories": categories,
        "metrics": metrics,
        "trees": trees,
    }
    out_path = ROOT / "models" / "used_price_trees.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    # Verify exact prediction parity against scikit-learn on all rows
    max_diff = 0.0
    for _, row in df.iterrows():
        vec: list[float] = []
        for col, cats in zip(cat_features, categories):
            val = str(row[col])
            for c in cats:
                vec.append(1.0 if val == c else 0.0)
        for col in num_features:
            vec.append(float(row[col]))

        preds = []
        for tr in trees:
            node = 0
            cl = tr["children_left"]
            cr = tr["children_right"]
            feat = tr["feature"]
            thr = tr["threshold"]
            while cl[node] != -1:
                if vec[feat[node]] <= thr[node]:
                    node = cl[node]
                else:
                    node = cr[node]
            preds.append(tr["value"][node])
        lite_pred = sum(preds) / len(preds)
        sk_pred = float(pipeline.predict(pd.DataFrame([row[cat_features + num_features].to_dict()]))[0])
        max_diff = max(max_diff, abs(lite_pred - sk_pred))

    print(
        f"Exported {len(trees)} trees -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB), "
        f"max_diff_vs_sklearn={max_diff:.6f} IDR"
    )
    assert max_diff < 1.0, f"Parity check failed: {max_diff}"
    return out_path


if __name__ == "__main__":
    export_faiss_glossary()
    export_random_forest()
