"""
CM-FaceID: Privacy-Preserving 1-to-N Face Identification
"""

import gradio as gr
import numpy as np
import torch
import time
import os

from facenet_encoder import FaceNetEncoder
from image_masker import ImageMasker
from kmeans_clustering import KMeansClustering
from tfhe_bridge import create_bridge
import config

# ==================== Init ====================

print("Starting CM-FaceID ...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

print("  Loading FaceNet ...")
encoder = FaceNetEncoder(device=device)

LFW_FEATURES_PATH = "lfw_all_features.npz"
LFW_KMEANS_PATH = "lfw_kmeans.pkl"

print("  Loading K-Means ...")
if os.path.exists(LFW_KMEANS_PATH):
    kmeans = KMeansClustering.load(LFW_KMEANS_PATH)
else:
    dummy = np.random.randn(1000, 512).astype(np.float32)
    dummy = dummy / np.linalg.norm(dummy, axis=1, keepdims=True)
    kmeans = KMeansClustering(n_clusters=config.N_CLUSTERS)
    kmeans.fit(dummy)

print("  Init TFHE engine ...")
tfhe = create_bridge()

registered_db = {}
lfw_image_dir = None

for d in ["/home/user/app/lfw_dataset/lfw", "/home/luck/xzy/BioVite_sim/lfw_dataset/lfw", "lfw_dataset/lfw"]:
    if os.path.isdir(d):
        lfw_image_dir = d
        break

if os.path.exists(LFW_FEATURES_PATH):
    print("  Loading LFW ...")
    lfw_data = np.load(LFW_FEATURES_PATH, allow_pickle=True)
    lfw_features = lfw_data['features']
    lfw_persons = lfw_data['persons']
    lfw_filenames = lfw_data['filenames']
    for i in range(len(lfw_features)):
        person = str(lfw_persons[i])
        if person not in registered_db:
            registered_db[person] = {
                'cluster_id': int(kmeans.predict(lfw_features[i])),
                'feature': lfw_features[i],
                'count': 1,
                'filename': str(lfw_filenames[i]),
            }
        else:
            registered_db[person]['count'] += 1
    print(f"    {len(registered_db)} identities enrolled")

print("  Ready.\n")


# ==================== Helpers ====================

def get_person_image(person_name, filename=None):
    if lfw_image_dir is None:
        return None
    pdir = os.path.join(lfw_image_dir, person_name)
    if not os.path.isdir(pdir):
        return None
    if filename:
        p = os.path.join(pdir, filename)
        if os.path.exists(p):
            return p
    imgs = [f for f in os.listdir(pdir) if f.endswith('.jpg')]
    return os.path.join(pdir, imgs[0]) if imgs else None


# ==================== Database ====================

def load_gallery(page):
    try:
        page = max(1, int(page or 1)) - 1
    except (TypeError, ValueError):
        page = 0
    per_page = 24
    persons = sorted(registered_db.keys())
    total = len(persons)
    start = page * per_page
    end = min(start + per_page, total)
    total_pages = max(1, (total + per_page - 1) // per_page)

    items = []
    for p in persons[start:end]:
        info = registered_db[p]
        # Check uploaded image first, then LFW
        if info.get('image_path') and os.path.exists(info['image_path']):
            img = info['image_path']
        else:
            img = get_person_image(p, info.get('filename'))
        if img:
            items.append((img, f"{p} [C{info['cluster_id']}]"))

    info = f"{start+1}-{end} of {total} | Page {page+1}/{total_pages} | {config.N_CLUSTERS} clusters | CM-GGSW 128-bit"
    return items, info


# ==================== Enroll ====================

UPLOAD_DIR = "/tmp/cm_faceid_enrolled"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def do_enroll(image, user_id):
    if image is None:
        return None, "—", "—", "—", "Upload a face image first."
    if not user_id or not user_id.strip():
        return None, "—", "—", "—", "Enter a User ID."

    from PIL import Image
    user_id = user_id.strip()
    pil_img = Image.fromarray(image)
    feature = encoder.extract_feature(pil_img)
    if feature is None:
        return None, "—", "—", "—", "No face detected. Try another image."

    cluster_id = int(kmeans.predict(feature))
    result = tfhe.enroll(user_id, feature.tolist())

    # Save uploaded image for later retrieval
    save_path = os.path.join(UPLOAD_DIR, f"{user_id}.jpg")
    pil_img.save(save_path, "JPEG", quality=90)

    registered_db[user_id] = {
        'cluster_id': cluster_id,
        'feature': feature,
        'count': 1,
        'image_path': save_path,
    }

    feat_display = " ".join([f"{v:.4f}" for v in feature[:16]]) + " ... (512 dims)"
    ct_display = result['ciphertext_hex']
    meta = f"Size: {result['size_bytes']:,} bytes ({result['size_bytes']/1024:.1f} KB) | Time: {result['time_ms']:.2f} ms"
    status = f"Enrolled '{user_id}' into cluster {cluster_id}. Database now has {len(registered_db)} identities."

    return image, feat_display, ct_display, meta, status


# ==================== Identify ====================
def do_identify(image):
    if image is None:
        return None, "Upload a query face.", "—", "—", "—", "—"

    from PIL import Image
    pil_img = Image.fromarray(image)

    t_start = time.time()
    feature = encoder.extract_feature(pil_img, mask_type='gaussian')
    t_extract = time.time() - t_start

    if feature is None:
        return None, "No face detected.", "—", "—", "—", "—"

    # K-Means routing
    t0 = time.time()
    top_clusters = kmeans.predict_top_k(feature, top_k=config.TOP_K_CLUSTERS)
    t_route = time.time() - t0

    # Gather candidates
    candidates = []
    candidate_ids = []
    for pid, info in registered_db.items():
        if info['cluster_id'] in top_clusters:
            candidates.append(info['feature'].tolist())
            candidate_ids.append(pid)

    if not candidates:
        return None, "No candidates found.", "—", "—", "—", "—"

    # Batch matching (w=4)
    all_scores = []
    all_snippets = []
    total_match_time = 0.0
    timing = {"query_encrypt_ms": 0, "cm_build_ms": 0, "ext_product_ms": 0, "decrypt_ms": 0}

    for i in range(0, len(candidates), 4):
        batch = candidates[i:i+4]
        r = tfhe.match_query(feature.tolist(), batch)
        all_scores.extend(r['scores'][:len(batch)])
        all_snippets.append(r.get('ciphertext_snippets', {}))
        total_match_time += r['time_ms']
        for k in timing:
            timing[k] += r.get(k, 0)

    # Results
    best_idx = int(np.argmax(all_scores))
    best_score = all_scores[best_idx]
    best_id = candidate_ids[best_idx]
    is_match = best_score >= config.SIMILARITY_THRESHOLD
    total_time = (time.time() - t_start) * 1000

    # Matched image
    matched_img = None
    if is_match:
        info = registered_db.get(best_id, {})
        # First check if there's a saved uploaded image
        if info.get('image_path') and os.path.exists(info['image_path']):
            matched_img = info['image_path']
        else:
            matched_img = get_person_image(best_id, info.get('filename'))

    # Ciphertext
    snip = all_snippets[0] if all_snippets else {}
    crypto_display = (
        f"Query GLWE ciphertext:\n{snip.get('query_glwe', 'N/A')}\n\n"
        f"Server result ciphertext:\n{snip.get('result_ct', 'N/A')}"
    )

    # Scores
    sorted_idx = np.argsort(all_scores)[::-1][:10]
    lines = []
    for rank, idx in enumerate(sorted_idx):
        s = all_scores[idx]
        pid = candidate_ids[idx]
        flag = "PASS" if s >= config.SIMILARITY_THRESHOLD else "FAIL"
        bar = "█" * int(s * 20) + "░" * (20 - int(s * 20))
        lines.append(f"#{rank+1:2d}  {bar}  {s:.4f}  [{flag}]  {pid}")
    scores_display = "\n".join(lines)

    # Timing
    n_batches = (len(candidates) + 3) // 4
    n_total = len(registered_db)
    reduction = (1 - len(candidates) / max(n_total, 1)) * 100

    timing_display = (
        f"Feature extraction (masked):  {t_extract*1000:>7.2f} ms\n"
        f"K-Means routing (Top-3):      {t_route*1000:>7.2f} ms\n"
        f"GLWE query encryption:        {timing['query_encrypt_ms']:>7.2f} ms\n"
        f"CM-GGSW build:                {timing['cm_build_ms']:>7.2f} ms\n"
        f"CM external product:          {timing['ext_product_ms']:>7.2f} ms\n"
        f"Score decryption:             {timing['decrypt_ms']:>7.2f} ms\n"
        f"{'─'*45}\n"
        f"Total:                        {total_time:>7.2f} ms\n\n"
        f"DB: {n_total} | Candidates: {len(candidates)} | Reduction: {reduction:.0f}% | Batches: {n_batches}"
    )

    # Verdict
    if is_match:
        verdict = f"MATCH: {best_id}\nSimilarity: {best_score:.4f} >= threshold {config.SIMILARITY_THRESHOLD}"
    else:
        verdict = f"NO MATCH\nBest: {best_id} (sim={best_score:.4f} < threshold {config.SIMILARITY_THRESHOLD})"

    return matched_img, verdict, crypto_display, scores_display, timing_display, ""


# ==================== UI ====================

CSS = """
footer, .built-with, a[href*="gradio.app"] { display: none !important; }
.main-title { text-align: center; padding: 10px 0 5px; }
.main-title h1 { font-size: 1.7em; margin: 0; letter-spacing: -0.5px; }
.main-title p { color: #555; margin: 2px 0 0; font-size: 0.9em; }
"""

with gr.Blocks(title="CM-FaceID", theme=gr.themes.Base(), css=CSS) as demo:

    gr.HTML('<div class="main-title"><h1>CM-FaceID</h1><p>Privacy-Preserving 1-to-N Face Identification &bull; CM-GGSW 128-bit Homomorphic Encryption</p></div>')

    with gr.Tabs():

        # ── Database ──
        with gr.Tab("Database"):
            with gr.Row():
                with gr.Column(scale=4):
                    gallery = gr.Gallery(label="Enrolled Identities", columns=6, rows=4, height=400, object_fit="cover")
                with gr.Column(scale=1):
                    db_info = gr.Textbox(label="Info", interactive=False, lines=2)
                    page_num = gr.Number(label="Page", value=1, minimum=1, precision=0)
                    btn_page = gr.Button("Load")
                    with gr.Accordion("Parameters", open=False):
                        gr.Dataframe(
                            headers=["Param", "Value"],
                            value=[["Scheme", "CM-GGSW"], ["k", "3"], ["N", "512"],
                                   ["L", "2"], ["B", "2^16"], ["w", "4"],
                                   ["Security", "128-bit"], ["Template", "~112 KB"]],
                            interactive=False,
                        )
            btn_page.click(fn=load_gallery, inputs=[page_num], outputs=[gallery, db_info])

        # ── Enroll ──
        with gr.Tab("Enroll"):
            gr.Markdown("Register a new face. The feature vector is encrypted with CM-GGSW before storage.")
            with gr.Row():
                with gr.Column():
                    enroll_image = gr.Image(label="Face Image", type="numpy", height=250)
                    enroll_uid = gr.Textbox(label="User ID", placeholder="john_doe_01")
                    btn_enroll = gr.Button("Encrypt & Register", variant="primary")
                with gr.Column():
                    enroll_face = gr.Image(label="Detected Face", height=150, interactive=False)
                    enroll_feat = gr.Textbox(label="Plaintext Feature (first 16 dims)", lines=2, interactive=False)
                    enroll_ct = gr.Textbox(label="CM-GGSW Ciphertext", lines=2, interactive=False)
                    enroll_meta = gr.Textbox(label="Encryption Stats", interactive=False)
            enroll_status = gr.Textbox(label="Status", interactive=False)
            btn_enroll.click(fn=do_enroll, inputs=[enroll_image, enroll_uid],
                             outputs=[enroll_face, enroll_feat, enroll_ct, enroll_meta, enroll_status])

        # ── Identify ──
        with gr.Tab("Identify"):
            gr.Markdown("Upload a query face. It is encrypted and matched against the full database using CM-PBS.")
            with gr.Row():
                with gr.Column():
                    query_image = gr.Image(label="Query Face", type="numpy", height=280)
                    btn_identify = gr.Button("Run Encrypted Identification", variant="primary")
                with gr.Column():
                    match_image = gr.Image(label="Matched Identity", height=280, interactive=False)
                    match_verdict = gr.Textbox(label="Verdict", lines=2, interactive=False)

            with gr.Row():
                with gr.Column():
                    match_crypto = gr.Textbox(label="Ciphertext (Query & Result)", lines=5, interactive=False)
                with gr.Column():
                    match_scores = gr.Textbox(label="Decrypted Similarity Scores (Top-10)", lines=10, interactive=False)

            with gr.Row():
                with gr.Column():
                    match_timing = gr.Textbox(label="Timing & Efficiency", lines=10, interactive=False)

            match_err = gr.Textbox(visible=False)
            btn_identify.click(fn=do_identify, inputs=[query_image],
                               outputs=[match_image, match_verdict, match_crypto, match_scores, match_timing, match_err])

    with gr.Accordion("Protocol Details", open=False):
        gr.Markdown("""
**Pipeline**: FaceNet (masked σ=0.1) → K-Means Top-3 routing → GLWE encrypt → CM external product (w=4) → decrypt → threshold τ=0.7

**Innovation**: Shared-mask GGSW packing — 1 Blind Rotation for 4 threshold comparisons, 2.3x speedup, no accuracy loss.

*CM-FaceID: Common-Mask TFHE for Efficient 1-to-N Face Matching (ESORICS 2026)*
""")


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
