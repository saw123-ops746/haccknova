"""CLI pipeline runner for STYLE WEAVER (resumable, cached, 100% free local execution)."""

from __future__ import annotations

import argparse
import json

from src.agents import StyleWeaverOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STYLE WEAVER local AI pipeline.")
    parser.add_argument("--max-images", type=int, default=300, help="Max images to download/validate (0 = all).")
    parser.add_argument("--max-embeddings", type=int, default=300, help="Max valid images to encode with FashionCLIP (0 = all).")
    parser.add_argument("--max-colors", type=int, default=200, help="Max valid images for dominant colour extraction.")
    parser.add_argument("--max-captions", type=int, default=20, help="Max valid images for BLIP captioning.")
    parser.add_argument("--clusters", type=int, default=8, help="Number of K-Means clusters.")
    parser.add_argument("--skip-download", action="store_true", help="Only validate already downloaded images.")
    args = parser.parse_args()

    orch = StyleWeaverOrchestrator()

    print("1/6 DataPrepAgent...")
    print(json.dumps(orch.run_data_prep(), indent=2))

    print("2/6 ImageValidationAgent...")
    img_limit = None if args.max_images == 0 else args.max_images
    print(json.dumps(orch.run_image_validation(download_missing=not args.skip_download, max_items=img_limit), indent=2))

    print("3/6 EmbeddingAgent (FashionCLIP + FAISS)...")
    emb_limit = None if args.max_embeddings == 0 else args.max_embeddings
    print(json.dumps(orch.run_embeddings(max_items=emb_limit), indent=2))

    print("4/6 ColorAgent...")
    print(json.dumps(orch.run_color_extraction(max_items=args.max_colors, resume=True), indent=2))

    print("5/6 CaptioningAgent (BLIP + Hashtags)...")
    print(json.dumps(orch.run_captioning(max_items=args.max_captions, resume=True), indent=2))

    print("6/6 ClusteringAgent & TrendAgent...")
    print(json.dumps(orch.run_clustering(n_clusters=args.clusters), indent=2))
    print(json.dumps(orch.run_trends_and_forecast(), indent=2))


if __name__ == "__main__":
    main()
