#!/usr/bin/env python3
"""
Setup Label Studio project with storage and import tasks via API.

Usage:
    1. Edit scripts/.env and set LABEL_STUDIO_API_KEY
    2. python setup_labelstudio.py

To get your API key:
    1. Open Label Studio (http://localhost:8080)
    2. Click your user icon (top right) > Account & Settings
    3. Copy the Access Token
"""

import argparse
import json
import os
import requests
from pathlib import Path

from dotenv import load_dotenv

# Load .env from scripts directory
load_dotenv(Path(__file__).parent / ".env")

DEFAULT_URL = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080")
DEFAULT_API_KEY = os.getenv("LABEL_STUDIO_API_KEY", "")
SCHEMA_PATH = Path(__file__).parent.parent / "reference" / "annotations_schema.xml"
IMPORT_JSON_PATH = Path(__file__).parent.parent / "labelstudio_import.json"
LOCAL_STORAGE_PATH = "/label-studio/data/images"  # Container path


def create_project(api_key: str, base_url: str, title: str = "Floorplan Annotation") -> int:
    """Create a new project and return its ID."""

    # Load labeling schema
    with open(SCHEMA_PATH) as f:
        label_config = f.read()

    response = requests.post(
        f"{base_url}/api/projects",
        headers={"Authorization": f"Token {api_key}"},
        json={
            "title": title,
            "label_config": label_config,
        }
    )
    response.raise_for_status()

    project_id = response.json()["id"]
    print(f"Created project '{title}' (ID: {project_id})")
    return project_id


def setup_local_storage(api_key: str, base_url: str, project_id: int) -> int:
    """Configure local file storage for the project."""

    response = requests.post(
        f"{base_url}/api/storages/localfiles",
        headers={"Authorization": f"Token {api_key}"},
        json={
            "project": project_id,
            "title": "Local Images",
            "path": LOCAL_STORAGE_PATH,
            "use_blob_urls": True,
            "regex_filter": ".*\\.png$",
        }
    )
    response.raise_for_status()

    storage_id = response.json()["id"]
    print(f"Created local storage (ID: {storage_id}) at {LOCAL_STORAGE_PATH}")
    return storage_id


def sync_storage(api_key: str, base_url: str, storage_id: int):
    """Sync the storage to discover files."""

    response = requests.post(
        f"{base_url}/api/storages/localfiles/{storage_id}/sync",
        headers={"Authorization": f"Token {api_key}"},
    )
    response.raise_for_status()
    print(f"Synced storage, imported tasks")


def import_tasks(api_key: str, base_url: str, project_id: int):
    """Import tasks from JSON file."""

    with open(IMPORT_JSON_PATH) as f:
        tasks = json.load(f)

    response = requests.post(
        f"{base_url}/api/projects/{project_id}/import",
        headers={"Authorization": f"Token {api_key}"},
        json=tasks,
    )
    response.raise_for_status()

    print(f"Imported {len(tasks)} tasks")


def main():
    parser = argparse.ArgumentParser(description="Setup Label Studio project via API")
    parser.add_argument("--api-key", "-k", default=DEFAULT_API_KEY, help="Label Studio API key (or set in .env)")
    parser.add_argument("--title", "-t", default="Floorplan Annotation", help="Project title")
    parser.add_argument("--url", "-u", default=DEFAULT_URL, help="Label Studio URL")
    parser.add_argument("--sync-only", action="store_true", help="Only sync storage (use existing project)")
    parser.add_argument("--project-id", "-p", type=int, help="Existing project ID (for sync-only)")

    args = parser.parse_args()
    base_url = args.url

    if not args.api_key:
        print("Error: API key required. Set LABEL_STUDIO_API_KEY in scripts/.env or pass --api-key")
        return

    try:
        if args.sync_only:
            if not args.project_id:
                print("Error: --project-id required with --sync-only")
                return
            storage_id = setup_local_storage(args.api_key, base_url, args.project_id)
            sync_storage(args.api_key, base_url, storage_id)
        else:
            # Full setup
            project_id = create_project(args.api_key, base_url, args.title)
            storage_id = setup_local_storage(args.api_key, base_url, project_id)
            sync_storage(args.api_key, base_url, storage_id)

            print(f"\nSetup complete!")
            print(f"Open: {base_url}/projects/{project_id}")

    except requests.exceptions.HTTPError as e:
        print(f"API Error: {e}")
        print(f"Response: {e.response.text}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
