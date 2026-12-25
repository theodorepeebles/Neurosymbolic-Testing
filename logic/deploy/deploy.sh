#!/usr/bin/env bash
# Build the replay demo with Cloud Build and deploy it to Cloud Run.
#   bash logic/deploy/deploy.sh          deploy
#   bash logic/deploy/deploy.sh --list   only list the files that would be uploaded
set -euo pipefail

case "${1:-}" in
  ""|--list) ;;
  *) echo "Unknown option: $1 (use --list, or nothing to deploy)" >&2; exit 1 ;;
esac

DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"
LOGIC_DIR="$(dirname "$DEPLOY_DIR")"

# gcloud needs the Dockerfile and .gcloudignore at the top of the folder it uploads, so
# gather them and the app files in a temporary folder and deploy from there.
STAGE="$(mktemp -d)"
trap 'cd / && rm -rf "$STAGE"' EXIT
cp "$DEPLOY_DIR/Dockerfile" "$DEPLOY_DIR/.gcloudignore" "$DEPLOY_DIR/requirements-deploy.txt" "$STAGE/"
cp -r "$LOGIC_DIR/pipeline" "$LOGIC_DIR/replay" "$STAGE/"
mkdir -p "$STAGE/data/plots"
cp "$LOGIC_DIR/data/demo_model_outputs.json" "$LOGIC_DIR/data/sft_test.jsonl" "$STAGE/data/"
cp "$LOGIC_DIR"/data/plots/*.png "$STAGE/data/plots/"
cd "$STAGE"

if [ "${1:-}" = "--list" ]; then
  gcloud meta list-files-for-upload .
  exit
fi

gcloud run deploy ns-logic-demo \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --cpu 1 \
  --memory 1Gi \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 60 \
  --set-env-vars HOST=0.0.0.0
