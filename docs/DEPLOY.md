# Deploy to Google Cloud Run

The app is one container. The image build generates the synthetic data and runs every pipeline, so the running service needs no database, storage or API key.

## Before you start
- A Google Cloud project with billing enabled, and a monthly spend cap on the **Cloud Run** service (Billing, Budgets & caps). A cap pauses the site when it is reached; an alert only sends email. Enforcement is not instant, so it can overshoot slightly.
- The `gcloud` CLI, signed in: `gcloud auth login`, then `gcloud config set project PROJECT_ID`.

## Deploy
Enable the services once:
```
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```
Then, from the repo root:
```
gcloud run deploy retail-ai-portfolio --source . --region us-central1 --memory 2Gi --cpu 1 --min-instances 0 --max 1 --max-instances 1 --concurrency 20 --timeout 60 --no-cpu-boost --allow-unauthenticated
```

| Setting | Why |
|---|---|
| `--memory 2Gi` | Peak use measured locally was about 1.1 GB |
| `--min-instances 0` | Nothing runs, or bills for compute, while the site is idle |
| `--max 1 --max-instances 1` | Limits spend, and keeps chat sessions in one place (they live in memory) |
| `--allow-unauthenticated` | The demo is public |

`.gcloudignore` keeps local data, secrets and the private denylist out of the upload.

## Check it
Open `/health` on the service URL. It should list all seven products under `live`. Then open each product from the landing page and make one real request in each, because a page can load while its API fails.

## Roll back
List versions with `gcloud run revisions list --service retail-ai-portfolio --region us-central1`, then:
```
gcloud run services update-traffic retail-ai-portfolio --region us-central1 --to-revisions REVISION=100
```

## Take it down
```
gcloud run services delete retail-ai-portfolio --region us-central1
```
Stored images stay in Artifact Registry and can cost a few cents a month until you delete them there.
