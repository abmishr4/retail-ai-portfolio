# Deploy to Google Cloud Run

The app is one container. The image build generates the synthetic data and runs every pipeline, so the running service needs no database, storage or API key. Gemini is optional: without it, the Analyst Agent answers with its built-in rules.

This is the manual route, for a first deploy or your own copy. The public demo is only updated from a tested and approved commit on `main`.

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

## Turn on Gemini (optional, no key needed)
The site signs in to Vertex AI as its own service account, so there is no key to store or leak.
```
gcloud services enable aiplatform.googleapis.com
gcloud iam service-accounts create portfolio-site
gcloud projects add-iam-policy-binding PROJECT_ID --member serviceAccount:portfolio-site@PROJECT_ID.iam.gserviceaccount.com --role roles/aiplatform.user --condition None
gcloud run services update retail-ai-portfolio --region us-central1 --service-account portfolio-site@PROJECT_ID.iam.gserviceaccount.com --set-env-vars GOOGLE_CLOUD_PROJECT=PROJECT_ID
```
Vertex AI needs a paid billing account in a supported region. If Google refuses a call, the site falls back to rules and says so.

| Setting | Default | What it does |
|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | not set | Turns Gemini on |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Which model answers |
| `LLM_PER_IP_PER_DAY` | 10 | Questions one visitor can put to Gemini in a day |
| `LLM_DAILY_CAP` | 800 | Model calls a day |
| `LLM_DAILY_USD` | 0.15 | Estimated spend a day, after which rules take over |

The limits live in memory, so they start again when the service restarts, and calls already running can take the day slightly over. Set a spend cap on **Vertex AI** in Billing as the real ceiling.

## What protects it
`web/app/guard.py` limits each visitor to 12 questions, 180 API calls and 900 requests a minute, refuses bodies over 16 KB, and sets the browser security headers. Visitors can only read: there is no sign-in, upload or admin route. This slows abuse from a few addresses. It doesn't stop a large distributed attack, which would reach the spend cap and pause the site.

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
