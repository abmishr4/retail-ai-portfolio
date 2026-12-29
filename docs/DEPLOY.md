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
| `LLM_PER_IP_PER_DAY` | 15 | Questions one visitor can put to Gemini in a day |
| `LLM_PER_HOUR` | 25 | Questions all visitors together can put to Gemini in an hour, for each site |
| `LLM_DAILY_CAP` | 800 | Model calls a day |
| `LLM_DAILY_USD` | 0.15 | Estimated spend a day, after which rules take over |
| `LOG_QUESTIONS` | not set | `1` keeps a history of both chats and tells visitors about it |
| `TEST_DEVICE_CODE` | not set | A private code of 12 or more characters that opens `/test-device` |

The limits live in memory, so they start again when the service restarts, and calls already running can take the day slightly over. Set a spend cap on **Vertex AI** in Billing as the real ceiling.

### Chat history
With `LOG_QUESTIONS=1`, each turn of either chat becomes one log entry: agent, conversation ID, turn, question, answer, outcome and whether it came from a test device. A `browser_id` is added only for visitors who choose **Remember this browser** on the About the data page. Without it, conversations cannot be linked. Emails, LinkedIn links and phone numbers are masked, and no IP address or browser type is written. `outcome` is `live`, `saved`, `rules`, `fallback` (Gemini was meant to answer and could not), `error` or `interrupted` (the visitor left first; the answer holds what had been sent). Requests refused before they reach a chat, for size or rate, are not turns.

The words shown to visitors live in `retail_core/questions.py` and follow the settings. They promise 30 days, so check the bucket before a release: `gcloud logging buckets describe _Default --location=global --format="value(retentionDays)"`.

To read visitors' chats in Logs Explorer:
```
resource.type="cloud_run_revision"
jsonPayload.message="chat turn"
jsonPayload.test=false
```
To keep your own chats out, open `/test-device` once in each browser you use and enter the code. The label lasts a year. Changing the code cancels every label.

## Two addresses, one image: with and without contact details
Upwork does not allow contact details to be shared before a contract, so the same image runs as two services. `web/site_mode.py` decides what each one shows.

| Setting | Main site | Upwork site |
|---|---|---|
| `PORTFOLIO_MODE` | `personal` | `upwork` |
| `PORTFOLIO_EMAIL` | your email | leave out |
| `PORTFOLIO_LINKEDIN` | `https://www.linkedin.com/in/NAME` | leave out |

`PLACES` in that file lists every spot that changes: the top bar, the home page on phones, the photo on the work page and the end of each project. The chat follows the same setting.

A missing or unknown mode shows no contact details. The addresses are never in the code or the image. `upwork` also asks search engines not to list the site.

Create the Upwork service from the image the main one already runs, so nothing is built twice:
```
gcloud run services describe retail-ai-portfolio --region us-central1 --format "value(spec.template.spec.containers[0].image)"
gcloud run deploy retail-ai-portfolio-work --image IMAGE --region us-central1 --memory 2Gi --cpu 1 --min-instances 0 --max 1 --max-instances 1 --concurrency 20 --timeout 60 --no-cpu-boost --allow-unauthenticated --service-account portfolio-site@PROJECT_ID.iam.gserviceaccount.com --set-env-vars PORTFOLIO_MODE=upwork,GOOGLE_CLOUD_PROJECT=PROJECT_ID,LLM_DAILY_USD=0.07
gcloud beta run domain-mappings create --service retail-ai-portfolio-work --domain work.YOURDOMAIN --region us-central1
```
At the domain's DNS, add the record that the last command prints, usually a `CNAME` from `work` to `ghs.googlehosted.com.` The certificate can take from minutes to a day.

Check the Upwork address, and move every link on Upwork to it. Only then turn contact details on at the main address:
```
gcloud run services update retail-ai-portfolio --region us-central1 --update-env-vars PORTFOLIO_MODE=personal,PORTFOLIO_EMAIL=EMAIL,PORTFOLIO_LINKEDIN=LINKEDIN_URL,LLM_DAILY_USD=0.08
```
Each service counts its own Gemini spend, so the two daily limits above add up to the usual $0.15. After a new release, deploy the new image to both.

To turn contact details off again: `--update-env-vars PORTFOLIO_MODE=upwork`, or `--remove-env-vars PORTFOLIO_MODE` to keep the site in search results.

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
