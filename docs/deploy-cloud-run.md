# Deploy the docs agent to Google Cloud Run

The docs agent runs as a private A2A service on Cloud Run: an Agent Card at
`/.well-known/agent-card.json`, JSON-RPC at `/a2a`, and a health check at `/health`
(Cloud Run reserves `/healthz`).

| Step | Command | What it does |
|---|---|---|
| Build | `docker build -t $REGION-docker.pkg.dev/$PROJECT/agents/docs-agent:v2 .` | Packages the agent, help center and A2A server |
| Push | `docker push …/docs-agent:v2` | Stores the image in Artifact Registry |
| Deploy | `gcloud run deploy docs-agent --image=…:v2 --region=$REGION --no-allow-unauthenticated --max-instances=1 --env-vars-file=env.yaml` | New revision; callers need a Google identity token; one instance caps cost |
| Call | `curl -H "Authorization: Bearer $(gcloud auth print-identity-token --audiences=$URL)" $URL/health` | Unsigned requests get 403 |
| Roll back | `gcloud run services update-traffic docs-agent --to-revisions=<previous-revision>=100` | Moves all traffic to the previous revision in seconds, no rebuild |
| Roll forward | `gcloud run services update-traffic docs-agent --to-latest` | Returns traffic to the newest revision |

`env.yaml` sets `OPENROUTER_API_KEY`, `APP_VERSION` and `PUBLIC_BASE_URL` (the service URL, so the
Agent Card advertises the right endpoint). Keep it out of git; for production, move the key to Secret Manager.

Measured on the first deploy: rollback 6 s, roll forward 15 s; a live question answered with
citations in about 10 s.
