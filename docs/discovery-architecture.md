# Off-network creative media discovery (self-contained in PoC).

## Overview

Proof of Creativity owns the full off-network flow:

1. **Discovery scheduler** polls creative media YAML sources (`manual_curated` for localnet E2E).
2. **Discovery worker** enqueues and processes `embed_asset` jobs internally (no HTTP to external discovery service).
3. Embeddings land in pgvector with `corpus_scope=discovered` and `discovery_asset_id` pointing at `discovery_assets`.
4. **Oracle worker** searches platform + discovered corpora, provisions lazy vaults, submits chain transactions.
5. **Social indexer** indexes resulting on-chain PoC events (unchanged).

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `DISCOVERY_ENABLED` | `true` | Enable discovery scheduler |
| `DISCOVERY_EMBED_ENABLED` | `true` | Enqueue embed jobs for creative media |
| `DISCOVERY_SOURCES_CONFIG` | `config/discovery/sources.localnet.yaml` | Source registry |
| `DISCOVERY_POLL_INTERVAL_SECONDS` | `30` | Scheduler poll interval |
| `POC_USE_MANUAL_CURATED` | `1` (localnet) | Gate manual_curated adapter |
| `DISCOVERY_TIKTOK_ENABLED` | `true` | Enable `tiktok` sources |
| `POC_ACTIVE_EMBEDDING_VERSION` | `clip-vit-b32-v1` | Active embedding version for similarity search |

## TikTok sources

`adapter_type: tiktok` sources list TikTok video page URLs (`https://www.tiktok.com/@handle/video/<id>`).
The page URL is the asset key; at embed time the worker resolves the current cover image through
TikTok's public oEmbed endpoint and embeds that frame (the video is not downloaded, and signed CDN
URLs are never stored). The creator handle comes from `creator_tiktok_handle` or the URL path.
`manual_curated` entries can also set `creator_tiktok_handle`. Disable with `DISCOVERY_TIKTOK_ENABLED=0`.

Payouts need no Move changes: on-chain off-network beneficiaries exist only for X, so a TikTok-sourced
match is routed to the wallet that verified that TikTok account with myso-identity-verification
(`GET /verification/tiktok/wallet`, wallet target kind 0). Unverified TikTok creators go to
`needs_review` with `creator_tiktok_handle` on the event.

```yaml
- id: tiktok-curated
  adapter_type: tiktok
  domain: creative
  content_kind: media
  trust_score: 0.8
  enabled: true
  entries:
    - url: https://www.tiktok.com/@creator/video/7301234567890123456
      title: Original clip
```

## Seed corpus (fingerprint-only, review first)

Seed adapters (`openverse`, `wikimedia_commons`, `freesound`, `internet_archive`) list popular
media, keep the top `top_fraction` by each source's own popularity number, and insert rows as
`review_status=pending`. Nothing is downloaded until a row is approved; the worker then fetches
to a temp file, fingerprints it, runs the 24 s slice test (audio and video), and deletes the file.
Example config: `config/discovery/sources.seed.example.yaml`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `SEED_MIN_TRUST_SCORE` | `0.5` | Seed sources below this trust score are not polled |
| `SEED_SLICE_TEST_ENABLED` | `true` | Run the 24 s slice test on seeded audio/video |
| `FREESOUND_API_KEY` | unset | Required by the `freesound` adapter |

Access to `/oracle/admin/seed/*` is by wallet, with no shared key. Each request is signed by the
wallet that holds the on-chain `PoCAdminCap`, and the server checks both the signature and the cap
through GraphQL. Use `scripts/seed_admin.py` to sign and send requests.

Admin routes: list and edit sources, list and approve or reject assets (optionally setting the
creator's X handle), add and approve creators, and `POST /oracle/admin/seed/vaults/provision`,
which creates beneficiary vaults for approved creators. It is safe to rerun.

## Docker services

```bash
docker compose --profile app up --build
```

Runs: `postgres`, `redis`, `api`, `grpc-sync`, `oracle-worker`, `discovery-worker`.

## Hard rules

1. PoC never calls external discovery services.
2. Raw external media is not persisted — temp fetch → embed → delete.
3. Lazy vault provisioning runs only from `oracle_worker` on off-network derivative matches.
4. On-chain Move modules and social indexer handlers are unchanged.
